"""
Flow Matching Posterior Estimation (FMPE) for ODE parameter inference and structural identifiability.

Implements Wildberger et al. (NeurIPS 2023) sample-conditional flow matching for simulation-based
inference, vectorized RK4 ODE simulators spanning the structural identifiability taxonomy
(globally identifiable, continuous Lie symmetry, discrete local symmetry), TARP calibration
(Lemos et al., ICML 2023), and empirical identifiability spectrum analysis.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.optimize import least_squares
from tinygrad import nn
from tinygrad.helpers import Context
from tinygrad.tensor import Tensor as T

from tinyflow.dataloader import BaseDataloader
from tinyflow.nn import BaseNeuralNetwork
from tinyflow.nn_utils.time_embedding import TimeEmbedding
from tinyflow.nn_utils.transformer import zero_init_linear
from tinyflow.solver import Heun, ODESolver

# ---------------------------------------------------------------------------
# Vectorized RK4 ODE Benchmark Systems
# ---------------------------------------------------------------------------


class ODESystem:
    """Base class for vectorized ODE simulators used in FMPE experiments."""

    name: str
    param_names: tuple[str, ...]
    prior_low: np.ndarray
    prior_high: np.ndarray
    t_eval: np.ndarray
    obs_sigma: float
    obs_channels: int
    identifiability_kind: str

    @property
    def param_dim(self) -> int:
        return len(self.param_names)

    @property
    def obs_dim(self) -> int:
        return int(len(self.t_eval) * self.obs_channels)

    @property
    def log_prior_low(self) -> np.ndarray:
        return np.log(self.prior_low)

    @property
    def log_prior_high(self) -> np.ndarray:
        return np.log(self.prior_high)

    @property
    def prior_std_log(self) -> np.ndarray:
        """Analytic standard deviation of the log-uniform prior in log-parameter space."""
        return (self.log_prior_high - self.log_prior_low) / np.sqrt(12.0)

    def sample_prior(self, n: int, rng: np.random.Generator) -> np.ndarray:
        """Draw n parameter vectors from the log-uniform prior, shape (n, param_dim)."""
        u = rng.uniform(self.log_prior_low, self.log_prior_high, size=(n, self.param_dim))
        return np.exp(u).astype(np.float64)

    def simulate_clean(self, theta: np.ndarray) -> np.ndarray:
        """Simulate noise-free observations for theta of shape (N, param_dim) -> (N, obs_dim)."""
        raise NotImplementedError

    def simulate(
        self,
        n: int,
        rng: np.random.Generator,
        *,
        theta: np.ndarray | None = None,
        max_abs_obs: float = 50.0,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Simulate (theta, x_obs) pairs with Gaussian observation noise.

        When theta is None, redraws any rare diverging trajectories so the returned dataset
        always has exact size n with finite observations.
        """
        if theta is not None:
            theta_arr = np.asarray(theta, dtype=np.float64)
            clean = self.simulate_clean(theta_arr)
            noisy = clean + rng.normal(0.0, self.obs_sigma, size=clean.shape)
            return theta_arr.astype(np.float32), noisy.astype(np.float32)

        thetas: list[np.ndarray] = []
        obs_list: list[np.ndarray] = []
        remaining = n
        while remaining > 0:
            batch_n = int(remaining * 1.1) + 16
            cand_theta = self.sample_prior(batch_n, rng)
            clean = self.simulate_clean(cand_theta)
            valid = np.all(np.isfinite(clean), axis=1) & (
                np.max(np.abs(clean), axis=1) < max_abs_obs
            )
            if not np.any(valid):
                raise RuntimeError(f"All simulated trajectories diverged for {self.name}")
            take = min(remaining, int(np.sum(valid)))
            valid_theta = cand_theta[valid][:take]
            valid_clean = clean[valid][:take]
            noisy = valid_clean + rng.normal(0.0, self.obs_sigma, size=valid_clean.shape)
            thetas.append(valid_theta)
            obs_list.append(noisy)
            remaining -= take
        return (
            np.concatenate(thetas, axis=0).astype(np.float32),
            np.concatenate(obs_list, axis=0).astype(np.float32),
        )


def _rk4_lotka_volterra(
    alpha: np.ndarray,
    beta: np.ndarray,
    delta: np.ndarray,
    gamma: np.ndarray,
    x0: np.ndarray,
    y0: np.ndarray,
    t_eval: np.ndarray,
    substeps: int = 10,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized 4th-order Runge-Kutta integrator for Lotka-Volterra over N trajectories."""
    n = len(alpha)
    m = len(t_eval)
    xs = np.empty((n, m), dtype=np.float64)
    ys = np.empty((n, m), dtype=np.float64)
    x = np.array(x0, dtype=np.float64, copy=True)
    y = np.array(y0, dtype=np.float64, copy=True)
    xs[:, 0] = x
    ys[:, 0] = y

    def rhs(xv: np.ndarray, yv: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        xy = xv * yv
        return alpha * xv - beta * xy, delta * xy - gamma * yv

    for i in range(m - 1):
        h = (t_eval[i + 1] - t_eval[i]) / substeps
        half_h = 0.5 * h
        sixth_h = h / 6.0
        for _ in range(substeps):
            kx1, ky1 = rhs(x, y)
            kx2, ky2 = rhs(x + half_h * kx1, y + half_h * ky1)
            kx3, ky3 = rhs(x + half_h * kx2, y + half_h * ky2)
            kx4, ky4 = rhs(x + h * kx3, y + h * ky3)
            x = x + sixth_h * (kx1 + 2.0 * kx2 + 2.0 * kx3 + kx4)
            y = y + sixth_h * (ky1 + 2.0 * ky2 + 2.0 * ky3 + ky4)
        xs[:, i + 1] = x
        ys[:, i + 1] = y
    return xs, ys


class LotkaVolterraFull(ODESystem):
    """
    Globally structurally identifiable Lotka-Volterra ODE with both states observed.

    dx/dt = alpha * x - beta * x * y,   dy/dt = delta * x * y - gamma * y
    Fixed initial state (x0=1.0, y0=0.5); all 4 rates (alpha, beta, delta, gamma) are
    globally structurally identifiable.
    """

    def __init__(self, obs_sigma: float = 0.05, num_points: int = 25, t_end: float = 10.0):
        self.name = "lotka_volterra"
        self.param_names = ("alpha", "beta", "delta", "gamma")
        self.prior_low = np.array([0.4, 0.3, 0.3, 0.4], dtype=np.float64)
        self.prior_high = np.array([1.6, 1.2, 1.2, 1.6], dtype=np.float64)
        self.t_eval = np.linspace(0.0, t_end, num_points, dtype=np.float64)
        self.obs_sigma = obs_sigma
        self.obs_channels = 2
        self.identifiability_kind = "globally_identifiable"
        self.x0 = 1.0
        self.y0 = 0.5

    def simulate_clean(self, theta: np.ndarray) -> np.ndarray:
        theta = np.atleast_2d(np.asarray(theta, dtype=np.float64))
        n = theta.shape[0]
        xs, ys = _rk4_lotka_volterra(
            theta[:, 0],
            theta[:, 1],
            theta[:, 2],
            theta[:, 3],
            np.full(n, self.x0, dtype=np.float64),
            np.full(n, self.y0, dtype=np.float64),
            self.t_eval,
        )
        return np.concatenate([xs, ys], axis=1)


class LotkaVolterraPartial(ODESystem):
    """
    Structurally unidentifiable Lotka-Volterra ODE with prey-only observation and unknown y0.

    dx/dt = alpha * x - beta * x * y,   dy/dt = delta * x * y - gamma * y,   obs = x(t)
    Exact continuous Lie symmetry: (beta, y0) -> (beta / c, c * y0) leaves x(t) identically
    invariant. Identifiable functions: alpha, delta, gamma, and beta * y0.
    In log-parameter space, log(beta) - log(y0) is unidentifiable while log(beta) + log(y0)
    is globally identifiable.
    """

    def __init__(self, obs_sigma: float = 0.05, num_points: int = 30, t_end: float = 12.0):
        self.name = "lotka_volterra_partial"
        self.param_names = ("alpha", "beta", "delta", "gamma", "y0")
        # Matched 4x log-width on beta [0.3, 1.2] and y0 [0.25, 1.0] so the unidentifiable
        # direction in prior-standardized log space is exact (0, 1, 0, 0, -1) / sqrt(2).
        self.prior_low = np.array([0.4, 0.3, 0.3, 0.4, 0.25], dtype=np.float64)
        self.prior_high = np.array([1.6, 1.2, 1.2, 1.6, 1.0], dtype=np.float64)
        self.t_eval = np.linspace(0.0, t_end, num_points, dtype=np.float64)
        self.obs_sigma = obs_sigma
        self.obs_channels = 1
        self.identifiability_kind = "continuous_unidentifiable"
        self.x0 = 1.0

    def simulate_clean(self, theta: np.ndarray) -> np.ndarray:
        theta = np.atleast_2d(np.asarray(theta, dtype=np.float64))
        n = theta.shape[0]
        xs, _ = _rk4_lotka_volterra(
            theta[:, 0],
            theta[:, 1],
            theta[:, 2],
            theta[:, 3],
            np.full(n, self.x0, dtype=np.float64),
            theta[:, 4],
            self.t_eval,
        )
        return xs


class BiexponentialDecay(ODESystem):
    """
    Locally (2-fold) structurally identifiable 2-compartment parallel decay ODE.

    dx1/dt = -k1 * x1,   dx2/dt = -k2 * x2,   x1(0) = x2(0) = 1.0
    obs(t) = x1(t) + x2(t) = exp(-k1 * t) + exp(-k2 * t)
    Exact discrete permutation symmetry (k1, k2) <-> (k2, k1) produces a bimodal posterior
    whenever k1 != k2. Elementary symmetric invariants (k1 + k2, k1 * k2) are globally identifiable.
    """

    def __init__(self, obs_sigma: float = 0.02, num_points: int = 25, t_end: float = 5.0):
        self.name = "biexponential"
        self.param_names = ("k1", "k2")
        self.prior_low = np.array([0.15, 0.15], dtype=np.float64)
        self.prior_high = np.array([3.0, 3.0], dtype=np.float64)
        self.t_eval = np.linspace(0.0, t_end, num_points, dtype=np.float64)
        self.obs_sigma = obs_sigma
        self.obs_channels = 1
        self.identifiability_kind = "locally_identifiable_bimodal"

    def simulate_clean(self, theta: np.ndarray) -> np.ndarray:
        theta = np.atleast_2d(np.asarray(theta, dtype=np.float64))
        k1 = theta[:, 0:1]
        k2 = theta[:, 1:2]
        t = self.t_eval[None, :]
        return np.exp(-k1 * t) + np.exp(-k2 * t)


ODE_SYSTEMS: dict[str, type[ODESystem]] = {
    "lotka_volterra": LotkaVolterraFull,
    "lotka_volterra_partial": LotkaVolterraPartial,
    "biexponential": BiexponentialDecay,
}


# ---------------------------------------------------------------------------
# Standardization & DataLoader
# ---------------------------------------------------------------------------


@dataclass
class FMPEStandardizer:
    """Invertible standardization for parameters (optionally in log-space) and observations."""

    theta_mean: np.ndarray
    theta_std: np.ndarray
    x_mean: np.ndarray
    x_std: np.ndarray
    log_space: bool = True

    @classmethod
    def fit(cls, theta: np.ndarray, x: np.ndarray, *, log_space: bool = True) -> FMPEStandardizer:
        phi = np.log(theta) if log_space else np.asarray(theta, dtype=np.float64)
        x_arr = np.asarray(x, dtype=np.float64)
        return cls(
            theta_mean=phi.mean(axis=0).astype(np.float32),
            theta_std=np.maximum(phi.std(axis=0), 1e-6).astype(np.float32),
            x_mean=x_arr.mean(axis=0).astype(np.float32),
            x_std=np.maximum(x_arr.std(axis=0), 1e-6).astype(np.float32),
            log_space=log_space,
        )

    def encode_theta(self, theta: np.ndarray) -> np.ndarray:
        phi = np.log(np.asarray(theta, dtype=np.float64)) if self.log_space else np.asarray(theta)
        return ((phi - self.theta_mean) / self.theta_std).astype(np.float32)

    def decode_theta(self, theta_std: np.ndarray) -> np.ndarray:
        phi = np.asarray(theta_std, dtype=np.float64) * self.theta_std + self.theta_mean
        if self.log_space:
            # Clamp log-values defensively against rare extreme ODE solver excursions
            phi = np.clip(phi, -20.0, 20.0)
            return np.exp(phi).astype(np.float32)
        return phi.astype(np.float32)

    def encode_x(self, x: np.ndarray) -> np.ndarray:
        return ((np.asarray(x, dtype=np.float64) - self.x_mean) / self.x_std).astype(np.float32)

    def to_dict(self) -> dict[str, Any]:
        return {
            "theta_mean": self.theta_mean.tolist(),
            "theta_std": self.theta_std.tolist(),
            "x_mean": self.x_mean.tolist(),
            "x_std": self.x_std.tolist(),
            "log_space": self.log_space,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> FMPEStandardizer:
        return cls(
            theta_mean=np.asarray(data["theta_mean"], dtype=np.float32),
            theta_std=np.asarray(data["theta_std"], dtype=np.float32),
            x_mean=np.asarray(data["x_mean"], dtype=np.float32),
            x_std=np.asarray(data["x_std"], dtype=np.float32),
            log_space=bool(data["log_space"]),
        )


class FMPEDataLoader(BaseDataloader):
    """Yields (standardized_theta, standardized_x_obs) pairs for Trainer."""

    def __init__(
        self,
        theta_std: np.ndarray,
        x_std: np.ndarray,
        batch_size: int = 256,
        shuffle: bool = True,
        drop_last: bool = True,
    ):
        super().__init__(
            images=np.asarray(theta_std, dtype=np.float32),
            labels=np.asarray(x_std, dtype=np.float32),
            batch_size=batch_size,
            shuffle=shuffle,
            drop_last=drop_last,
        )


# ---------------------------------------------------------------------------
# FiLM-Conditioned Residual Velocity MLP
# ---------------------------------------------------------------------------


class FiLMResBlock:
    """Pre-LayerNorm residual MLP block modulated via AdaLN-Zero (shift, scale, gate)."""

    def __init__(self, hidden_dim: int, cond_dim: int, zero_init: bool = True):
        self.norm = nn.LayerNorm(hidden_dim)
        self.fc1 = nn.Linear(hidden_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.ada = nn.Linear(cond_dim, 3 * hidden_dim)
        if zero_init:
            zero_init_linear(self.ada)

    def __call__(self, h: T, c: T) -> T:
        shift, scale, gate = self.ada(c).chunk(3, dim=-1)
        x = self.norm(h) * (1.0 + scale) + shift
        x = self.fc2(self.fc1(x).silu())
        return h + gate * x


class ConditionalVelocityMLP(BaseNeuralNetwork):
    """
    Continuous-observation conditioned velocity network v_psi(theta_t, t, x) for FMPE.

    Sets accepts_cond = True so tinyflow.trainer.Trainer passes continuous observation
    batches x directly into model(theta_t, t, x).
    """

    accepts_cond: bool = True

    def __init__(
        self,
        param_dim: int,
        obs_dim: int,
        hidden_dim: int = 256,
        num_blocks: int = 5,
        time_embed_dim: int = 128,
        zero_init: bool = True,
    ):
        super().__init__()
        self.param_dim = param_dim
        self.obs_dim = obs_dim
        self.hidden_dim = hidden_dim
        self.num_blocks = num_blocks
        self.time_embed_dim = time_embed_dim

        self.time_embed = TimeEmbedding(time_embed_dim)

        # Observation summary encoder with residual skip
        self.obs_in = nn.Linear(obs_dim, hidden_dim)
        self.obs_norm = nn.LayerNorm(hidden_dim)
        self.obs_fc1 = nn.Linear(hidden_dim, hidden_dim)
        self.obs_fc2 = nn.Linear(hidden_dim, hidden_dim)

        # Fuse time + observation summary into shared conditioning vector
        self.cond_fc1 = nn.Linear(time_embed_dim + hidden_dim, hidden_dim)
        self.cond_fc2 = nn.Linear(hidden_dim, hidden_dim)

        # Parameter state trunk
        self.theta_in = nn.Linear(param_dim, hidden_dim)
        self.blocks = [
            FiLMResBlock(hidden_dim, hidden_dim, zero_init=zero_init) for _ in range(num_blocks)
        ]

        # Final AdaLN-Zero velocity head
        self.final_norm = nn.LayerNorm(hidden_dim)
        self.final_ada = nn.Linear(hidden_dim, 2 * hidden_dim)
        self.final_proj = nn.Linear(hidden_dim, param_dim)
        if zero_init:
            zero_init_linear(self.final_ada)
            zero_init_linear(self.final_proj)

    def encode_obs(self, x_obs: T) -> T:
        h = self.obs_in(x_obs)
        return h + self.obs_fc2(self.obs_fc1(self.obs_norm(h)).silu())

    def __call__(self, theta_t: T, t: T, x_obs: T) -> T:  # pyright: ignore[reportIncompatibleMethodOverride]
        t_emb = self.time_embed(t)
        x_emb = self.encode_obs(x_obs)
        c = self.cond_fc2(self.cond_fc1(t_emb.cat(x_emb, dim=-1)).silu()).silu()
        h = self.theta_in(theta_t)
        for block in self.blocks:
            h = block(h, c)
        shift, scale = self.final_ada(c).chunk(2, dim=-1)
        h = self.final_norm(h) * (1.0 + scale) + shift
        return self.final_proj(h)

    def save_bundle(
        self, path: str, standardizer: FMPEStandardizer, extra_meta: dict[str, Any] | None = None
    ) -> None:
        """Save model weights (.safetensors) and companion standardization/architecture metadata."""
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        self.save_weights(path)
        meta_path = os.path.splitext(path)[0] + "_meta.json"
        meta = {
            "param_dim": self.param_dim,
            "obs_dim": self.obs_dim,
            "hidden_dim": self.hidden_dim,
            "num_blocks": self.num_blocks,
            "time_embed_dim": self.time_embed_dim,
            "standardizer": standardizer.to_dict(),
        }
        if extra_meta:
            meta.update(extra_meta)
        with open(meta_path, "w") as f:
            json.dump(meta, f, indent=2)

    @classmethod
    def load_bundle(
        cls, path: str
    ) -> tuple[ConditionalVelocityMLP, FMPEStandardizer, dict[str, Any]]:
        """Load model weights and companion metadata saved by save_bundle."""
        meta_path = os.path.splitext(path)[0] + "_meta.json"
        with open(meta_path) as f:
            meta = json.load(f)
        model = cls(
            param_dim=int(meta["param_dim"]),
            obs_dim=int(meta["obs_dim"]),
            hidden_dim=int(meta["hidden_dim"]),
            num_blocks=int(meta["num_blocks"]),
            time_embed_dim=int(meta["time_embed_dim"]),
        )
        model.load_weights(path)
        standardizer = FMPEStandardizer.from_dict(meta["standardizer"])
        return model, standardizer, meta


# ---------------------------------------------------------------------------
# Posterior Sampling (reusing tinyflow.solver.ODESolver)
# ---------------------------------------------------------------------------


class ConditionalVelocity(BaseNeuralNetwork):
    """Wraps ConditionalVelocityMLP + fixed observation batch as a plain ODE right-hand side."""

    def __init__(self, model: ConditionalVelocityMLP, x_std: T):
        self.model = model
        # Clone & realize owned buffer so ODESolver TinyJit can safely mutate in place via set_obs
        self.x_std = x_std.clone().realize()

    def set_obs(self, x_std: T) -> None:
        if x_std.shape == self.x_std.shape:
            self.x_std.assign(x_std).realize()
        else:
            self.x_std = x_std.clone().realize()

    def __call__(self, x: T, t: T) -> T:
        return self.model(x, t, self.x_std)


def sample_posterior(
    model: ConditionalVelocityMLP,
    standardizer: FMPEStandardizer,
    x_obs: np.ndarray,
    *,
    num_samples: int = 2000,
    steps: int = 50,
    solver_cls: type[ODESolver] = Heun,
    seed: int | None = None,
    jit: bool = True,
) -> np.ndarray:
    """
    Draw num_samples posterior samples theta ~ p_hat(theta | x_obs) in physical space.

    Args:
        x_obs: Single observation vector of shape (obs_dim,) in raw simulator units.
    Returns:
        Posterior draws of shape (num_samples, param_dim) in physical parameter space.
    """
    rng = np.random.default_rng(seed)
    x_single = standardizer.encode_x(np.asarray(x_obs, dtype=np.float32).reshape(1, -1))
    x_rep = np.repeat(x_single, num_samples, axis=0)
    z0 = rng.standard_normal((num_samples, model.param_dim)).astype(np.float32)
    grid = np.linspace(0.0, 1.0, steps + 1, dtype=np.float32)
    with Context(TRAINING=0):
        vel = ConditionalVelocity(model, T(x_rep))
        solver = solver_cls(vel)
        theta_std = solver.solve(T(z0).realize(), grid, jit=jit).numpy()
    return standardizer.decode_theta(theta_std)


def sample_posteriors_batch(
    model: ConditionalVelocityMLP,
    standardizer: FMPEStandardizer,
    x_obs_batch: np.ndarray,
    *,
    num_samples: int = 500,
    steps: int = 50,
    solver_cls: type[ODESolver] = Heun,
    chunk_size: int = 8192,
    seed: int = 0,
    jit: bool = True,
) -> np.ndarray:
    """
    Draw num_samples posterior samples for each of N test observations in GPU-friendly chunks.

    Returns:
        Array of shape (N, num_samples, param_dim) in physical parameter space.
    """
    rng = np.random.default_rng(seed)
    x_enc = standardizer.encode_x(np.asarray(x_obs_batch, dtype=np.float32))
    n_obs = x_enc.shape[0]
    total = n_obs * num_samples
    x_flat = np.repeat(x_enc, num_samples, axis=0)
    z0_flat = rng.standard_normal((total, model.param_dim)).astype(np.float32)
    grid = np.linspace(0.0, 1.0, steps + 1, dtype=np.float32)
    out_std = np.empty((total, model.param_dim), dtype=np.float32)

    eff_chunk = min(chunk_size, total)
    with Context(TRAINING=0):
        vel = ConditionalVelocity(model, T(x_flat[:eff_chunk]))
        solver = solver_cls(vel)
        for start in range(0, total, eff_chunk):
            end = min(total, start + eff_chunk)
            cur = end - start
            if cur == eff_chunk:
                if start > 0:
                    vel.set_obs(T(x_flat[start:end]))
                out_std[start:end] = solver.solve(
                    T(z0_flat[start:end]).realize(), grid, jit=jit
                ).numpy()
            else:
                # Odd trailing chunk: one-off non-JIT solve so cached JIT buffer stays intact
                tail_solver = solver_cls(ConditionalVelocity(model, T(x_flat[start:end])))
                out_std[start:end] = tail_solver.solve(
                    T(z0_flat[start:end]).realize(), grid, jit=False
                ).numpy()

    return standardizer.decode_theta(out_std).reshape(n_obs, num_samples, model.param_dim)


# ---------------------------------------------------------------------------
# Calibration, Structural Identifiability Spectrum & Least-Squares Baseline
# ---------------------------------------------------------------------------


def tarp_coverage(
    samples: np.ndarray,
    theta_true: np.ndarray,
    *,
    num_alpha: int = 21,
    num_bootstraps: int = 20,
    seed: int = 0,
) -> dict[str, Any]:
    """
    Tests of Accuracy with Random Points (TARP; Lemos et al., ICML 2023).

    Args:
        samples: Posterior draws of shape (N_test, S, D).
        theta_true: Ground-truth parameters of shape (N_test, D).

    Returns:
        Dict with alphas (K,), ecp_mean (K,), ecp_std (K,), and ecp_mae (float).
    """
    samples = np.asarray(samples, dtype=np.float64)
    theta_true = np.asarray(theta_true, dtype=np.float64)
    n_test, _, dim = samples.shape
    assert theta_true.shape == (n_test, dim)

    # Normalize coordinates to [0, 1]^D across test truths so distances are scale-free
    lo = np.min(theta_true, axis=0)
    hi = np.max(theta_true, axis=0)
    span = np.maximum(hi - lo, 1e-8)
    s_norm = (samples - lo[None, None, :]) / span[None, None, :]
    t_norm = (theta_true - lo[None, :]) / span[None, :]

    alphas = np.linspace(0.0, 1.0, num_alpha)
    rng = np.random.default_rng(seed)
    ecps = np.empty((num_bootstraps, num_alpha), dtype=np.float64)

    for b in range(num_bootstraps):
        refs = rng.uniform(0.0, 1.0, size=(n_test, dim))
        d_samples = np.linalg.norm(s_norm - refs[:, None, :], axis=-1)  # (N_test, S)
        d_true = np.linalg.norm(t_norm - refs, axis=-1)  # (N_test,)
        f = np.mean(d_samples < d_true[:, None], axis=1)  # (N_test,)
        ecps[b] = np.mean(f[:, None] < alphas[None, :], axis=0)

    ecp_mean = ecps.mean(axis=0)
    ecp_std = ecps.std(axis=0)
    return {
        "alphas": alphas,
        "ecp_mean": ecp_mean,
        "ecp_std": ecp_std,
        "ecp_mae": float(np.mean(np.abs(ecp_mean - alphas))),
    }


def marginal_coverage(
    samples: np.ndarray,
    theta_true: np.ndarray,
    levels: tuple[float, ...] = (0.5, 0.9),
) -> dict[str, Any]:
    """Compute per-parameter central credible interval empirical coverage and posterior-mean RMSE."""
    samples = np.asarray(samples, dtype=np.float64)
    theta_true = np.asarray(theta_true, dtype=np.float64)
    cov: dict[float, np.ndarray] = {}
    for lvl in levels:
        q_lo = np.quantile(samples, 0.5 * (1.0 - lvl), axis=1)
        q_hi = np.quantile(samples, 1.0 - 0.5 * (1.0 - lvl), axis=1)
        cov[lvl] = np.mean((theta_true >= q_lo) & (theta_true <= q_hi), axis=0)
    post_mean = samples.mean(axis=1)
    rmse = np.sqrt(np.mean((post_mean - theta_true) ** 2, axis=0))
    return {"coverage": cov, "rmse": rmse}


def identifiability_spectrum(
    samples: np.ndarray,
    prior_std_log: np.ndarray,
    *,
    log_space: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Empirical structural identifiability spectrum of a posterior draw matrix (S, D).

    Computes the eigenvalues and unit eigenvectors of the prior-normalized posterior covariance:
        C = Sigma_prior^{-1/2} Sigma_post Sigma_prior^{-1/2}
    Sorted descending:
      - eigenvalues ~ 1.0 identify unidentifiable parameter combinations (width ~ prior);
      - eigenvalues << 1.0 identify sharply constrained parameter combinations.
    """
    phi = np.log(np.asarray(samples, dtype=np.float64)) if log_space else np.asarray(samples)
    std = np.asarray(prior_std_log, dtype=np.float64)
    z = (phi - phi.mean(axis=0, keepdims=True)) / np.maximum(std[None, :], 1e-8)
    cov = np.cov(z, rowvar=False)
    cov = np.atleast_2d(cov)
    eigvals, eigvecs = np.linalg.eigh(cov)
    order = np.argsort(eigvals)[::-1]
    return eigvals[order], eigvecs[:, order]


def fit_least_squares(
    system: ODESystem,
    x_obs: np.ndarray,
    *,
    n_restarts: int = 12,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Multi-start bounded nonlinear least-squares baseline in log-parameter space.

    Returns:
        (best_theta, all_thetas) where best_theta has shape (param_dim,) and
        all_thetas has shape (n_restarts, param_dim).
    """
    rng = np.random.default_rng(seed)
    x_target = np.asarray(x_obs, dtype=np.float64).reshape(-1)
    lo = system.log_prior_low
    hi = system.log_prior_high

    def residuals(log_theta: np.ndarray) -> np.ndarray:
        pred = system.simulate_clean(np.exp(log_theta)[None, :])[0]
        return pred - x_target

    starts = rng.uniform(lo, hi, size=(n_restarts, system.param_dim))
    solutions = np.empty((n_restarts, system.param_dim), dtype=np.float64)
    costs = np.empty(n_restarts, dtype=np.float64)
    for i in range(n_restarts):
        res = least_squares(residuals, starts[i], bounds=(lo, hi), max_nfev=300)
        solutions[i] = np.exp(res.x)
        costs[i] = float(res.cost)
    best_idx = int(np.argmin(costs))
    return solutions[best_idx].astype(np.float32), solutions.astype(np.float32)
