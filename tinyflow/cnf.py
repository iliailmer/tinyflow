"""
Continuous Normalizing Flow (CNF) exact and stochastic log-likelihood primitives.

Computes exact density log p_1(x_1) = log p_0(x_0) - int_0^1 div_x v_t(x_t) dt via
backward integration of the instantaneous change-of-variables ODE (Chen et al., 2018;
Lipman et al., 2023), supporting both exact Jacobian traces (low-D) and Rademacher
Hutchinson trace estimators (arbitrary tensor shapes) plus bits-per-dim (BPD).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

import numpy as np
from tinygrad.helpers import Context
from tinygrad.tensor import Tensor as T

LOG_2PI = math.log(2.0 * math.pi)


def standard_normal_log_prob(z: T) -> T:
    """Log-density of an isotropic standard normal N(0, I) summed over non-batch axes."""
    flat = z.flatten(1)
    d = int(flat.shape[1])
    return -0.5 * (flat.square().sum(axis=1) + d * LOG_2PI)


def bits_per_dim(log_prob: np.ndarray | float, num_dims: int) -> np.ndarray | float:
    """Convert natural-log density to bits per dimension: -log_p / (D * ln 2)."""
    denom = float(num_dims) * math.log(2.0)
    if isinstance(log_prob, np.ndarray):
        return -log_prob / denom
    return -float(log_prob) / denom


def exact_divergence(vel_fn: Callable[[T, T], T], x: T, t: T) -> tuple[T, T]:
    """
    Compute (v_t(x), div_x v_t(x)) exactly via autograd for 2D batch tensors (B, D).

    Uses Tensor.gradient(x) so model parameter .grad attributes are never modified.
    """
    if x.ndim != 2:
        raise ValueError(f"exact_divergence expects (B, D) tensor, got shape {x.shape}")
    b, d = int(x.shape[0]), int(x.shape[1])
    x_req = x.detach().contiguous().realize()
    x_req.requires_grad = True  # pyright: ignore[reportAttributeAccessIssue]
    v = vel_fn(x_req, t)
    div = T.zeros(b, dtype=x.dtype, device=x.device)
    for j in range(d):
        grad_x = v[:, j].sum().gradient(x_req)[0]
        div = div + grad_x[:, j]
    return v.detach(), div.detach()


def exact_divergence_fd(
    vel_fn: Callable[[T, T], T], x: T, t: T, *, eps: float = 1e-3
) -> tuple[T, T]:
    """
    Fast single-batch central finite-difference divergence for low-D tensors (B, D).

    Evaluates v(x, t) and all 2*D coordinate perturbations in one forward call of batch
    size (2*D + 1) * B — ideal for high-throughput 2D density grids without autograd overhead.
    """
    if x.ndim != 2:
        raise ValueError(f"exact_divergence_fd expects (B, D) tensor, got shape {x.shape}")
    b, d = int(x.shape[0]), int(x.shape[1])
    x_np = x.numpy().astype(np.float32)
    t_np = t.numpy().astype(np.float32)

    chunks = [x_np]
    for j in range(d):
        xp = x_np.copy()
        xp[:, j] += eps
        xm = x_np.copy()
        xm[:, j] -= eps
        chunks.append(xp)
        chunks.append(xm)

    x_big = T(np.concatenate(chunks, axis=0)).realize()
    t_big = T(np.tile(t_np, (2 * d + 1, 1))).realize()
    v_big = vel_fn(x_big, t_big).numpy()

    v0 = v_big[:b]
    div = np.zeros(b, dtype=np.float32)
    inv_2eps = 1.0 / (2.0 * eps)
    for j in range(d):
        vp = v_big[(1 + 2 * j) * b : (2 + 2 * j) * b]
        vm = v_big[(2 + 2 * j) * b : (3 + 2 * j) * b]
        div += (vp[:, j] - vm[:, j]) * inv_2eps
    return T(v0).realize(), T(div).realize()


def hutchinson_divergence(
    vel_fn: Callable[[T, T], T],
    x: T,
    t: T,
    *,
    num_samples: int = 1,
    rng: np.random.Generator | None = None,
) -> tuple[T, T]:
    """
    Unbiased Rademacher Hutchinson trace estimator for div_x v_t(x) on arbitrary tensor shapes.

    Returns (v_t(x), div_est) where div_est has shape (B,).
    """
    gen = rng if rng is not None else np.random.default_rng()
    b = int(x.shape[0])
    shape = tuple(int(s) for s in x.shape)
    x_req = x.detach().contiguous().realize()
    x_req.requires_grad = True  # pyright: ignore[reportAttributeAccessIssue]
    v = vel_fn(x_req, t)

    div_acc = T.zeros(b, dtype=x.dtype, device=x.device)
    for _ in range(num_samples):
        eps_np = gen.choice(np.array([-1.0, 1.0], dtype=np.float32), size=shape)
        eps = T(eps_np, device=x.device).realize()
        vjp = (v * eps).sum().gradient(x_req)[0]
        div_acc = div_acc + (vjp * eps).flatten(1).sum(axis=1)
    return v.detach(), (div_acc / float(num_samples)).detach()


def _vel_and_div(
    vel_fn: Callable[[T, T], T],
    x: T,
    t: T,
    *,
    method: str,
    num_hutchinson: int,
    rng: np.random.Generator,
    fd_eps: float,
) -> tuple[T, T]:
    if method == "exact":
        return exact_divergence(vel_fn, x, t)
    if method == "exact_fd":
        return exact_divergence_fd(vel_fn, x, t, eps=fd_eps)
    if method == "hutchinson":
        return hutchinson_divergence(vel_fn, x, t, num_samples=num_hutchinson, rng=rng)
    raise ValueError(
        f"Unknown divergence method: {method!r} (expected exact, exact_fd, hutchinson)"
    )


def cnf_log_prob(
    vel_fn: Callable[[T, T], T],
    x_1: T,
    time_grid: Sequence[float] | np.ndarray,
    *,
    method: str = "exact",
    num_hutchinson: int = 1,
    fd_eps: float = 1e-3,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute exact (or Hutchinson-estimated) CNF log-density log p_1(x_1) via backward Heun ODE.

    Integrates backward along reversed time_grid (from t_end -> t_start, typically 1 -> 0):
        dx/dt = v_t(x),   d(delta_logp)/dt = +div_x v_t(x)   (so dt < 0 subtracts int_0^1 div dt)
        log p_1(x_1) = log p_0(x_0) + delta_logp

    Returns:
        (log_prob_np, x_0_np) with shapes (B,) and x_1.shape.
    """
    grid = np.asarray(time_grid, dtype=np.float32)
    if grid.ndim != 1 or len(grid) < 2:
        raise ValueError("time_grid must be a 1D sequence with at least 2 points")
    # Ensure we integrate backward from high t -> low t
    rev_grid = grid[::-1] if grid[-1] > grid[0] else grid

    rng = np.random.default_rng(seed)
    b = int(x_1.shape[0])
    x = x_1.detach().contiguous().realize()
    delta_logp = T.zeros(b, dtype=x.dtype, device=x.device).realize()

    with Context(TRAINING=0):
        for i in range(len(rev_grid) - 1):
            t_cur_f = float(rev_grid[i])
            t_next_f = float(rev_grid[i + 1])
            dt = t_next_f - t_cur_f  # negative when integrating 1 -> 0

            t_cur = T.full((b, 1), t_cur_f, dtype=x.dtype, device=x.device).realize()
            t_next = T.full((b, 1), t_next_f, dtype=x.dtype, device=x.device).realize()

            v1, div1 = _vel_and_div(
                vel_fn,
                x,
                t_cur,
                method=method,
                num_hutchinson=num_hutchinson,
                rng=rng,
                fd_eps=fd_eps,
            )
            x_pred = (x + dt * v1).realize()
            v2, div2 = _vel_and_div(
                vel_fn,
                x_pred,
                t_next,
                method=method,
                num_hutchinson=num_hutchinson,
                rng=rng,
                fd_eps=fd_eps,
            )

            x = (x + (0.5 * dt) * (v1 + v2)).realize()
            delta_logp = (delta_logp + (0.5 * dt) * (div1 + div2)).realize()

        log_p0 = standard_normal_log_prob(x).realize()
        log_p1 = (log_p0 + delta_logp).numpy()
        x0_np = x.numpy()
    return log_p1, x0_np
