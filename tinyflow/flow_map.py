"""Few-step flow map training objectives (Shortcut Models and MeanFlow)."""

import math
from abc import ABC, abstractmethod
from collections.abc import Callable

import numpy as np
from tinygrad.helpers import Context
from tinygrad.tensor import Tensor as T

from tinyflow.nn import BaseNeuralNetwork
from tinyflow.path import Path
from tinyflow.time_sampler import BaseTimeSampler


def eval_flow_map(model: BaseNeuralNetwork, x: T, t: T, cond: T | None, d: T) -> T:
    """Evaluate a two-time velocity/flow-map model u(x, t, [cond,] d=d)."""
    return model(x, t, d=d) if cond is None else model(x, t, cond, d=d)  # pyright: ignore


def _broadcast_time(v: T, ref: T) -> T:
    """Reshape (B, 1) tensor to broadcast against ref of shape (B, ...)."""
    return v.reshape(int(ref.shape[0]), *([1] * (len(ref.shape) - 1)))


class FlowMapObjective(ABC):
    """
    Base training objective for few-step flow maps u_theta(x_s, s, d = t - s).

    Splits each training batch into a standard flow-matching slice (d = 0) and a
    self-consistency / flow-map bootstrap slice (d > 0) with static shapes for TinyJit.
    """

    def __init__(self, bootstrap_fraction: float = 0.25, cfg_scale: float = 1.0):
        if not 0.0 < bootstrap_fraction <= 1.0:
            raise ValueError(f"bootstrap_fraction must be in (0, 1], got {bootstrap_fraction}")
        self.bootstrap_fraction = bootstrap_fraction
        self.cfg_scale = cfg_scale

    def _split_sizes(self, batch_size: int) -> tuple[int, int]:
        """Return (b_fm, b_boot) with b_boot >= 1 and b_fm + b_boot == batch_size."""
        b_boot = max(1, int(round(batch_size * self.bootstrap_fraction)))
        b_boot = min(b_boot, batch_size)
        return batch_size - b_boot, b_boot

    @abstractmethod
    def sample_times(self, time_sampler: BaseTimeSampler, batch_size: int) -> tuple[T, T]:
        """Sample realized (t, d) tensors of shape (batch_size, 1)."""

    @abstractmethod
    def loss(
        self,
        model: BaseNeuralNetwork,
        path: Path,
        x: T,
        t: T,
        d: T,
        x_0: T,
        cond: T | None,
        loss_fn: Callable,
    ) -> T:
        """Compute scalar training loss for one batch (safe inside TinyJit)."""


class ShortcutObjective(FlowMapObjective):
    """
    Shortcut Models (Frans et al., ICLR 2025): binary self-consistency flow map.

    - Flow-matching slice (d = 0): matches instantaneous velocity x_1 - x_0.
    - Bootstrap slice (d = 2 * d_half): matches the stopgrad average of two half-steps
      of size d_half (evaluated at d_eval = 0 for the base resolution d_half = 1 / max_steps).
      When cfg_scale != 1.0 on a class-conditional model, CFG is applied only at d_eval = 0
      so guidance is baked cleanly into all d > 0 jumps without compounding across levels.
    """

    def __init__(
        self,
        max_steps: int = 128,
        bootstrap_fraction: float = 0.25,
        cfg_scale: float = 1.0,
    ):
        super().__init__(bootstrap_fraction=bootstrap_fraction, cfg_scale=cfg_scale)
        if max_steps < 2 or (max_steps & (max_steps - 1)) != 0:
            raise ValueError(f"max_steps must be a power of 2 >= 2, got {max_steps}")
        self.max_steps = max_steps
        self._num_levels = int(math.log2(max_steps))

    def sample_times(self, time_sampler: BaseTimeSampler, batch_size: int) -> tuple[T, T]:
        b_fm, b_boot = self._split_sizes(batch_size)
        t_fm = time_sampler.sample(b_fm, 1).numpy() if b_fm > 0 else np.empty((0, 1), np.float32)
        d_fm = np.zeros((b_fm, 1), np.float32)

        # k in {1, ..., log2(max_steps)}: d_half = 2^-k, target d = 2 * d_half = 2^-(k-1)
        levels = np.random.randint(1, self._num_levels + 1, size=(b_boot, 1))
        d_boot = (2.0 ** -(levels - 1)).astype(np.float32)
        num_slots = (1 << (levels - 1)).astype(np.int64)
        slots = np.floor(np.random.rand(b_boot, 1) * num_slots).astype(np.float32)
        t_boot = (slots * d_boot).astype(np.float32)

        t_all = np.concatenate([t_fm, t_boot], axis=0).astype(np.float32)
        d_all = np.concatenate([d_fm, d_boot], axis=0).astype(np.float32)
        return T(t_all).realize(), T(d_all).realize()

    def _teacher_eval(
        self,
        model: BaseNeuralNetwork,
        x_b: T,
        t_b: T,
        cond_b: T | None,
        d_eval: T,
    ) -> T:
        num_classes: int = getattr(model, "num_classes", 0)
        if self.cfg_scale != 1.0 and num_classes > 0 and cond_b is not None:
            null_y = T.full(cond_b.shape, num_classes, dtype="int32")
            both = eval_flow_map(
                model, x_b.cat(x_b), t_b.cat(t_b), cond_b.cat(null_y), d_eval.cat(d_eval)
            )
            v_cond, v_uncond = both.chunk(2)
            # Bake CFG only at base level (d_eval == 0) and only for non-dropped class labels
            use_cfg = _broadcast_time((d_eval <= 1e-7) & (cond_b.reshape(-1, 1) < num_classes), x_b)
            return use_cfg.where(v_uncond + self.cfg_scale * (v_cond - v_uncond), v_cond)
        return eval_flow_map(model, x_b, t_b, cond_b, d_eval)

    def loss(
        self,
        model: BaseNeuralNetwork,
        path: Path,
        x: T,
        t: T,
        d: T,
        x_0: T,
        cond: T | None,
        loss_fn: Callable,
    ) -> T:
        b_fm, _ = self._split_sizes(int(x.shape[0]))
        x_t, dx_t = path.sample(x_1=x, t=t, x_0=x_0)

        x_b = x_t[b_fm:]
        t_b = t[b_fm:]
        d_b = d[b_fm:]
        cond_b = None if cond is None else cond[b_fm:]

        d_half = d_b * 0.5
        base_d = 1.0 / self.max_steps
        d_eval = (d_half > (base_d + 1e-6)).where(d_half, 0.0)
        d_half_bc = _broadcast_time(d_half, x_b)

        with Context(TRAINING=0):
            s1 = self._teacher_eval(model, x_b, t_b, cond_b, d_eval)
            x_mid = x_b + d_half_bc * s1
            s2 = self._teacher_eval(model, x_mid, t_b + d_half, cond_b, d_eval)
            # Realize detached bootstrap target before student + optim.schedule_step()
            # to avoid assign-graph cycles with in-place weight updates inside TinyJit.
            target_boot = ((s1 + s2) * 0.5).detach().contiguous().realize()

        target = target_boot if b_fm == 0 else dx_t[:b_fm].cat(target_boot, dim=0)
        pred = eval_flow_map(model, x_t, t, cond, d)
        return loss_fn(pred, target)


class MeanFlowObjective(FlowMapObjective):
    """
    MeanFlow (Geng et al., NeurIPS 2025): continuous flow map via the MeanFlow identity.

    In tinyflow's convention (t=0 noise, t=1 data) with u(x_s, s, d = t - s):
        u(x_s, s, d) = v(x_s, s) + d * d/ds [u(x_s, s, t)]|_{t fixed}

    Holding t = s + d fixed while shifting s -> s + eps shifts d -> d - eps, so the total
    derivative along (v, +1, -1) is computed with a central finite-difference JVP under stopgrad:
        du/ds = (u(x_s + eps*v, s + eps, d - eps) - u(x_s - eps*v, s - eps, d + eps)) / (2*eps)
    """

    def __init__(
        self,
        bootstrap_fraction: float = 0.25,
        jvp_eps: float = 1e-3,
        adaptive_p: float = 1.0,
        adaptive_c: float = 1e-3,
        cfg_scale: float = 1.0,
    ):
        super().__init__(bootstrap_fraction=bootstrap_fraction, cfg_scale=cfg_scale)
        if jvp_eps <= 0:
            raise ValueError(f"jvp_eps must be positive, got {jvp_eps}")
        self.jvp_eps = jvp_eps
        self.adaptive_p = adaptive_p
        self.adaptive_c = adaptive_c

    def sample_times(self, time_sampler: BaseTimeSampler, batch_size: int) -> tuple[T, T]:
        b_fm, b_boot = self._split_sizes(batch_size)
        t_fm = time_sampler.sample(b_fm, 1).numpy() if b_fm > 0 else np.empty((0, 1), np.float32)
        d_fm = np.zeros((b_fm, 1), np.float32)

        t1 = time_sampler.sample(b_boot, 1).numpy()
        t2 = time_sampler.sample(b_boot, 1).numpy()
        s_boot = np.minimum(t1, t2)
        t_end = np.maximum(t1, t2)
        d_boot = (t_end - s_boot).astype(np.float32)

        t_all = np.concatenate([t_fm, s_boot], axis=0).astype(np.float32)
        d_all = np.concatenate([d_fm, d_boot], axis=0).astype(np.float32)
        return T(t_all).realize(), T(d_all).realize()

    def loss(
        self,
        model: BaseNeuralNetwork,
        path: Path,
        x: T,
        t: T,
        d: T,
        x_0: T,
        cond: T | None,
        loss_fn: Callable,
    ) -> T:
        b_fm, _ = self._split_sizes(int(x.shape[0]))
        x_t, dx_t = path.sample(x_1=x, t=t, x_0=x_0)

        x_b = x_t[b_fm:]
        s_b = t[b_fm:]
        d_b = d[b_fm:]
        v_b = dx_t[b_fm:]
        cond_b = None if cond is None else cond[b_fm:]

        eps = self.jvp_eps
        num_classes: int = getattr(model, "num_classes", 0)
        with Context(TRAINING=0):
            if self.cfg_scale != 1.0 and num_classes > 0 and cond_b is not None:
                null_y = T.full(cond_b.shape, num_classes, dtype="int32")
                zeros_d = T.zeros_like(d_b)
                v_uncond = eval_flow_map(model, x_b, s_b, null_y, zeros_d)
                use_cfg = _broadcast_time(cond_b.reshape(-1, 1) < num_classes, x_b)
                v_eff = use_cfg.where(self.cfg_scale * v_b + (1.0 - self.cfg_scale) * v_uncond, v_b)
            else:
                v_eff = v_b

            u_plus = eval_flow_map(model, x_b + eps * v_eff, s_b + eps, cond_b, d_b - eps)
            u_minus = eval_flow_map(model, x_b - eps * v_eff, s_b - eps, cond_b, d_b + eps)
            du_ds = (u_plus - u_minus) / (2.0 * eps)
            target_boot = (
                (v_eff + _broadcast_time(d_b, x_b) * du_ds).detach().contiguous().realize()
            )

        target = target_boot if b_fm == 0 else dx_t[:b_fm].cat(target_boot, dim=0)
        pred = eval_flow_map(model, x_t, t, cond, d)

        if self.adaptive_p > 0.0:
            err = (pred - target).square().mean(axis=tuple(range(1, len(pred.shape))))
            weight = (err + self.adaptive_c).pow(-self.adaptive_p).detach()
            weighted = (weight * err).mean()
            raw_mse = err.mean()
            # Exact adaptive-weighted gradients while reporting interpretable unweighted MSE
            return weighted + (raw_mse - weighted).detach()
        return loss_fn(pred, target)
