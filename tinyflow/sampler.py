"""High-level flow-matching sampling and classifier-free guidance."""

from collections.abc import Iterator, Sequence

import numpy as np
from tinygrad.helpers import Context
from tinygrad.tensor import Tensor as T

from tinyflow.nn import BaseNeuralNetwork
from tinyflow.solver import Heun, ODESolver


class GuidedVelocity(BaseNeuralNetwork):
    """
    Classifier-free guidance for any class-conditional velocity model, as an ODE right-hand side.

    v = v_none + scale * (v_y - v_none). scale = 1 is the plain conditional model, and
    scale = 0 the unconditional one (both run a single forward pass). For other scales,
    both velocities come from one model call on a batch of twice the size.
    """

    def __init__(self, model: BaseNeuralNetwork, y: T, scale: float):
        num_classes = getattr(model, "num_classes", 0)
        if not num_classes:
            raise ValueError("guidance needs a model with num_classes > 0")
        self.model = model
        self.num_classes: int = num_classes
        self.scale = scale
        self.y_cond = y.cast("int32").clone().realize()
        self.y = self._pair_labels(self.y_cond).clone().realize()

    def _pair_labels(self, y_cond: T) -> T:
        return y_cond.cat(T.full(y_cond.shape, self.num_classes, dtype="int32"))

    def set_labels(self, y: T) -> None:
        """Update class labels, mutating buffers in place when the batch shape matches."""
        y_cond = y.cast("int32")
        if y_cond.shape == self.y_cond.shape:
            self.y_cond.assign(y_cond).realize()
            self.y.assign(self._pair_labels(self.y_cond)).realize()
        else:
            self.y_cond = y_cond.clone().realize()
            self.y = self._pair_labels(self.y_cond).clone().realize()

    def __call__(self, x: T, t: T, d: T | None = None) -> T:
        kwargs = {} if d is None else {"d": d}
        if self.scale == 1.0:
            return self.model(x, t, self.y_cond, **kwargs)  # pyright: ignore
        if self.scale == 0.0:
            return self.model(x, t, **kwargs)  # pyright: ignore
        pair_kwargs = {} if d is None else {"d": d.cat(d)}
        v_y, v_none = self.model(x.cat(x), t.cat(t), self.y, **pair_kwargs).chunk(2)  # pyright: ignore
        return v_none + self.scale * (v_y - v_none)


class Sampler:
    """
    Sampling orchestrator for flow-matching velocity models.

    Owns Context(TRAINING=0), optional classifier-free guidance (GuidedVelocity),
    JIT-compiled solver reuse across batches, and intermediate snapshot capture.
    """

    def __init__(
        self,
        model: BaseNeuralNetwork,
        solver_cls: type[ODESolver] = Heun,
        *,
        guidance_scale: float = 1.0,
    ):
        self.model = model
        self.solver_cls = solver_cls
        self.guidance_scale = guidance_scale
        self.num_classes: int = getattr(model, "num_classes", 0)
        self._guided: GuidedVelocity | None = None
        self._solver: ODESolver | None = None

    def _prepare_solver(self, batch_size: int, labels: T | None) -> tuple[ODESolver, bool]:
        """Return (solver, can_use_cached_jit) without corrupting cached JIT label buffers."""
        if self.num_classes:
            if labels is None:
                labels = T(np.arange(batch_size, dtype=np.int32) % self.num_classes)
            if self._guided is None:
                self._guided = GuidedVelocity(self.model, labels, self.guidance_scale)
                self._solver = self.solver_cls(self._guided)
                return self._solver, True
            if labels.shape == self._guided.y_cond.shape:
                self._guided.set_labels(labels)
                assert self._solver is not None
                return self._solver, True
            # Odd trailing batch: use a one-off solver so the cached JIT label buffer stays intact
            return self.solver_cls(GuidedVelocity(self.model, labels, self.guidance_scale)), False

        if self._solver is None:
            self._solver = self.solver_cls(self.model)
        return self._solver, True

    def sample(
        self,
        x_0: T,
        time_grid: Sequence[float] | np.ndarray | T,
        *,
        labels: T | None = None,
        jit: bool = True,
    ) -> T:
        """Integrate a single batch x_0 over time_grid in evaluation mode."""
        with Context(TRAINING=0):
            solver, allow_jit = self._prepare_solver(int(x_0.shape[0]), labels)
            return solver.solve(x_0, time_grid, jit=jit and allow_jit)

    def sample_batches(
        self,
        n: int,
        sample_shape: tuple[int, ...],
        time_grid: Sequence[float] | np.ndarray | T,
        *,
        batch_size: int,
        labels: np.ndarray | None = None,
        jit: bool = True,
    ) -> Iterator[T]:
        """
        Stream n samples in batches of batch_size, reusing one JIT graph for full batches.

        For class-conditional models with labels=None, cycles evenly across classes 0..num_classes-1.
        """
        with Context(TRAINING=0):
            for start in range(0, n, batch_size):
                b = min(batch_size, n - start)
                if self.num_classes:
                    if labels is not None:
                        batch_labels = T(np.asarray(labels[start : start + b], dtype=np.int32))
                    else:
                        batch_labels = T(
                            ((start + np.arange(b)) % self.num_classes).astype(np.int32)
                        )
                else:
                    batch_labels = None
                solver, allow_jit = self._prepare_solver(b, batch_labels)
                yield solver.solve(T.randn(b, *sample_shape), time_grid, jit=jit and allow_jit)

    def sample_snapshots(
        self,
        x_0: T,
        time_grid: Sequence[float] | np.ndarray | T,
        num_snapshots: int,
        *,
        labels: T | None = None,
        jit: bool = True,
    ) -> list[tuple[float, np.ndarray]]:
        """Integrate x_0 over time_grid and return evenly spaced (t, state_numpy) snapshots."""
        if isinstance(time_grid, T):
            time_grid = time_grid.numpy()
        num_steps = len(time_grid) - 1
        keep = set(np.linspace(1, num_steps, min(num_snapshots, num_steps)).round().astype(int))
        snapshots: list[tuple[float, np.ndarray]] = []

        def on_step(i: int, t: float, x_t: T) -> None:
            if i + 1 in keep:
                snapshots.append((t, x_t.numpy()))

        with Context(TRAINING=0):
            solver, allow_jit = self._prepare_solver(int(x_0.shape[0]), labels)
            solver.solve(x_0, time_grid, on_step=on_step, jit=jit and allow_jit)
        return snapshots
