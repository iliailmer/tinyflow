"""ODE integrators and time grids for flow matching."""

from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence

import numpy as np
from tinygrad.engine.jit import TinyJit
from tinygrad.tensor import Tensor as T

from tinyflow.nn import BaseNeuralNetwork


def uniform_time_grid(num_steps: int) -> np.ndarray:
    """Return num_steps + 1 evenly spaced grid points from t=0 to t=1."""
    if num_steps < 1:
        raise ValueError(f"num_steps must be at least 1, got {num_steps}")
    return np.linspace(0.0, 1.0, num_steps + 1)


def power_time_grid(num_steps: int, p: float = 1.0) -> np.ndarray:
    """Return t_k = 1 - (1 - k/N)^p; p=1 is uniform, p>1 clusters steps near t=1."""
    if num_steps < 1:
        raise ValueError(f"num_steps must be at least 1, got {num_steps}")
    if p <= 0:
        raise ValueError(f"p must be positive, got {p}")
    k = np.arange(num_steps + 1) / num_steps
    return 1.0 - (1.0 - k) ** p


class ODESolver(ABC):
    """Base class for fixed-grid ODE integrators over a velocity field rhs(x, t)."""

    nfe_per_step: int = 1

    def __init__(self, rhs_fn: Callable | BaseNeuralNetwork):
        self.rhs = rhs_fn
        self._jit_step = TinyJit(self.step)
        self._jit_shape = None

    def _eval(self, x: T, t: T) -> T:
        """Evaluate rhs_fn with scalar time t broadcast to (batch_size, 1)."""
        return self.rhs(x, t.reshape(1, 1).expand(x.shape[0], 1))

    @abstractmethod
    def step(self, h: T | float, t: T, x: T) -> T:
        """Advance state x from t to t + h."""

    def solve(
        self,
        x: T,
        time_grid: Sequence[float] | np.ndarray | T,
        on_step: Callable[[int, float, T], None] | None = None,
        jit: bool = True,
    ) -> T:
        """
        Integrate from time_grid[0] to time_grid[-1].

        Args:
            x: Initial state of shape (batch_size, ...) at time_grid[0]
            time_grid: N + 1 time points for N steps
            on_step: Called as on_step(i, t, x) after step i with x at t = time_grid[i + 1].
                With jit=True the buffer behind x may be reused by later steps, so copy it
                (for example with .numpy()) to keep it.
            jit: Compile the step with TinyJit (reused across calls of matching x.shape)

        Returns:
            Final state at time_grid[-1]
        """
        if isinstance(time_grid, T):
            time_grid = time_grid.numpy()
        ts = [float(t) for t in time_grid]
        if len(ts) < 2:
            raise ValueError("time_grid must have at least 2 points")
        x = x.contiguous().realize()
        use_jit = jit and (self._jit_shape is None or x.shape == self._jit_shape)
        if use_jit:
            self._jit_shape = x.shape
            step = self._jit_step
        else:
            step = self.step
        for i, (t0, t1) in enumerate(zip(ts[:-1], ts[1:], strict=True)):
            h = T([t1 - t0]).contiguous().realize()
            t = T([t0]).contiguous().realize()
            x = step(h, t, x).realize()
            if on_step is not None:
                on_step(i, t1, x)
        return x.clone().realize() if use_jit else x


class Euler(ODESolver):
    """First-order explicit Euler method (1 NFE/step)."""

    nfe_per_step = 1

    def step(self, h: T | float, t: T, x: T) -> T:
        return x + h * self._eval(x, t)


class MidpointSolver(ODESolver):
    """Second-order explicit midpoint method (2 NFE/step)."""

    nfe_per_step = 2

    def step(self, h: T | float, t: T, x: T) -> T:
        k1 = self._eval(x, t)
        x_mid = x + h / 2 * k1
        return x + h * self._eval(x_mid, t + h / 2)


class Heun(ODESolver):
    """Second-order Heun predictor-corrector method (2 NFE/step)."""

    nfe_per_step = 2

    def step(self, h: T | float, t: T, x: T) -> T:
        k1 = self._eval(x, t)
        x_pred = x + h * k1
        k2 = self._eval(x_pred, t + h)
        return x + h * (k1 + k2) / 2


class RK4(ODESolver):
    """Classical fourth-order Runge-Kutta method (4 NFE/step)."""

    nfe_per_step = 4

    def step(self, h: T | float, t: T, x: T) -> T:
        k1 = self._eval(x, t)
        k2 = self._eval(x + k1 * h / 2, t + h / 2)
        k3 = self._eval(x + k2 * h / 2, t + h / 2)
        k4 = self._eval(x + k3 * h, t + h)
        return x + h / 6 * (k1 + k2 * 2 + k3 * 2 + k4)


class FlowMapSolver(ODESolver):
    """Finite-step flow map integrator: x_{t+h} = x_t + h * u(x_t, t, d=h) (1 NFE/step)."""

    nfe_per_step = 1

    def step(self, h: T | float, t: T, x: T) -> T:
        d = h if isinstance(h, T) else T([h])
        t_b = t.reshape(1, 1).expand(x.shape[0], 1)
        d_b = d.reshape(1, 1).expand(x.shape[0], 1)
        return x + h * self.rhs(x, t_b, d=d_b)  # pyright: ignore


SOLVERS: dict[str, type[ODESolver]] = {
    "euler": Euler,
    "midpoint": MidpointSolver,
    "heun": Heun,
    "rk4": RK4,
    "flow_map": FlowMapSolver,
}
