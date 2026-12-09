import numpy as np
import pytest
from tinygrad.tensor import Tensor as T

from tinyflow.solver import (
    RK4,
    SOLVERS,
    Euler,
    Heun,
    MidpointSolver,
    power_time_grid,
    uniform_time_grid,
)


def test_step_accuracy_convergence_and_nfe():
    expected = np.exp(0.1)
    x_euler = Euler(rhs_fn=lambda x, t: x).step(0.1, T.zeros(1), T.ones(1, 1)).numpy()[0, 0]
    x_rk4 = RK4(rhs_fn=lambda x, t: x).step(0.1, T.zeros(1), T.ones(1, 1)).numpy()[0, 0]
    assert abs(x_euler - 1.1) < 1e-5
    assert abs(x_rk4 - expected) < 1e-5
    assert abs(x_rk4 - expected) < abs(x_euler - expected)

    heun = Heun(rhs_fn=lambda x, t: x)
    x_h1 = heun.step(0.1, T.zeros(1), T.ones(1, 1)).numpy()[0, 0]
    x_h2 = heun.step(0.05, T([0.05]), heun.step(0.05, T.zeros(1), T.ones(1, 1))).numpy()[0, 0]
    assert abs(x_h2 - expected) < abs(x_h1 - expected) / 2

    assert (
        Euler.nfe_per_step,
        MidpointSolver.nfe_per_step,
        Heun.nfe_per_step,
        RK4.nfe_per_step,
    ) == (
        1,
        2,
        2,
        4,
    )
    assert set(SOLVERS) == {"euler", "midpoint", "heun", "rk4", "flow_map"}


def test_time_grids_and_validation():
    assert np.allclose(uniform_time_grid(4), [0.0, 0.25, 0.5, 0.75, 1.0])
    assert np.allclose(power_time_grid(4, p=1.0), uniform_time_grid(4))

    backloaded = power_time_grid(4, p=2.0)
    assert backloaded[0] == 0.0 and backloaded[-1] == 1.0
    diffs = np.diff(backloaded)
    assert np.all(diffs[:-1] > diffs[1:])

    with pytest.raises(ValueError):
        uniform_time_grid(0)
    with pytest.raises(ValueError):
        power_time_grid(4, p=0.0)
    with pytest.raises(ValueError):
        Euler(rhs_fn=lambda x, t: x).solve(T.ones(1, 1), [0.0])


@pytest.mark.parametrize("solver_cls", [Euler, Heun, MidpointSolver, RK4])
def test_solve_integrates_unit_interval_with_batched_times(solver_cls):
    seen = []

    def rhs(x, t):
        assert t.shape == (x.shape[0], 1)
        seen.append(float(t.numpy().max()))
        return T.ones_like(x)

    x = solver_cls(rhs_fn=rhs).solve(T.zeros(3, 2), uniform_time_grid(5), jit=False)
    assert np.allclose(x.numpy(), 1.0, atol=1e-5)
    assert min(seen) >= 0.0 and max(seen) <= 1.0 + 1e-6


def test_solve_non_uniform_grid_callbacks_and_euler_points():
    # Non-uniform trapezoid exactness for dx/dt = t
    x = Heun(rhs_fn=lambda x, t: t.expand(*x.shape)).solve(T.zeros(2, 1), [0.0, 0.1, 0.4, 1.0])
    assert np.allclose(x.numpy(), 0.5, atol=1e-5)

    # Euler evaluates at left points; on_step reports right points; accepts Tensor grid
    seen_t, calls = [], []

    def rhs(x, t):
        seen_t.append(float(t.numpy()[0, 0]))
        return T.ones_like(x)

    Euler(rhs_fn=rhs).solve(
        T.zeros(1, 1),
        T([0.0, 0.25, 0.5, 0.75, 1.0]),
        on_step=lambda i, t, state: calls.append((i, t, state.numpy()[0, 0])),
        jit=False,
    )
    assert np.allclose(seen_t, [0.0, 0.25, 0.5, 0.75])
    assert [c[0] for c in calls] == [0, 1, 2, 3]
    assert np.allclose([c[1] for c in calls], [0.25, 0.5, 0.75, 1.0])
    assert np.allclose([c[2] for c in calls], [0.25, 0.5, 0.75, 1.0], atol=1e-5)


def test_jit_matches_no_jit_and_reuses_safely_across_shapes():
    solver = RK4(rhs_fn=lambda x, t: x * t)
    grid = uniform_time_grid(6)
    x1, x2, x_small = T([[1.0, 2.0], [3.0, 4.0]]), T([[5.0, 6.0], [7.0, 8.0]]), T([[9.0, 10.0]])

    out1 = solver.solve(x1, grid, jit=True)
    out2 = solver.solve(x2, grid, jit=True)
    assert np.allclose(out1.numpy(), solver.solve(x1, grid, jit=False).numpy(), atol=1e-5)
    assert np.allclose(out2.numpy(), solver.solve(x2, grid, jit=False).numpy(), atol=1e-5)

    out_small = solver.solve(x_small, grid, jit=True)
    assert np.allclose(out_small.numpy(), solver.solve(x_small, grid, jit=False).numpy(), atol=1e-5)
