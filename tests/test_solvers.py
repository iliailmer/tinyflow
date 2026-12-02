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


class TestStepAccuracy:
    def test_euler_linear_ode(self):
        solver = Euler(rhs_fn=lambda x, t: x)
        x1 = solver.step(0.1, T.zeros(1), T.ones(1, 1))
        assert abs(x1.numpy()[0, 0] - 1.1) < 1e-5

    def test_rk4_linear_ode_and_beats_euler(self):
        expected = np.exp(0.1)
        x_euler = Euler(rhs_fn=lambda x, t: x).step(0.1, T.zeros(1), T.ones(1, 1)).numpy()[0, 0]
        x_rk4 = RK4(rhs_fn=lambda x, t: x).step(0.1, T.zeros(1), T.ones(1, 1)).numpy()[0, 0]
        assert abs(x_rk4 - expected) < 1e-5
        assert abs(x_rk4 - expected) < abs(x_euler - expected)

    def test_heun_second_order_convergence(self):
        solver = Heun(rhs_fn=lambda x, t: x)
        expected = np.exp(0.1)
        x_h1 = solver.step(0.1, T.zeros(1), T.ones(1, 1)).numpy()[0, 0]
        x_h2 = solver.step(0.05, T.zeros(1), T.ones(1, 1))
        x_h2 = solver.step(0.05, T([0.05]), x_h2).numpy()[0, 0]
        assert abs(x_h2 - expected) < abs(x_h1 - expected) / 2

    def test_nfe_per_step_metadata(self):
        assert Euler.nfe_per_step == 1
        assert MidpointSolver.nfe_per_step == 2
        assert Heun.nfe_per_step == 2
        assert RK4.nfe_per_step == 4
        assert set(SOLVERS) == {"euler", "midpoint", "heun", "rk4"}


class TestTimeGrids:
    def test_uniform_time_grid(self):
        assert np.allclose(uniform_time_grid(4), [0.0, 0.25, 0.5, 0.75, 1.0])

    def test_uniform_time_grid_rejects_zero_steps(self):
        with pytest.raises(ValueError):
            uniform_time_grid(0)

    def test_power_time_grid(self):
        assert np.allclose(power_time_grid(4, p=1.0), uniform_time_grid(4))
        backloaded = power_time_grid(4, p=2.0)
        assert backloaded[0] == 0.0 and backloaded[-1] == 1.0
        # Back-loaded steps shrink as t approaches 1
        diffs = np.diff(backloaded)
        assert np.all(diffs[:-1] > diffs[1:])
        with pytest.raises(ValueError):
            power_time_grid(4, p=0.0)


class TestSolve:
    def test_rejects_single_point_grid(self):
        with pytest.raises(ValueError):
            Euler(rhs_fn=lambda x, t: x).solve(T.ones(1, 1), [0.0])

    @pytest.mark.parametrize("jit", [True, False])
    @pytest.mark.parametrize("solver_cls", [Euler, Heun, MidpointSolver, RK4])
    def test_constant_velocity_covers_unit_interval(self, solver_cls, jit):
        """dx/dt = 1 from t=0 to t=1 moves x by exactly 1 for any number of steps."""
        solver = solver_cls(rhs_fn=lambda x, t: T.ones_like(x))
        x = solver.solve(T.zeros(3, 2), uniform_time_grid(5), jit=jit)
        assert np.allclose(x.numpy(), 1.0, atol=1e-5)

    @pytest.mark.parametrize("solver_cls", [Euler, Heun, MidpointSolver, RK4])
    def test_rhs_receives_batched_times_in_unit_interval(self, solver_cls):
        """Every stage receives (B, 1) times inside [0, 1]."""
        seen = []

        def rhs(x, t):
            assert t.shape == (x.shape[0], 1)
            seen.append(float(t.numpy().max()))
            return T.ones_like(x)

        solver_cls(rhs_fn=rhs).solve(T.zeros(3, 2), uniform_time_grid(5), jit=False)
        assert min(seen) >= 0.0
        assert max(seen) <= 1.0 + 1e-6

    def test_euler_evaluates_at_left_grid_points(self):
        seen = []

        def rhs(x, t):
            seen.append(float(t.numpy()[0, 0]))
            return T.ones_like(x)

        Euler(rhs_fn=rhs).solve(T.zeros(1, 1), uniform_time_grid(4), jit=False)
        assert np.allclose(seen, [0.0, 0.25, 0.5, 0.75])

    def test_non_uniform_grid(self):
        """dx/dt = t integrated exactly by the trapezoid rule gives 0.5."""
        solver = Heun(rhs_fn=lambda x, t: t.expand(*x.shape))
        x = solver.solve(T.zeros(2, 1), [0.0, 0.1, 0.4, 1.0])
        assert np.allclose(x.numpy(), 0.5, atol=1e-5)

    def test_accepts_tensor_grid(self):
        solver = Euler(rhs_fn=lambda x, t: T.ones_like(x))
        x = solver.solve(T.zeros(1, 1), T([0.0, 0.5, 1.0]))
        assert abs(x.numpy()[0, 0] - 1.0) < 1e-5

    def test_on_step_reports_right_grid_points(self):
        calls = []
        solver = Euler(rhs_fn=lambda x, t: T.ones_like(x))
        solver.solve(
            T.zeros(1, 1),
            uniform_time_grid(4),
            on_step=lambda i, t, x: calls.append((i, t, x.numpy()[0, 0])),
        )
        assert [c[0] for c in calls] == [0, 1, 2, 3]
        assert np.allclose([c[1] for c in calls], [0.25, 0.5, 0.75, 1.0])
        assert np.allclose([c[2] for c in calls], [0.25, 0.5, 0.75, 1.0], atol=1e-5)

    def test_jit_matches_no_jit_and_reuses_safely_across_shapes(self):
        solver = RK4(rhs_fn=lambda x, t: x * t)
        grid = uniform_time_grid(6)
        x1, x2, x_small = T([[1.0, 2.0], [3.0, 4.0]]), T([[5.0, 6.0], [7.0, 8.0]]), T([[9.0, 10.0]])

        out1 = solver.solve(x1, grid, jit=True)
        out2 = solver.solve(x2, grid, jit=True)
        # Reusing the JIT must not overwrite an earlier returned tensor
        assert np.allclose(out1.numpy(), solver.solve(x1, grid, jit=False).numpy(), atol=1e-5)
        assert np.allclose(out2.numpy(), solver.solve(x2, grid, jit=False).numpy(), atol=1e-5)
        # A different batch shape falls back cleanly without JIT shape errors
        out_small = solver.solve(x_small, grid, jit=True)
        assert np.allclose(
            out_small.numpy(), solver.solve(x_small, grid, jit=False).numpy(), atol=1e-5
        )


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
