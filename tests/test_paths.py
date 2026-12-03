import numpy as np
import pytest
from tinygrad.tensor import Tensor as T

from tinyflow.path import AffinePath, OptimalTransportPath
from tinyflow.path.scheduler import (
    CosineScheduler,
    LinearScheduler,
    LinearVarPresScheduler,
    PolynomialScheduler,
)


@pytest.mark.parametrize(
    "scheduler",
    [LinearScheduler(), PolynomialScheduler(n=2), CosineScheduler(), LinearVarPresScheduler()],
)
def test_affine_path_endpoints_and_time_derivative(scheduler):
    """All schedulers satisfy boundary conditions and dx_t == d/dt(x_t) across shapes."""
    path = AffinePath(scheduler=scheduler)
    T.manual_seed(0)
    x_1, x_0 = T.randn(4, 1, 4, 4).realize(), T.randn(4, 1, 4, 4).realize()

    s0 = path.sample(x_1=x_1, t=T.zeros(4, 1), x_0=x_0)
    s1 = path.sample(x_1=x_1, t=T.ones(4, 1), x_0=x_0)
    assert s0.x_t.shape == x_1.shape and s0.dx_t.shape == x_1.shape
    np.testing.assert_allclose(s0.x_t.numpy(), x_0.numpy(), atol=1e-4)
    np.testing.assert_allclose(s1.x_t.numpy(), x_1.numpy(), atol=1e-4)

    # Verify analytic velocity matches central finite difference of x_t
    eps = 1e-3
    t_mid = T.full((4, 1), 0.4)
    dx_analytic = path.sample(x_1=x_1, t=t_mid, x_0=x_0).dx_t.numpy()
    dx_numeric = (
        path.sample(x_1=x_1, t=t_mid + eps, x_0=x_0).x_t.numpy()
        - path.sample(x_1=x_1, t=t_mid - eps, x_0=x_0).x_t.numpy()
    ) / (2 * eps)
    np.testing.assert_allclose(dx_analytic, dx_numeric, atol=2e-3)


def test_lvp_variance_preservation_and_bounded_sigma_dot():
    scheduler = LinearVarPresScheduler()
    t = T.linspace(0.0, 0.99, 10)
    var_sum = (scheduler.alpha_t(t) ** 2 + scheduler.sigma_t(t) ** 2).numpy()
    np.testing.assert_allclose(var_sum, 1.0, atol=1e-4)

    sigma_dot = scheduler.sigma_t_dot(T([0.5, 1.0])).numpy()
    assert sigma_dot[0] == pytest.approx(-0.5 / 0.75**0.5, abs=1e-5)
    assert -30 < sigma_dot[1] < 0


def test_optimal_transport_path_endpoints_and_velocity():
    path = OptimalTransportPath(sigma_min=0.1)
    x_1, x_0 = T.randn(8, 2).realize(), T.randn(8, 2).realize()

    np.testing.assert_allclose(
        path.sample(x_1=x_1, t=T.zeros(8, 1), x_0=x_0).x_t.numpy(), x_0.numpy(), atol=1e-5
    )
    sample = path.sample(x_1=x_1, t=T.full((8, 1), 0.5), x_0=x_0)
    expected_dx = (x_1 - 0.9 * x_0).numpy()
    np.testing.assert_allclose(sample.dx_t.numpy(), expected_dx, atol=1e-5)
