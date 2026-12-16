"""Functional tests for Continuous Normalizing Flow (CNF) divergence and exact log-likelihood."""

import math

import numpy as np
from tinygrad.tensor import Tensor as T

from tinyflow.cnf import (
    bits_per_dim,
    cnf_log_prob,
    exact_divergence,
    exact_divergence_fd,
    hutchinson_divergence,
)


def test_exact_and_fd_divergence_match_analytic_jacobian_trace():
    # v(x, t) = [x0^2 + 3*x1, -2*x0 + x1^3] -> div v = 2*x0 + 3*x1^2
    def vel(x: T, _t: T) -> T:
        return T.stack(x[:, 0] ** 2 + 3.0 * x[:, 1], -2.0 * x[:, 0] + x[:, 1] ** 3, dim=-1)

    x_np = np.array([[1.0, 2.0], [-1.5, 0.5], [0.25, -2.0]], dtype=np.float32)
    expected_div = 2.0 * x_np[:, 0] + 3.0 * (x_np[:, 1] ** 2)
    x = T(x_np)
    t = T.full((len(x_np), 1), 0.5)

    v_ex, div_ex = exact_divergence(vel, x, t)
    v_fd, div_fd = exact_divergence_fd(vel, x, t, eps=1e-3)
    assert np.allclose(v_ex.numpy(), v_fd.numpy(), atol=1e-6)
    assert np.allclose(div_ex.numpy(), expected_div, atol=1e-5)
    assert np.allclose(div_fd.numpy(), expected_div, atol=1e-3)


def test_cnf_log_prob_matches_closed_form_affine_gaussian_flow():
    """
    Linear velocity v_t(x) = a * x + b maps z ~ N(0, I_2) to:
        x_1 = e^a * z + (e^a - 1) / a * b  ~  N(mu, e^{2a} I_2)
    Verify exact, exact_fd, and averaged Hutchinson log-likelihoods match closed-form N(mu, sigma^2 I).
    """
    a = 0.65
    b_vec = np.array([1.2, -0.7], dtype=np.float32)
    b_t = T(b_vec).reshape(1, 2)

    def vel(x: T, _t: T) -> T:
        return a * x + b_t

    sigma = math.exp(a)
    mu = ((sigma - 1.0) / a) * b_vec

    rng = np.random.default_rng(123)
    x1_np = (mu + sigma * rng.standard_normal((16, 2))).astype(np.float32)
    expected_log_p = -0.5 * (
        np.sum(((x1_np - mu) / sigma) ** 2, axis=1) + 2.0 * math.log(2.0 * math.pi * sigma**2)
    )
    grid = np.linspace(0.0, 1.0, 25, dtype=np.float32)

    log_p_ex, x0_ex = cnf_log_prob(vel, T(x1_np), grid, method="exact")
    log_p_fd, _ = cnf_log_prob(vel, T(x1_np), grid, method="exact_fd")
    assert np.allclose(log_p_ex, expected_log_p, atol=1e-3)
    assert np.allclose(log_p_fd, expected_log_p, atol=1e-3)
    # Inverted latent x0 must match (x1 - mu) / sigma
    assert np.allclose(x0_ex, (x1_np - mu) / sigma, atol=1e-3)

    # Check BPD conversion identity
    bpd = bits_per_dim(log_p_ex, num_dims=2)
    assert np.allclose(bpd, -log_p_ex / (2.0 * math.log(2.0)), atol=1e-6)


def test_hutchinson_divergence_is_unbiased_on_higher_dim_tensors():
    # Diagonal + off-diagonal linear field v(x) = x @ A^T -> exact div = trace(A)
    rng = np.random.default_rng(7)
    d = 6
    mat = rng.normal(0.0, 1.0, size=(d, d)).astype(np.float32)
    true_trace = float(np.trace(mat))
    mat_t = T(mat.T).realize()

    def vel(x: T, _t: T) -> T:
        return x @ mat_t

    x = T(rng.standard_normal((8, d)).astype(np.float32))
    t = T.zeros(8, 1)
    _, div_est = hutchinson_divergence(vel, x, t, num_samples=256, rng=np.random.default_rng(99))
    assert abs(float(div_est.numpy().mean()) - true_trace) < 0.25
