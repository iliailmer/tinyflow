"""Functional tests for Flow Matching Posterior Estimation (FMPE) and identifiability diagnostics."""

import numpy as np
import pytest
from tinygrad.nn.optim import AdamW
from tinygrad.nn.state import get_parameters
from tinygrad.tensor import Tensor as T

from tinyflow.fmpe import (
    BiexponentialDecay,
    ConditionalVelocityMLP,
    FMPEDataLoader,
    FMPEStandardizer,
    LotkaVolterraFull,
    LotkaVolterraPartial,
    identifiability_spectrum,
    marginal_coverage,
    sample_posterior,
    tarp_coverage,
)
from tinyflow.path import OptimalTransportPath
from tinyflow.solver import Euler
from tinyflow.time_sampler import PowerLawTimeSampler
from tinyflow.trainer import Trainer


def test_power_law_time_sampler_bounds_and_moments():
    with pytest.raises(ValueError):
        PowerLawTimeSampler(alpha=-1.0)

    T.manual_seed(0)
    u_samples = PowerLawTimeSampler(alpha=0.0).sample(8000, 1).numpy().ravel()
    assert u_samples.min() >= 0.0 and u_samples.max() <= 1.0
    assert abs(u_samples.mean() - 0.5) < 0.02

    # For p_alpha(t) = (1 + alpha) t^alpha, E[t] = (1 + alpha) / (2 + alpha) = 2/3 at alpha = 1
    p1_samples = PowerLawTimeSampler(alpha=1.0).sample(10000, 1).numpy().ravel()
    assert p1_samples.min() >= 0.0 and p1_samples.max() <= 1.0
    assert abs(p1_samples.mean() - 2.0 / 3.0) < 0.015
    # CDF F(0.5) = 0.5^(1 + 1) = 0.25
    assert abs(np.mean(p1_samples < 0.5) - 0.25) < 0.02


def test_ode_simulators_rk4_accuracy_and_exact_symmetries():
    # 1. Lotka-Volterra RK4 conserves exact Hamiltonian H(x,y) = d*x - g*ln(x) + b*y - a*ln(y)
    lv_full = LotkaVolterraFull(num_points=25, t_end=10.0)
    theta = np.array([[1.1, 0.7, 0.5, 0.8]], dtype=np.float64)
    obs = lv_full.simulate_clean(theta)[0]
    xs, ys = obs[:25], obs[25:]
    a, b, d, g = theta[0]
    ham = d * xs - g * np.log(xs) + b * ys - a * np.log(ys)
    assert np.max(np.abs(ham - ham[0])) < 1e-4

    # 2. Lotka-Volterra prey-only exact continuous Lie symmetry: (beta, y0) -> (beta/c, c*y0)
    lv_part = LotkaVolterraPartial(num_points=30, t_end=12.0)
    base = np.array([[1.0, 0.6, 0.5, 0.9, 0.5]], dtype=np.float64)
    x_base = lv_part.simulate_clean(base)
    for c in (0.5, 1.75):
        scaled = base.copy()
        scaled[0, 1] /= c
        scaled[0, 4] *= c
        x_scaled = lv_part.simulate_clean(scaled)
        assert np.allclose(x_base, x_scaled, atol=1e-10, rtol=1e-10)

    # 3. Biexponential exact discrete permutation symmetry: (k1, k2) <-> (k2, k1)
    biexp = BiexponentialDecay(num_points=25, t_end=5.0)
    t_pair = np.array([[0.35, 1.80], [1.80, 0.35]], dtype=np.float64)
    y_pair = biexp.simulate_clean(t_pair)
    assert np.allclose(y_pair[0], y_pair[1], atol=1e-12)


def test_standardizer_roundtrip_and_bundle_persistence(tmp_path):
    rng = np.random.default_rng(7)
    lv = LotkaVolterraFull()
    theta, x = lv.simulate(64, rng)
    std = FMPEStandardizer.fit(theta, x, log_space=True)
    reconstructed = std.decode_theta(std.encode_theta(theta))
    assert np.allclose(reconstructed, theta, rtol=1e-5, atol=1e-5)

    T.manual_seed(3)
    model = ConditionalVelocityMLP(
        param_dim=lv.param_dim, obs_dim=lv.obs_dim, hidden_dim=32, num_blocks=2, time_embed_dim=16
    )
    bundle_path = str(tmp_path / "fmpe_test.safetensors")
    model.save_bundle(bundle_path, std, extra_meta={"system": lv.name})

    loaded, loaded_std, meta = ConditionalVelocityMLP.load_bundle(bundle_path)
    assert meta["system"] == lv.name
    assert np.allclose(loaded_std.theta_mean, std.theta_mean)

    th_in = T(std.encode_theta(theta[:4]))
    t_in = T.full((4, 1), 0.5)
    x_in = T(std.encode_x(x[:4]))
    assert np.allclose(
        model(th_in, t_in, x_in).numpy(), loaded(th_in, t_in, x_in).numpy(), atol=1e-6
    )


def test_fmpe_trains_with_trainer_and_recovers_analytic_posterior():
    """
    Linear-Gaussian inverse problem: theta ~ N(0, I_2), x = theta + eps, eps ~ N(0, 0.2^2 I_2).
    Exact posterior is N(x / (1 + 0.04), (0.04 / 1.04) I_2) -> mean ~ 0.962 * x, std ~ 0.196.
    """
    rng = np.random.default_rng(42)
    np.random.seed(42)
    T.manual_seed(42)

    n_train = 2048
    sigma = 0.2
    theta = rng.standard_normal((n_train, 2)).astype(np.float32)
    x = (theta + sigma * rng.standard_normal((n_train, 2))).astype(np.float32)

    std = FMPEStandardizer.fit(theta, x, log_space=False)
    loader = FMPEDataLoader(
        std.encode_theta(theta), std.encode_x(x), batch_size=128, shuffle=True, drop_last=True
    )

    model = ConditionalVelocityMLP(
        param_dim=2, obs_dim=2, hidden_dim=64, num_blocks=3, time_embed_dim=32
    )
    optim = AdamW(get_parameters(model), lr=3e-3, weight_decay=0.0)
    trainer = Trainer(
        model=model,
        optim=optim,
        path=OptimalTransportPath(sigma_min=1e-3),
        time_sampler=PowerLawTimeSampler(alpha=1.0),
        grad_clip=2.0,
    )
    losses: list[float] = []
    trainer.train(loader, 25, on_epoch_end=lambda _ep, m: losses.append(m["loss"]))
    assert losses[-1] < losses[0] * 0.5

    # Verify posterior at x_obs = [1.0, -0.8] contracts sharply around analytic Bayes mean
    x_obs = np.array([1.0, -0.8], dtype=np.float32)
    draws = sample_posterior(
        model, std, x_obs, num_samples=500, steps=25, solver_cls=Euler, seed=11
    )
    exact_mean = x_obs / (1.0 + sigma**2)
    exact_std = np.sqrt(sigma**2 / (1.0 + sigma**2))
    assert np.allclose(draws.mean(axis=0), exact_mean, atol=0.12)
    assert np.all(draws.std(axis=0) < 0.45)  # strong contraction vs prior std 1.0
    assert np.allclose(draws.std(axis=0), exact_std, atol=0.12)


def test_tarp_and_marginal_coverage_detect_calibration_and_overconfidence():
    rng = np.random.default_rng(123)
    n_test, n_draws, dim = 1000, 400, 3
    # True conjugate model: prior N(0, I), obs x = theta + N(0, 0.3^2 I)
    sigma = 0.3
    theta_true = rng.standard_normal((n_test, dim))
    x_obs = theta_true + sigma * rng.standard_normal((n_test, dim))
    post_var = (sigma**2) / (1.0 + sigma**2)
    post_mean = x_obs / (1.0 + sigma**2)
    post_std = np.sqrt(post_var)

    # Exact calibrated posterior draws
    exact_draws = post_mean[:, None, :] + post_std * rng.standard_normal((n_test, n_draws, dim))
    res_cal = tarp_coverage(exact_draws, theta_true, seed=0)
    marg_cal = marginal_coverage(exact_draws, theta_true, levels=(0.5, 0.9))
    assert res_cal["ecp_mae"] < 0.04
    assert np.all(np.abs(marg_cal["coverage"][0.9] - 0.9) < 0.06)

    # Severely overconfident draws (5x too narrow)
    narrow_draws = post_mean[:, None, :] + (post_std / 5.0) * rng.standard_normal(
        (n_test, n_draws, dim)
    )
    res_bad = tarp_coverage(narrow_draws, theta_true, seed=0)
    # Theoretical max TARP MAE for a delta-function overconfident posterior is 0.25
    assert res_bad["ecp_mae"] > 0.12
    assert res_bad["ecp_mae"] > 3.0 * res_cal["ecp_mae"]


def test_identifiability_spectrum_recovers_exact_lie_symmetry_direction():
    rng = np.random.default_rng(9)
    lv_part = LotkaVolterraPartial()
    s = 4000
    # Construct synthetic log-space posterior: sharp in alpha, delta, gamma, and log(beta*y0),
    # but prior-width along log(beta) - log(y0)
    prior_std = lv_part.prior_std_log
    z = rng.normal(0.0, 0.04, size=(s, 5))
    # Inject full prior-variance ridge along u = (0, 1, 0, 0, -1) / sqrt(2)
    u_true = np.array([0.0, 1.0, 0.0, 0.0, -1.0]) / np.sqrt(2.0)
    ridge = rng.uniform(-np.sqrt(3.0), np.sqrt(3.0), size=(s, 1))
    z = z + ridge * u_true[None, :]
    samples_phys = np.exp(z * prior_std[None, :])

    eigvals, eigvecs = identifiability_spectrum(samples_phys, prior_std, log_space=True)
    # One unidentifiable eigenvalue ~ 1.0, four identifiable eigenvalues << 0.05
    assert 0.85 < eigvals[0] < 1.15
    assert np.all(eigvals[1:] < 0.05)
    assert abs(np.dot(eigvecs[:, 0], u_true)) > 0.995
