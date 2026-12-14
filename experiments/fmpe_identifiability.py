"""
FMPE for ODE Parameter Estimation & Structural Identifiability benchmark suite.

Trains Flow Matching Posterior Estimation (Wildberger et al., NeurIPS 2023) across three
canonical ODE benchmarks spanning the structural identifiability taxonomy:
  1. lotka_volterra         -- globally structurally identifiable (all 4 params sharp)
  2. lotka_volterra_partial -- continuous Lie symmetry: beta*y0 identifiable, beta/y0 ridge
  3. biexponential          -- locally (2-fold) identifiable: (k1, k2) <-> (k2, k1) bimodal

Evaluates TARP calibration (Lemos et al., ICML 2023), marginal credible-interval coverage,
empirical identifiability eigenspectrum, and multi-start nonlinear least-squares baseline,
and writes plots + metrics.json under outputs/fmpe_identifiability/.

Usage:
    uv run experiments/fmpe_identifiability.py
    uv run experiments/fmpe_identifiability.py --systems lotka_volterra_partial --epochs 60
"""

from __future__ import annotations

import argparse
import json
import os
import time
from typing import Any

# Enforce BEAM=0 before importing tinygrad (AGENTS.md: numerical & sampling safety)
os.environ["BEAM"] = "0"

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from loguru import logger
from tinygrad.nn.optim import AdamW
from tinygrad.nn.state import get_parameters
from tinygrad.tensor import Tensor as T

from tinyflow.fmpe import (
    ODE_SYSTEMS,
    ConditionalVelocityMLP,
    FMPEDataLoader,
    FMPEStandardizer,
    ODESystem,
    fit_least_squares,
    identifiability_spectrum,
    marginal_coverage,
    sample_posterior,
    sample_posteriors_batch,
    tarp_coverage,
)
from tinyflow.nn_utils.lr_scheduler import CosineAnnealingLR, WarmupScheduler
from tinyflow.path import OptimalTransportPath
from tinyflow.solver import Heun
from tinyflow.time_sampler import PowerLawTimeSampler
from tinyflow.trainer import Trainer

CANONICAL_THETAS: dict[str, np.ndarray] = {
    "lotka_volterra": np.array([1.0, 0.6, 0.5, 0.9], dtype=np.float64),
    "lotka_volterra_partial": np.array([1.0, 0.6, 0.5, 0.9, 0.5], dtype=np.float64),
    "biexponential": np.array([0.35, 1.80], dtype=np.float64),
}


def train_system(
    system: ODESystem,
    *,
    n_train: int,
    epochs: int,
    batch_size: int,
    lr: float,
    hidden_dim: int,
    num_blocks: int,
    alpha_time: float,
    sigma_min: float,
    seed: int,
    weights_path: str,
) -> tuple[ConditionalVelocityMLP, FMPEStandardizer, list[float]]:
    """Simulate training data and train ConditionalVelocityMLP with tinyflow Trainer."""
    rng = np.random.default_rng(seed)
    np.random.seed(seed)
    T.manual_seed(seed)

    t0 = time.perf_counter()
    theta_train, x_train = system.simulate(n_train, rng)
    sim_s = time.perf_counter() - t0
    logger.info(
        f"[{system.name}] Simulated {n_train:,} trajectories "
        f"(param_dim={system.param_dim}, obs_dim={system.obs_dim}) in {sim_s:.2f}s"
    )

    standardizer = FMPEStandardizer.fit(theta_train, x_train, log_space=True)
    loader = FMPEDataLoader(
        standardizer.encode_theta(theta_train),
        standardizer.encode_x(x_train),
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
    )

    model = ConditionalVelocityMLP(
        param_dim=system.param_dim,
        obs_dim=system.obs_dim,
        hidden_dim=hidden_dim,
        num_blocks=num_blocks,
    )
    params = get_parameters(model)
    n_params = sum(int(np.prod(p.shape)) for p in params)
    optim = AdamW(params, lr=lr, weight_decay=1e-4)

    total_steps = epochs * len(loader)
    warmup_steps = max(1, int(0.05 * total_steps))
    cosine = CosineAnnealingLR(
        optim, t_max=max(1, total_steps - warmup_steps), eta_min=lr * 0.02, warm=False
    )
    lr_scheduler = WarmupScheduler(optim, warmup_steps=warmup_steps, base_scheduler=cosine)

    trainer = Trainer(
        model=model,
        optim=optim,
        path=OptimalTransportPath(sigma_min=sigma_min),
        time_sampler=PowerLawTimeSampler(alpha=alpha_time),
        lr_scheduler=lr_scheduler,
        ema_decay=0.995,
        grad_clip=1.0,
    )

    t_train = time.perf_counter()
    epoch_losses: list[float] = []

    def on_epoch_end(ep: int, metrics: dict[str, float]) -> None:
        loss = metrics["loss"]
        epoch_losses.append(loss)
        if ep == 0 or (ep + 1) % max(1, epochs // 5) == 0 or ep == epochs - 1:
            logger.info(f"[{system.name}] epoch {ep + 1:3d}/{epochs} | loss={loss:.4f}")

    trainer.train(loader, epochs, on_epoch_end=on_epoch_end)

    train_s = time.perf_counter() - t_train
    logger.info(
        f"[{system.name}] Trained {n_params:,} params in {train_s:.1f}s "
        f"(final loss={epoch_losses[-1]:.4f})"
    )

    # Save EMA weights in the bundle
    with trainer.ema_weights():
        model.save_bundle(
            weights_path,
            standardizer,
            extra_meta={
                "system": system.name,
                "param_names": list(system.param_names),
                "identifiability_kind": system.identifiability_kind,
                "final_loss": epoch_losses[-1],
            },
        )
        # Keep EMA weights loaded in the returned model for immediate evaluation
        model.load_weights(weights_path)
    return model, standardizer, epoch_losses


def evaluate_system(
    system: ODESystem,
    model: ConditionalVelocityMLP,
    standardizer: FMPEStandardizer,
    *,
    n_test: int,
    n_samples_eval: int,
    n_samples_ref: int,
    solver_steps: int,
    seed: int,
    out_dir: str,
) -> dict[str, Any]:
    """Run TARP, marginal coverage, identifiability spectrum, LS baseline, and plots."""
    rng = np.random.default_rng(seed + 10_000)
    theta_test, x_test = system.simulate(n_test, rng)

    t0 = time.perf_counter()
    test_draws = sample_posteriors_batch(
        model,
        standardizer,
        x_test,
        num_samples=n_samples_eval,
        steps=solver_steps,
        solver_cls=Heun,
        seed=seed + 1,
    )
    sample_s = time.perf_counter() - t0
    logger.info(
        f"[{system.name}] Sampled {n_test} x {n_samples_eval} posteriors in {sample_s:.2f}s"
    )

    # TARP & marginal coverage in log-parameter space (matches prior geometry)
    tarp = tarp_coverage(np.log(test_draws), np.log(theta_test), seed=seed + 2)
    marg = marginal_coverage(test_draws, theta_test, levels=(0.5, 0.9))

    # Average empirical identifiability eigenspectrum across test observations
    all_eigvals = np.empty((n_test, system.param_dim), dtype=np.float64)
    for i in range(n_test):
        ev, _ = identifiability_spectrum(test_draws[i], system.prior_std_log, log_space=True)
        all_eigvals[i] = ev
    mean_eigvals = all_eigvals.mean(axis=0)
    median_eigvals = np.median(all_eigvals, axis=0)

    # Canonical reference observation for detailed plotting + least-squares comparison
    ref_rng = np.random.default_rng(seed + 999)
    ref_theta = CANONICAL_THETAS[system.name]
    _, ref_x_arr = system.simulate(1, ref_rng, theta=ref_theta[None, :])
    ref_x = ref_x_arr[0]
    ref_draws = sample_posterior(
        model,
        standardizer,
        ref_x,
        num_samples=n_samples_ref,
        steps=solver_steps,
        solver_cls=Heun,
        seed=seed + 3,
    )
    ref_eigvals, ref_eigvecs = identifiability_spectrum(
        ref_draws, system.prior_std_log, log_space=True
    )
    ls_best, ls_all = fit_least_squares(system, ref_x, n_restarts=16, seed=seed + 4)

    result: dict[str, Any] = {
        "system": system.name,
        "identifiability_kind": system.identifiability_kind,
        "param_names": list(system.param_names),
        "tarp_ecp_mae": tarp["ecp_mae"],
        "tarp_alphas": tarp["alphas"].tolist(),
        "tarp_ecp_mean": tarp["ecp_mean"].tolist(),
        "tarp_ecp_std": tarp["ecp_std"].tolist(),
        "coverage_50": marg["coverage"][0.5].tolist(),
        "coverage_90": marg["coverage"][0.9].tolist(),
        "rmse": marg["rmse"].tolist(),
        "spectrum_mean_eigvals": mean_eigvals.tolist(),
        "spectrum_median_eigvals": median_eigvals.tolist(),
        "ref_theta": ref_theta.tolist(),
        "ref_eigvals": ref_eigvals.tolist(),
        "ref_top_eigvec": ref_eigvecs[:, 0].tolist(),
        "ls_best": ls_best.tolist(),
    }

    # System-specific structural identifiability checks
    if system.name == "lotka_volterra_partial":
        # Exact unidentifiable direction in prior-standardized log space: (log beta - log y0)/sqrt(2)
        true_unid = np.array([0.0, 1.0, 0.0, 0.0, -1.0], dtype=np.float64) / np.sqrt(2.0)
        cos_align = float(abs(np.dot(ref_eigvecs[:, 0], true_unid)))
        log_b = np.log(ref_draws[:, 1])
        log_y0 = np.log(ref_draws[:, 4])
        # Posterior-to-prior variance ratio for log(beta*y0) vs log(beta/y0)
        # For two independent Uniform variables with equal std s, Var(u+v) = Var(u-v) = 2*s^2
        prior_var_comb = float(system.prior_std_log[1] ** 2 + system.prior_std_log[4] ** 2)
        ratio_product = float(np.var(log_b + log_y0) / prior_var_comb)
        ratio_ratio = float(np.var(log_b - log_y0) / prior_var_comb)
        result["lie_symmetry_cosine"] = cos_align
        result["var_ratio_log_beta_y0"] = ratio_product
        result["var_ratio_log_beta_over_y0"] = ratio_ratio
        logger.info(
            f"[lotka_volterra_partial] Lie symmetry alignment |cos|={cos_align:.4f} | "
            f"Var_post/Var_prior: log(beta*y0)={ratio_product:.4f} vs log(beta/y0)={ratio_ratio:.4f}"
        )
        _plot_lv_partial(system, ref_theta, ref_x, ref_draws, ls_all, out_dir)
    elif system.name == "biexponential":
        # Fraction of posterior draws closer to (k1, k2) vs swapped (k2, k1)
        swapped = ref_theta[::-1]
        d_orig = np.linalg.norm(np.log(ref_draws) - np.log(ref_theta)[None, :], axis=1)
        d_swap = np.linalg.norm(np.log(ref_draws) - np.log(swapped)[None, :], axis=1)
        frac_mode1 = float(np.mean(d_orig < d_swap))
        # Elementary symmetric invariants k1+k2 and k1*k2
        s_true = float(ref_theta[0] + ref_theta[1])
        p_true = float(ref_theta[0] * ref_theta[1])
        s_draws = ref_draws[:, 0] + ref_draws[:, 1]
        p_draws = ref_draws[:, 0] * ref_draws[:, 1]
        result["mode1_fraction"] = frac_mode1
        result["mode2_fraction"] = 1.0 - frac_mode1
        result["invariant_sum_rel_err"] = float(abs(s_draws.mean() - s_true) / s_true)
        result["invariant_prod_rel_err"] = float(abs(p_draws.mean() - p_true) / p_true)
        logger.info(
            f"[biexponential] Mode split={frac_mode1:.3f}/{1.0 - frac_mode1:.3f} (ideal 0.5/0.5) | "
            f"k1+k2 rel err={result['invariant_sum_rel_err']:.3f}, "
            f"k1*k2 rel err={result['invariant_prod_rel_err']:.3f}"
        )
        _plot_biexponential(system, ref_theta, ref_x, ref_draws, ls_all, out_dir)
    else:
        _plot_lv_full(system, ref_theta, ref_x, ref_draws, ls_best, out_dir)

    logger.info(
        f"[{system.name}] TARP MAE={tarp['ecp_mae']:.4f} | "
        f"90% cov={[round(float(c), 3) for c in marg['coverage'][0.9]]} | "
        f"mean eigvals={[round(float(e), 4) for e in mean_eigvals]}"
    )
    return result


# ---------------------------------------------------------------------------
# Publication-Quality Diagnostic Plots
# ---------------------------------------------------------------------------


def _plot_lv_full(
    system: ODESystem,
    ref_theta: np.ndarray,
    ref_x: np.ndarray,
    draws: np.ndarray,
    ls_best: np.ndarray,
    out_dir: str,
) -> None:
    d = system.param_dim
    fig, axes = plt.subplots(d, d, figsize=(10, 10))
    for i in range(d):
        for j in range(d):
            ax = axes[i, j]
            if i == j:
                ax.hist(draws[:, i], bins=35, density=True, color="#2563eb", alpha=0.75)
                ax.axvline(ref_theta[i], color="#dc2626", lw=2, label="True")
                ax.axvline(ls_best[i], color="#16a34a", lw=1.8, ls="--", label="Least Sq")
                ax.set_xlim(system.prior_low[i], system.prior_high[i])
                if i == 0:
                    ax.legend(fontsize=8)
            elif i > j:
                ax.scatter(draws[:, j], draws[:, i], s=4, alpha=0.25, color="#2563eb")
                ax.scatter([ref_theta[j]], [ref_theta[i]], c="#dc2626", s=50, marker="*", zorder=5)
                ax.scatter([ls_best[j]], [ls_best[i]], c="#16a34a", s=35, marker="x", zorder=5)
                ax.set_xlim(system.prior_low[j], system.prior_high[j])
                ax.set_ylim(system.prior_low[i], system.prior_high[i])
            else:
                ax.axis("off")
            if i == d - 1:
                ax.set_xlabel(system.param_names[j])
            if j == 0 and i > 0:
                ax.set_ylabel(system.param_names[i])
    fig.suptitle("Lotka-Volterra (Full Obs): Globally Identifiable FMPE Posterior", fontsize=13)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "lotka_volterra_corner.png"), dpi=160)
    plt.close(fig)


def _plot_lv_partial(
    system: ODESystem,
    ref_theta: np.ndarray,
    ref_x: np.ndarray,
    draws: np.ndarray,
    ls_all: np.ndarray,
    out_dir: str,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))

    # Panel 1: (beta, y0) hyperbolic ridge vs exact beta * y0 = const curve
    ax = axes[0]
    ax.scatter(draws[:, 1], draws[:, 4], s=8, alpha=0.3, color="#2563eb", label="FMPE posterior")
    c_true = ref_theta[1] * ref_theta[4]
    b_grid = np.linspace(system.prior_low[1], system.prior_high[1], 200)
    y_curve = c_true / b_grid
    mask = (y_curve >= system.prior_low[4]) & (y_curve <= system.prior_high[4])
    ax.plot(
        b_grid[mask], y_curve[mask], "k--", lw=2, label=r"Exact $\beta y_0 = \beta^\star y_0^\star$"
    )
    ax.scatter(
        ls_all[:, 1],
        ls_all[:, 4],
        c="#16a34a",
        s=28,
        marker="x",
        label="Least-Sq restarts",
        zorder=4,
    )
    ax.scatter(
        [ref_theta[1]], [ref_theta[4]], c="#dc2626", s=90, marker="*", label="True", zorder=5
    )
    ax.set_xlim(system.prior_low[1], system.prior_high[1])
    ax.set_ylim(system.prior_low[4], system.prior_high[4])
    ax.set_xlabel(r"$\beta$")
    ax.set_ylabel(r"$y_0$")
    ax.set_title(r"Continuous Lie Symmetry Ridge $(\beta, y_0)$")
    ax.legend(fontsize=8)

    # Panel 2: Identifiable product log(beta*y0) vs Unidentifiable ratio log(beta/y0)
    ax = axes[1]
    rng_p = np.random.default_rng(0)
    prior_draws = system.sample_prior(len(draws), rng_p)
    ax.hist(
        np.log(prior_draws[:, 1] / prior_draws[:, 4]),
        bins=35,
        density=True,
        alpha=0.35,
        color="#94a3b8",
        label=r"Prior $\log(\beta / y_0)$",
    )
    ax.hist(
        np.log(draws[:, 1] / draws[:, 4]),
        bins=35,
        density=True,
        alpha=0.65,
        color="#f59e0b",
        label=r"Post $\log(\beta / y_0)$ (unid.)",
    )
    ax.hist(
        np.log(draws[:, 1] * draws[:, 4]),
        bins=35,
        density=True,
        alpha=0.75,
        color="#2563eb",
        label=r"Post $\log(\beta y_0)$ (ident.)",
    )
    ax.axvline(np.log(ref_theta[1] * ref_theta[4]), color="#1d4ed8", lw=1.8, ls="--")
    ax.axvline(np.log(ref_theta[1] / ref_theta[4]), color="#b45309", lw=1.8, ls="--")
    ax.set_xlabel("Log combination value")
    ax.set_title("Identifiable Invariant vs Unidentifiable Direction")
    ax.legend(fontsize=8)

    # Panel 3: Posterior predictive check for prey x(t)
    ax = axes[2]
    ppc = system.simulate_clean(draws[:150])
    for traj in ppc[:40]:
        ax.plot(system.t_eval, traj, color="#2563eb", alpha=0.08, lw=1.0)
    ax.plot(
        system.t_eval,
        system.simulate_clean(ref_theta[None, :])[0],
        color="#dc2626",
        lw=2,
        label="True $x(t)$",
    )
    ax.scatter(system.t_eval, ref_x, color="black", s=16, zorder=5, label="Noisy obs")
    ax.set_xlabel("Time $t$")
    ax.set_ylabel("Prey $x(t)$")
    ax.set_title("Posterior Predictive Check (Prey Only)")
    ax.legend(fontsize=8)

    fig.suptitle(
        "Lotka-Volterra (Prey-Only Obs): Structural Unidentifiability Recovery", fontsize=13
    )
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "lotka_volterra_partial_identifiability.png"), dpi=160)
    plt.close(fig)


def _plot_biexponential(
    system: ODESystem,
    ref_theta: np.ndarray,
    ref_x: np.ndarray,
    draws: np.ndarray,
    ls_all: np.ndarray,
    out_dir: str,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.6))

    ax = axes[0]
    ax.scatter(draws[:, 0], draws[:, 1], s=8, alpha=0.3, color="#2563eb", label="FMPE posterior")
    ax.plot(
        [system.prior_low[0], system.prior_high[0]],
        [system.prior_low[1], system.prior_high[1]],
        "k:",
        alpha=0.5,
        label=r"$k_1 = k_2$ mirror",
    )
    ax.scatter(
        ls_all[:, 0],
        ls_all[:, 1],
        c="#16a34a",
        s=35,
        marker="x",
        label="Least-Sq restarts",
        zorder=4,
    )
    ax.scatter(
        [ref_theta[0], ref_theta[1]],
        [ref_theta[1], ref_theta[0]],
        c="#dc2626",
        s=95,
        marker="*",
        label=r"True & mirror $(k_1^\star, k_2^\star)$",
        zorder=5,
    )
    ax.set_xlim(system.prior_low[0], system.prior_high[0])
    ax.set_ylim(system.prior_low[1], system.prior_high[1])
    ax.set_xlabel(r"$k_1$")
    ax.set_ylabel(r"$k_2$")
    ax.set_title("Bimodal Posterior from Discrete Symmetry")
    ax.legend(fontsize=8)

    ax = axes[1]
    ppc = system.simulate_clean(draws[:150])
    for traj in ppc[:40]:
        ax.plot(system.t_eval, traj, color="#2563eb", alpha=0.08, lw=1.0)
    ax.plot(
        system.t_eval,
        system.simulate_clean(ref_theta[None, :])[0],
        color="#dc2626",
        lw=2,
        label="True $y(t)$",
    )
    ax.scatter(system.t_eval, ref_x, color="black", s=16, zorder=5, label="Noisy obs")
    ax.set_xlabel("Time $t$")
    ax.set_ylabel("$x_1(t) + x_2(t)$")
    ax.set_title("Posterior Predictive Check")
    ax.legend(fontsize=8)

    fig.suptitle("Biexponential 2-Compartment ODE: Local (2-Fold) Identifiability", fontsize=13)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "biexponential_bimodal.png"), dpi=160)
    plt.close(fig)


def _plot_summary(results: list[dict[str, Any]], out_dir: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    colors = ["#2563eb", "#f59e0b", "#10b981"]

    # Panel 1: TARP calibration curves
    ax = axes[0]
    ax.plot([0, 1], [0, 1], "k--", lw=1.5, label="Ideal calibration")
    for idx, res in enumerate(results):
        al = np.asarray(res["tarp_alphas"])
        ecp = np.asarray(res["tarp_ecp_mean"])
        std = np.asarray(res["tarp_ecp_std"])
        c = colors[idx % len(colors)]
        ax.plot(al, ecp, lw=2, color=c, label=f"{res['system']} (MAE={res['tarp_ecp_mae']:.3f})")
        ax.fill_between(al, ecp - std, ecp + std, color=c, alpha=0.15)
    ax.set_xlabel(r"Credibility level $\alpha$")
    ax.set_ylabel("Expected Coverage Probability (ECP)")
    ax.set_title("TARP Posterior Calibration (Lemos et al., 2023)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)

    # Panel 2: Empirical Identifiability Spectrum (prior-normalized eigenvalues)
    ax = axes[1]
    x_offset = 0
    ticks: list[float] = []
    tick_labels: list[str] = []
    for idx, res in enumerate(results):
        ev = np.asarray(res["spectrum_median_eigvals"])
        c = colors[idx % len(colors)]
        xs = np.arange(len(ev)) + x_offset
        ax.bar(xs, ev, color=c, alpha=0.85, label=res["system"])
        for k, x_pos in enumerate(xs):
            ticks.append(float(x_pos))
            tick_labels.append(f"$\\lambda_{k + 1}$")
        x_offset += len(ev) + 1
    ax.axhline(1.0, color="#dc2626", ls="--", lw=1.4, label=r"Prior variance ($\lambda = 1$)")
    ax.set_xticks(ticks)
    ax.set_xticklabels(tick_labels, fontsize=8)
    ax.set_ylabel(
        r"Median $\lambda_k(\Sigma_{\mathrm{prior}}^{-1/2}\Sigma_{\mathrm{post}}\Sigma_{\mathrm{prior}}^{-1/2})$"
    )
    ax.set_title("Empirical Identifiability Spectrum (Log-Space)")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "summary_calibration_and_spectrum.png"), dpi=160)
    plt.close(fig)


@logger.catch(reraise=True)
def main() -> None:
    parser = argparse.ArgumentParser(description="FMPE ODE parameter estimation & identifiability")
    parser.add_argument(
        "--systems",
        nargs="+",
        default=list(ODE_SYSTEMS.keys()),
        choices=list(ODE_SYSTEMS.keys()),
        help="ODE benchmark systems to run",
    )
    parser.add_argument("--n-train", type=int, default=40_000)
    parser.add_argument("--n-test", type=int, default=200)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--num-blocks", type=int, default=5)
    parser.add_argument("--alpha-time", type=float, default=1.0)
    parser.add_argument("--sigma-min", type=float, default=1e-3)
    parser.add_argument("--solver-steps", type=int, default=40)
    parser.add_argument("--n-samples-eval", type=int, default=400)
    parser.add_argument("--n-samples-ref", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", default="outputs/fmpe_identifiability")
    parser.add_argument("--weights-dir", default="weights")
    parser.add_argument("--eval-only", action="store_true", help="Load existing weights and eval")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(args.weights_dir, exist_ok=True)

    results: list[dict[str, Any]] = []
    for sys_idx, name in enumerate(args.systems):
        system = ODE_SYSTEMS[name]()
        weights_path = os.path.join(args.weights_dir, f"fmpe_{name}.safetensors")
        if args.eval_only and os.path.exists(weights_path):
            model, standardizer, _ = ConditionalVelocityMLP.load_bundle(weights_path)
            logger.info(f"[{name}] Loaded existing bundle from {weights_path}")
        else:
            model, standardizer, _ = train_system(
                system,
                n_train=args.n_train,
                epochs=args.epochs,
                batch_size=args.batch_size,
                lr=args.lr,
                hidden_dim=args.hidden_dim,
                num_blocks=args.num_blocks,
                alpha_time=args.alpha_time,
                sigma_min=args.sigma_min,
                seed=args.seed + sys_idx * 100,
                weights_path=weights_path,
            )
        res = evaluate_system(
            system,
            model,
            standardizer,
            n_test=args.n_test,
            n_samples_eval=args.n_samples_eval,
            n_samples_ref=args.n_samples_ref,
            solver_steps=args.solver_steps,
            seed=args.seed + sys_idx * 100,
            out_dir=args.out_dir,
        )
        results.append(res)

    _plot_summary(results, args.out_dir)
    metrics_path = os.path.join(args.out_dir, "metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(results, f, indent=2)
    logger.info(f"Saved plots and metrics to {args.out_dir}/")


if __name__ == "__main__":
    main()
