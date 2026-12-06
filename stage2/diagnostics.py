"""Stage 2 posterior visualization and global calibration diagnostics (SBC & TARP)."""

import matplotlib.pyplot as plt
import torch
from sbi.diagnostics import run_sbc, run_tarp
from sbi.analysis import sbc_rank_plot, plot_tarp

def plot_single_posterior(posterior, x_obs, mu_true, log_sigma_true):
    """Compare NPE posterior samples against exact 2D grid contours on one test dataset."""
    with torch.no_grad():
        samples = posterior.sample((5000,), x = x_obs)
    
        mu_grid = torch.linspace(-3.0, 3.0, 100)
        ls_grid = torch.linspace(-1.0, 1.0, 100)
        MU, LS = torch.meshgrid(mu_grid, ls_grid, indexing = "ij")
        SIG = torch.exp(LS)
    
        log_lik  = torch.distributions.Normal(MU.unsqueeze(-1), SIG.unsqueeze(-1)).log_prob(x_obs.squeeze()).sum(dim=-1)
        post_exact = torch.exp(log_lik - log_lik.max())
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
  
    # 1. 2D Joint Posterior: Zuko samples vs. exact contours
    axes[0].scatter(samples[:, 0], samples[:, 1], s=4, alpha=0.15, label="NPE samples")
    axes[0].contour(MU, LS, post_exact, levels=6, cmap="Reds")
    axes[0].plot(mu_true, log_sigma_true, "k*", markersize=12, label="True theta")
    axes[0].set_xlabel("mu")
    axes[0].set_ylabel("log_sigma")
    axes[0].set_xlim(-3, 3)
    axes[0].set_ylim(-1, 1)
    axes[0].legend()
  
    # 2. 1D Marginals
    axes[1].hist(samples[:, 0], bins=40, density=True, alpha=0.6)
    axes[1].axvline(mu_true, color="k", linestyle="--", label="True mu")
    axes[1].set_title("Marginal: mu")
  
    axes[2].hist(samples[:, 1], bins=40, density=True, alpha=0.6)
    axes[2].axvline(log_sigma_true, color="k", linestyle="--", label="True log_sigma")
    axes[2].set_title("Marginal: log_sigma")
  
    fig.tight_layout()
    fig.savefig("stage2_posterior.png", dpi=150)

def run_calibration_checks(posterior, theta_test, x_test):
    """Run Simulation-Based Calibration (ECDF) and TARP joint coverage diagnostics."""
    # 1. Simulation-Based Calibration
    ranks, dap_samples = run_sbc(theta_test, x_test, posterior, num_posterior_samples=1000)
    fig_sbc, axes_sbc = sbc_rank_plot(ranks, num_posterior_samples=1000, plot_type='cdf', parameter_labels=["mu", "log_sigma"])
    fig_sbc.savefig("stage2_sbc.png", dpi=150)

    # 2. Expected Coverage Curve
    ecp, alpha = run_tarp(theta_test, x_test, posterior, num_posterior_samples=1000)
    fig_tarp, ax_tarp = plot_tarp(ecp, alpha)
    fig_tarp.savefig("stage2_tarp.png", dpi=150)
