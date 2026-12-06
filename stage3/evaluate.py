import torch
import matplotlib.pyplot as plt
from sbi.utils.metrics import c2st
from sbi.diagnostics import run_tarp


def compute_c2st_scores(posteriors, oracle_posterior, x_test_c2st, num_samples=1000):
    """Evaluate mean +/- std C2ST against the oracle posterior across unseen HF observations."""
    scores = {name: [] for name in posteriors}

    for i in range(x_test_c2st.shape[0]):
        x_o = x_test_c2st[i]
        ref = oracle_posterior.sample((num_samples,), x=x_o, show_progress_bars=False)

        for name, post in posteriors.items():
            samples = post.sample((num_samples,), x=x_o, show_progress_bars=False)
            score = c2st(samples, ref).item()
            scores[name].append(score)

    print("\n--- C2ST vs. Oracle (0.50 = ideal, 1.00 = poor) ---")
    summary = {}
    for name, vals in scores.items():
        t = torch.tensor(vals)
        mean_val, std_val = t.mean().item(), t.std().item()
        summary[name] = (mean_val, std_val)
        print(f"  {name:30s}: {mean_val:.3f} +/- {std_val:.3f}")

    return summary


def plot_posterior_comparison(
    posteriors,
    oracle_posterior,
    x_obs,
    theta_true,
    c2st_summary=None,
    out_path="stage3_comparison.png",
):
    """Side-by-side 2D posterior scatter plots against Oracle samples on one HF observation."""
    oracle_samples = oracle_posterior.sample((3000,), x=x_obs, show_progress_bars=False)

    fig, axes = plt.subplots(1, len(posteriors), figsize=(14, 4.3), sharex=True, sharey=True)
    if len(posteriors) == 1:
        axes = [axes]

    for ax, (name, post) in zip(axes, posteriors.items()):
        samples = post.sample((3000,), x=x_obs, show_progress_bars=False)

        ax.scatter(
            oracle_samples[:, 0], oracle_samples[:, 1],
            s=6, alpha=0.15, color="tab:red", label="Oracle (10k HF)"
        )
        ax.scatter(
            samples[:, 0], samples[:, 1],
            s=6, alpha=0.20, color="tab:blue", label=name
        )
        ax.plot(theta_true[0], theta_true[1], "k*", markersize=12, label="True theta")

        title = name
        if c2st_summary and name in c2st_summary:
            mean_val, _ = c2st_summary[name]
            title = f"{name}\n(C2ST = {mean_val:.3f})"
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("alpha (mean reversion)")
        ax.set_xlim(0.2, 2.0)
        ax.set_ylim(0.2, 2.0)
        ax.legend(fontsize=8, loc="upper right")

    axes[0].set_ylabel("sigma (volatility)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_tarp_comparison(
    posteriors,
    theta_test,
    x_test_hf,
    num_posterior_samples=1000,
    out_path="stage3_tarp.png",
):
    """Overlay TARP expected-coverage curves for all models on the same HF test set."""
    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    ax.plot([0, 1], [0, 1], "k--", linewidth=1.5, label="Ideal")

    for name, post in posteriors.items():
        ecp, alpha = run_tarp(
            theta_test,
            x_test_hf,
            post,
            num_posterior_samples=num_posterior_samples,
            show_progress_bar=False,
        )
        ax.plot(alpha, ecp, linewidth=2.0, label=name)

    ax.set_xlabel("Credibility level (alpha)")
    ax.set_ylabel("Expected coverage (ECP)")
    ax.set_title("TARP Joint Calibration on High-Fidelity Test Set")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.legend(fontsize=9, loc="lower right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
