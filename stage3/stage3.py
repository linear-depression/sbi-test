"""Stage 3 entry point: LF-only vs. HF-only vs. MF-NPE benchmark on the OU SDE."""

from simulator import get_prior, simulate_ou
from models import train_npe, finetune_mf_npe
from evaluate import compute_c2st_scores, plot_posterior_comparison, plot_tarp_comparison
import torch

if __name__ == "__main__":
    # Simulate data
    prior = get_prior()
    lf_theta = prior.sample((5000, ))
    hf_theta = prior.sample((100, ))
    hf_oracle_theta = prior.sample((10000, ))
    x_lf = simulate_ou(lf_theta, 0.25, 5)
    x_hf = simulate_ou(hf_theta, 0.01, 5)
    x_hf_oracle = simulate_ou(hf_oracle_theta, 0.01, 5)

    # Train
    lf_est, lf_post = train_npe(prior, lf_theta, x_lf)
    hf_est, hf_post = train_npe(prior, hf_theta, x_hf)
    mf_est, mf_post = finetune_mf_npe(lf_est, prior, hf_theta, x_hf)
    oracle_est, oracle_post = train_npe(prior, hf_oracle_theta, x_hf_oracle)
    posteriors = {"lf": lf_post,
                  "hf": hf_post,
                  "mf": mf_post}
    
    # Evaluate
    theta_test = prior.sample((200,))
    x_test_hf = simulate_ou(theta_test, dt=0.01)
    c2st_summary = compute_c2st_scores(posteriors, oracle_post, x_test_hf[:20])
    plot_posterior_comparison(posteriors, oracle_post, x_test_hf[0], theta_test[0], c2st_summary = c2st_summary)
    plot_tarp_comparison(posteriors, theta_test, x_test_hf)