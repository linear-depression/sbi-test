"""Stage 2 entry point: DeepSets embedding + Zuko NSF in sbi with SBC & TARP checks."""

from simulator import get_prior, simulate_data
from embedding import DeepSets
from sbi.neural_nets import posterior_nn
from sbi.inference import NPE
import torch
from diagnostics import plot_single_posterior, run_calibration_checks

if __name__ == "__main__":
    # Simulate data
    prior = get_prior()
    theta = prior.sample((5000, ))
    x = simulate_data(theta)

    # Run embedding
    embedding_net = DeepSets()
    neural_posterior = posterior_nn(model="zuko_nsf", embedding_net=embedding_net)

    # Setup the inference procedure
    inference = NPE(prior=prior, density_estimator=neural_posterior)

    # Train the density estimator
    density_estimator = inference.append_simulations(theta, x).train()

    # Build the posterior
    posterior = inference.build_posterior(density_estimator)

    # Simulation with "true" data
    theta_true = torch.tensor([[0.0, -0.3]])
    x_obs = simulate_data(theta_true)[0]

    # Single test 
    plot_single_posterior(posterior, x_obs, 0.0, -0.3)

    # Global calibration
    theta_test = prior.sample((300,))
    x_test = simulate_data(theta_test)
    run_calibration_checks(posterior, theta_test, x_test)

