"""Stage 3 training helpers: from-scratch NPE and LF->HF multifidelity fine-tuning."""

from sbi.neural_nets import posterior_nn
from sbi.inference import NPE
import torch
import copy

def train_npe(prior, theta, x, batch_size: int = 200):
    """Train a fresh Zuko Neural Spline Flow from random initialization."""
    neural_posterior = posterior_nn(model="zuko_nsf")

    # Setup the inference procedure
    inference = NPE(prior=prior, density_estimator=neural_posterior)

    # Train the density estimator
    density_estimator = inference.append_simulations(theta, x).train(training_batch_size = batch_size)

    # Build the posterior
    posterior = inference.build_posterior(density_estimator)

    return density_estimator, posterior 

def finetune_mf_npe(lf_estimator, prior, theta_hf, x_hf, lr=1e-4, batch_size: int = 200):
    """Clone a pre-trained low-fidelity estimator and fine-tune on high-fidelity data."""
    inference = NPE(
        prior=prior,
        density_estimator=lambda batch_theta, batch_x: copy.deepcopy(lf_estimator),
    ) 

    density_estimator = inference.append_simulations(theta_hf, x_hf).train(learning_rate = lr, stop_after_epochs = 20, training_batch_size = batch_size)

    posterior = inference.build_posterior(density_estimator)

    return density_estimator, posterior