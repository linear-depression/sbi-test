"""Stage 2 prior and vectorized Gaussian set simulator returning shape (n, k, 1)."""

import torch
from sbi.utils import BoxUniform


def get_prior(n: int = 5000):
    """Return a 2D BoxUniform prior over (mu, log_sigma) in [-3, 3] x [-1, 1]."""
    prior = BoxUniform(
        low=torch.tensor([-3.0, -1.0]),
        high=torch.tensor([3.0, 1.0]),
    )

    return prior


def simulate_data(theta, k: int = 20):
    """Simulate k i.i.d. Gaussian observations per parameter row, shaped (n, k, 1)."""
    n = theta.shape[0]
    eps = torch.randn(n, k)
    x = theta[:, 0:1] + torch.exp(theta[:, 1:2])*eps

    return x.unsqueeze(-1)