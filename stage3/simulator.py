"""Stage 3 prior and 2-fidelity Ornstein-Uhlenbeck (OU) SDE simulator."""

import torch
from sbi.utils import BoxUniform
from math import sqrt

def get_prior():
    """Return a 2D BoxUniform prior over (alpha, sigma) in [0.2, 2.0]^2."""
    prior = BoxUniform(
        low=torch.tensor([0.2, 0.2]),
        high=torch.tensor([2.0, 2.0]),
    )
    return prior

def simulate_ou(theta, dt = 0.01, T = 5.0):
    """Simulate OU trajectories via Euler-Maruyama and return 4 summary statistics (n, 4)."""
    n = theta.shape[0]
    n_steps = round(T / dt)
    x_curr = torch.zeros(n)
    snapshots = []
    record_every = round(0.25 / dt)

    # Step trajectories forward and subsample at 20 shared timestamps (t = 0.25 ... 5.00)
    alpha, sigma = theta[:, 0], theta[:, 1]
    for step in range(1, n_steps + 1):
        x_curr = x_curr - alpha * x_curr * dt + sigma * sqrt(dt) * torch.randn(n)
        if step % record_every == 0: snapshots.append(x_curr.clone())
    traj = torch.stack(snapshots, dim = 1)

    # mean
    s1 = traj.mean(dim=1)

    # log of standard deviation
    s2 = torch.log(traj.std(dim=1) + 1e-6)

    # lag-1 autocorrelation
    a = traj[:, :-1]
    b = traj[:, 1:]
    a_c = a - a.mean(dim=1, keepdim=True)
    b_c = b - b.mean(dim=1, keepdim=True)
    s3 = (a_c * b_c).sum(dim=1) / (torch.sqrt((a_c ** 2).sum(dim=1) * (b_c ** 2).sum(dim=1)) + 1e-6)

    # log mean squared increment
    diff = traj[:, 1:] - traj[:, :-1]
    s4 = torch.log((diff ** 2).mean(dim=1) + 1e-6)

    return torch.stack([s1, s2, s3, s4], dim = 1)



    