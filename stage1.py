"""Stage 1: From-scratch Neural Posterior Estimation (NPE) with PyTorch and Zuko.

Trains a conditional Neural Spline Flow (NSF) on a 2-parameter Gaussian simulator
theta = (mu, log_sigma) and compares learned posterior samples against exact
2D grid contours.
"""

import torch
from torch.utils.data import TensorDataset, DataLoader, random_split
import zuko
import matplotlib.pyplot as plt

def simulate_data(n: int = 5000, k: int = 10):
    """Draw n prior pairs (mu, log_sigma) and simulate k i.i.d. Gaussian observations each."""
    # Sample unconstrained parameter pairs from uniform prior bounds
    mu = torch.empty(n, 1).uniform_(-3.0, 3.0)
    log_sigma = torch.empty(n, 1).uniform_(-1.0, 1.0)
    sigma = torch.exp(log_sigma)

    # Stack parameters into a single (n, 2) tensor
    theta = torch.cat([mu, log_sigma], dim = 1)

    # Broadcast (n, 1) parameters across (n, k) standard normal draws
    eps = torch.randn(n, k)
    x = mu + sigma*eps

    return x, theta

def make_loaders(theta, x, batch_size):
    """Wrap (theta, x) into a 90/10 train/validation DataLoader pair."""
    dataset = TensorDataset(theta, x)
    train, val = random_split(dataset, [4500, 500])

    train_loader = DataLoader(train, batch_size = batch_size, shuffle = True)
    val_loader = DataLoader(val, batch_size = batch_size, shuffle = False)

    return train_loader, val_loader

def train(flow, train_loader, val_loader):
    """Optimize the normalizing flow by minimizing negative log-likelihood."""
    optimizer = torch.optim.Adam(flow.parameters(), lr = 1e-3)

    for epoch in range(50):
        losses = []
        val_losses = []

        flow.train()
        for theta_batch, x_batch in train_loader:
            loss = -flow(x_batch).log_prob(theta_batch).mean()
            loss.backward()

            optimizer.step()
            optimizer.zero_grad()

            losses.append(loss.detach())

        flow.eval()
        with torch.no_grad():
            for theta_batch, x_batch in val_loader:
                val_losses.append(-flow(x_batch).log_prob(theta_batch).mean())
        losses = torch.stack(losses)
        val_mean = torch.stack(val_losses).mean().item()
        print(f"({epoch:02d}) train: {losses.mean().item():.3f} | val: {val_mean:.3f}")
        
        

def evaluate_and_plot(flow, x_obs, mu_true, log_sigma_true):
    """Sample from the trained flow and compare against exact 2D grid contours."""
    flow.eval()
    with torch.no_grad():
        samples = flow(x_obs).sample((5000,))

    mu_grid = torch.linspace(-3.0, 3.0, 100)
    ls_grid = torch.linspace(-1.0, 1.0, 100)
    MU, LS = torch.meshgrid(mu_grid, ls_grid, indexing = "ij")
    SIG = torch.exp(LS)

    log_lik  = torch.distributions.Normal(MU.unsqueeze(-1), SIG.unsqueeze(-1)).log_prob(x_obs).sum(dim=-1)
    post_exact = torch.exp(log_lik - log_lik.max())

    # plot 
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
    fig.savefig("stage1_posterior.png", dpi=150)

if __name__ == "__main__":
    # simulate the data
    x, theta = simulate_data()

    # make loader objects
    train_loader, val_loader = make_loaders(theta, x, 128)

    # create a normalizing flow
    flow = zuko.flows.NSF(features = 2, context = 10, transforms = 3, hidden_features = (64, 64))

    # train
    train(flow, train_loader, val_loader)

    # create a data set
    mu_true, log_sigma_true = 0, -0.3
    x_obs = mu_true + torch.exp(torch.tensor(log_sigma_true)) * torch.randn(10)

    # evaluate
    evaluate_and_plot(flow, x_obs, mu_true, log_sigma_true)

