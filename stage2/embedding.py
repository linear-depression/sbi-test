"""Permutation-invariant DeepSets summary network for i.i.d. observation sets."""

import torch
import torch.nn as nn


class DeepSets(nn.Module):
    """Maps an unordered set (..., k, in_dim) to a fixed summary vector (..., out_dim)."""

    def __init__(self, in_dim = 1, hidden_dim = 32, out_dim = 8):
        super().__init__()
        # Per-observation feature extractor applied independently across the k points
        self.phi = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU()
        )
        # Outer network mapping pooled features to the final context vector
        self.rho = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, out_dim)
        )

    def forward(self, x):
        x = self.phi(x)
        x = x.mean(dim = -2)  # Mean-pool over the observation axis (works for batched & unbatched inputs)
        x = self.rho(x)
        return x


if __name__ == "__main__":
    net = DeepSets()
    x = torch.randn(4, 20, 1)
    out = net(x)
    print("Batched output shape:", out.shape)
    assert out.shape == (4, 8)

    x_shuf = x[:, torch.randperm(20), :]
    is_invariant = torch.allclose(out, net(x_shuf), atol=1e-6)
    print("Permutation invariant:", is_invariant)
    assert is_invariant

    x_single = torch.randn(20, 1)
    out_single = net(x_single)
    print("Unbatched output shape:", out_single.shape)
    assert out_single.shape == (8,)

