"""Lightweight MLP encoders and EMA target update."""

from __future__ import annotations

import torch
import torch.nn as nn


class MLPEncoder(nn.Module):
    """LayerNorm-MLP encoder mapping sparse expression vectors to a latent code."""

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int = 512,
        out_dim: int = 128,
        n_layers: int = 3,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = [nn.LayerNorm(in_dim)]
        dim = in_dim
        for _ in range(max(1, n_layers)):
            layers.extend([nn.Linear(dim, hidden_dim), nn.GELU(), nn.Dropout(dropout)])
            dim = hidden_dim
        layers.append(nn.Linear(dim, out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class EMAUpdater:
    """Exponential moving average of the target encoder parameters."""

    def __init__(self, decay: float = 0.99) -> None:
        if not 0.0 <= decay < 1.0:
            raise ValueError("decay must be in [0, 1)")
        self.decay = decay
        self.updates = 0

    @torch.no_grad()
    def update(self, online: nn.Module, target: nn.Module) -> None:
        self.updates += 1
        decay = min(self.decay, (1 + self.updates) / (10 + self.updates))
        for p_online, p_target in zip(online.parameters(), target.parameters(), strict=True):
            p_target.mul_(decay).add_(p_online, alpha=1.0 - decay)
