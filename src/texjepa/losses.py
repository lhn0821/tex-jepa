"""JEPA latent prediction loss with anti-collapse variance/covariance terms."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def jepa_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Negative cosine similarity between predicted and stop-gradient target codes."""
    return (1.0 - F.cosine_similarity(pred, target.detach(), dim=-1)).mean()


def variance_loss(z: torch.Tensor, gamma: float = 1.0) -> torch.Tensor:
    """VICReg-style variance hinge to keep latent dimensions alive."""
    std = torch.sqrt(z.var(dim=0, unbiased=False) + 1e-4)
    return F.relu(gamma - std).mean()


def covariance_loss(z: torch.Tensor) -> torch.Tensor:
    """Bounded VICReg-style off-diagonal correlation penalty.

    Standardizing each latent dimension first keeps the covariance term in
    [0, 1] and avoids the gradient explosion seen with an unnormalized sqrt
    covariance penalty on scRNA-seq inputs.
    """
    batch = z.shape[0]
    if batch < 2:
        return z.new_tensor(0.0)
    z = z - z.mean(dim=0, keepdim=True)
    z = z / (z.std(dim=0, unbiased=False, keepdim=True) + 1e-4)
    cov = (z.T @ z) / (batch - 1)
    off_diag = cov - torch.diag(torch.diag(cov))
    return off_diag.pow(2).sum() / max(z.shape[1] * (z.shape[1] - 1), 1)


class TexJEPALoss(nn.Module):
    """L = L_JEPA + lambda_var * L_var + lambda_cov * L_cov."""

    def __init__(self, lambda_var: float = 0.1, lambda_cov: float = 0.1) -> None:
        super().__init__()
        self.lambda_var = lambda_var
        self.lambda_cov = lambda_cov

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> dict[str, torch.Tensor]:
        l_jepa = jepa_loss(pred, target)
        l_var = variance_loss(pred) + variance_loss(target.detach())
        l_cov = covariance_loss(pred) + covariance_loss(target.detach())
        total = l_jepa + self.lambda_var * l_var + self.lambda_cov * l_cov
        return {"loss": total, "jepa": l_jepa.detach(), "var": l_var.detach(), "cov": l_cov.detach()}
