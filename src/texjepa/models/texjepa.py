"""Tex-JEPA model: microenvironment-conditioned joint embedding prediction."""

from __future__ import annotations

import copy

import torch
import torch.nn as nn

from .encoders import EMAUpdater, MLPEncoder


class TexJEPA(nn.Module):
    """Predict the latent representation of held-out gene modules.

    z_cell = f_theta(x_context)
    z_tme  = g_phi(x_tme)
    z_hat  = P_psi([z_cell, z_tme])
    z_tgt  = sg(f_xi(x_target))     # f_xi is an EMA of f_theta

    For the ``w/o TME`` ablation, set ``tme_weight=0`` or pass zero TME vectors.
    """

    def __init__(
        self,
        n_genes: int,
        tme_dim: int,
        hidden_dim: int = 512,
        latent_dim: int = 128,
        cell_layers: int = 3,
        tme_layers: int = 2,
        predictor_layers: int = 3,
        dropout: float = 0.1,
        ema_decay: float = 0.99,
        use_tme: bool = True,
    ) -> None:
        super().__init__()
        self.use_tme = use_tme
        self.cell_encoder = MLPEncoder(n_genes, hidden_dim, latent_dim, cell_layers, dropout)
        self.target_encoder = copy.deepcopy(self.cell_encoder)
        for p in self.target_encoder.parameters():
            p.requires_grad_(False)
        self.tme_encoder = (
            MLPEncoder(tme_dim, hidden_dim, latent_dim, tme_layers, dropout) if use_tme else None
        )
        pred_in = latent_dim * (2 if use_tme else 1)
        self.predictor = MLPEncoder(pred_in, hidden_dim, latent_dim, predictor_layers, dropout)
        self.ema = EMAUpdater(ema_decay)

    @torch.no_grad()
    def update_target_encoder(self) -> None:
        self.ema.update(self.cell_encoder, self.target_encoder)

    def encode(self, context: torch.Tensor, tme: torch.Tensor) -> torch.Tensor:
        """Return the L2-normalized virtual T cell embedding used by downstream probes."""
        z_cell = torch.nn.functional.normalize(self.cell_encoder(context), dim=-1)
        if self.tme_encoder is not None:
            z_tme = torch.nn.functional.normalize(self.tme_encoder(tme), dim=-1)
            return torch.nn.functional.normalize(self.predictor(torch.cat([z_cell, z_tme], dim=-1)), dim=-1)
        return torch.nn.functional.normalize(self.predictor(z_cell), dim=-1)

    def forward(
        self, context: torch.Tensor, target: torch.Tensor, tme: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        z_cell = torch.nn.functional.normalize(self.cell_encoder(context), dim=-1)
        with torch.no_grad():
            z_target = torch.nn.functional.normalize(self.target_encoder(target), dim=-1)
        if self.tme_encoder is not None:
            z_tme = torch.nn.functional.normalize(self.tme_encoder(tme), dim=-1)
            z_hat = self.predictor(torch.cat([z_cell, z_tme], dim=-1))
        else:
            z_hat = self.predictor(z_cell)
        return torch.nn.functional.normalize(z_hat, dim=-1), z_target


class AutoEncoderBaseline(nn.Module):
    """Reconstruction-based baseline on the same context/target views."""

    def __init__(self, n_genes: int, latent_dim: int = 128, hidden_dim: int = 512) -> None:
        super().__init__()
        self.encoder = MLPEncoder(n_genes, hidden_dim, latent_dim, 3, 0.1)
        self.decoder = MLPEncoder(latent_dim, hidden_dim, n_genes, 2, 0.1)

    def encode(self, context: torch.Tensor, tme: torch.Tensor | None = None) -> torch.Tensor:
        return self.encoder(context)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.encoder(x)
        return self.decoder(z), z
