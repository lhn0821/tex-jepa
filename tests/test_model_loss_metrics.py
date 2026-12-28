"""Model shapes, loss finiteness, metrics, statistics and reproducibility."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from texjepa.evaluate import binary_metrics, patient_group_cv
from texjepa.evaluation.statistics import (
    bh_fdr,
    bootstrap_metric_ci,
    paired_bootstrap_diff,
    summarize_seeds,
)
from texjepa.losses import TexJEPALoss, covariance_loss, jepa_loss, variance_loss
from texjepa.models import AutoEncoderBaseline, TexJEPA


def test_model_forward_shapes_and_dimensions():
    torch.manual_seed(0)
    n_genes, tme_dim, b = 64, 64, 5
    model = TexJEPA(n_genes=n_genes, tme_dim=tme_dim, hidden_dim=32, latent_dim=16,
                    cell_layers=2, tme_layers=1, predictor_layers=2, dropout=0.0)
    ctx = torch.randn(b, n_genes)
    tgt = torch.randn(b, n_genes)
    tme = torch.randn(b, tme_dim)
    z_hat, z_target = model(ctx, tgt, tme)
    assert z_hat.shape == (b, 16) and z_target.shape == (b, 16)
    assert torch.allclose(z_hat.norm(dim=-1), torch.ones(b), atol=1e-5)
    assert torch.allclose(z_target.norm(dim=-1), torch.ones(b), atol=1e-5)
    # encode returns the normalized predictor output z; z_cell is cell_encoder output (latent_dim)
    z = model.encode(ctx, tme)
    assert z.shape == (b, 16)
    z_cell = torch.nn.functional.normalize(model.cell_encoder(ctx), dim=-1)
    assert z_cell.shape == (b, 16), "z_cell dimension must equal latent_dim (128 in v6), not hidden_dim"
    # target encoder params are frozen
    assert all(not p.requires_grad for p in model.target_encoder.parameters())
    # no-TME variant
    vanilla = TexJEPA(n_genes=n_genes, tme_dim=tme_dim, hidden_dim=32, latent_dim=16,
                      cell_layers=1, tme_layers=1, predictor_layers=1, use_tme=False)
    z_hat_v, z_t_v = vanilla(ctx, tgt, tme)
    assert z_hat_v.shape == (b, 16)
    assert vanilla.encode(ctx, tme).shape == (b, 16)
    assert vanilla.tme_encoder is None


def test_autoencoder_shapes():
    model = AutoEncoderBaseline(n_genes=50, latent_dim=12, hidden_dim=24)
    x = torch.randn(4, 50)
    recon, z = model(x)
    assert recon.shape == (4, 50) and z.shape == (4, 12)
    assert model.encode(x).shape == (4, 12)


def test_loss_terms_finite_and_bounded():
    torch.manual_seed(0)
    pred = torch.randn(32, 16)
    pred = torch.nn.functional.normalize(pred, dim=-1)
    target = torch.randn(32, 16)
    target = torch.nn.functional.normalize(target, dim=-1)
    crit = TexJEPALoss(lambda_var=0.1, lambda_cov=0.1)
    out = crit(pred, target)
    for k, v in out.items():
        assert torch.isfinite(v), f"{k} is not finite"
    assert float(jepa_loss(target, target)) == pytest.approx(0.0, abs=1e-6)
    assert float(jepa_loss(-target, target)) == pytest.approx(2.0, abs=1e-5)
    cov = covariance_loss(pred)
    assert torch.isfinite(cov) and 0.0 <= float(cov) <= 1.0 + 1e-6
    constant = torch.ones(10, 8)
    assert float(variance_loss(constant)) == pytest.approx(0.99, abs=1e-3)


def test_training_step_reduces_loss_and_updates_ema():
    torch.manual_seed(0)
    model = TexJEPA(n_genes=48, tme_dim=48, hidden_dim=32, latent_dim=12,
                    cell_layers=1, tme_layers=1, predictor_layers=1, dropout=0.0)
    before = [p.detach().clone() for p in model.target_encoder.parameters()]
    before_cell = [p.detach().clone() for p in model.cell_encoder.parameters()]
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    crit = TexJEPALoss(0.0, 0.01)
    ctx, tgt, tme = torch.randn(16, 48), torch.randn(16, 48), torch.randn(16, 48)
    losses = []
    for _ in range(3):
        opt.zero_grad()
        p, t = model(ctx, tgt, tme)
        loss = crit(p, t)["loss"]
        loss.backward()
        opt.step()
        model.update_target_encoder()
        losses.append(float(loss.detach()))
    assert all(math.isfinite(x) for x in losses)
    assert losses[-1] < losses[0]
    assert model.ema.updates == 3
    # target encoder moved toward online encoder via EMA but is not identical to initial copy
    after = list(model.target_encoder.parameters())
    assert any(not torch.allclose(a, b) for a, b in zip(before, after))
    assert any(not torch.allclose(a, b) for a, b in zip(before_cell, [p.detach() for p in model.cell_encoder.parameters()]))


def test_binary_metrics_correctness():
    y = np.array([0, 0, 1, 1, 0, 1, 1, 0])
    perfect = y.astype(float)
    inverted = 1.0 - perfect
    m_perfect = binary_metrics(y, perfect)
    assert m_perfect["auroc"] == pytest.approx(1.0)
    assert m_perfect["auprc"] == pytest.approx(1.0)
    assert m_perfect["accuracy"] == pytest.approx(1.0)
    assert m_perfect["balanced_accuracy"] == pytest.approx(1.0)
    assert m_perfect["macro_f1"] == pytest.approx(1.0)
    m_inv = binary_metrics(y, inverted)
    assert m_inv["auroc"] == pytest.approx(0.0)
    assert m_inv["accuracy"] == pytest.approx(0.0)
    m_half = binary_metrics(y, np.full(len(y), 0.5))
    assert m_half["auroc"] == pytest.approx(0.5)
    # known AUROC for a simple ranking
    y2 = np.array([0, 0, 1, 1])
    p2 = np.array([0.1, 0.4, 0.35, 0.8])
    # pairs: (0.1,0.35) ok, (0.1,0.8) ok, (0.4,0.35) wrong, (0.4,0.8) ok -> 3/4
    assert binary_metrics(y2, p2)["auroc"] == pytest.approx(0.75)


def test_patient_group_cv_and_single_class_fold_warning():
    rng = np.random.default_rng(0)
    # 6 groups x 10 cells, signal depends on group-level feature
    groups, labels, z = [], [], []
    for gi in range(6):
        g = f"G{gi}"
        y = gi % 2
        groups.extend([g] * 10)
        labels.extend([y] * 10)
        base = 1.5 if y else -1.5
        z.append(base + rng.normal(0, 0.5, size=(10, 4)))
    z = np.concatenate(z)
    labels = np.asarray(labels)
    groups = np.asarray(groups)
    m = patient_group_cv(z, labels, groups, n_splits=3, n_bootstrap=20, bootstrap_seed=0)
    assert m["auroc"] > 0.8
    assert m["n_patients"] == 6 and m["n_cells"] == 60
    assert "auroc_ci95" in m and m["auroc_ci95"][0] <= m["auroc_ci95"][1]
    assert m["n_cells_excluded"] == 0
    # single-class training fold: one group has both classes, others are single-class
    # construct 3 groups: G0 only 0, G1 only 0, G2 all 1 -> one fold has single class train
    g_single = np.array(["A"] * 4 + ["B"] * 4 + ["C"] * 4)
    y_single = np.array([0] * 8 + [1] * 4)
    z_single = np.random.default_rng(1).normal(size=(12, 3))
    with pytest.warns(UserWarning):
        m2 = patient_group_cv(z_single, y_single, g_single, n_splits=3)
    assert m2.get("n_cells_excluded", 0) >= 0


def test_statistics_helpers():
    q = bh_fdr([0.01, 0.04, 0.03, 0.5])
    assert np.allclose(q, [0.04, 0.0533333333, 0.0533333333, 0.5], atol=1e-6)
    assert np.isnan(bh_fdr([np.nan])[0])
    y = np.array([0, 0, 1, 1] * 10)
    p = np.array([0.1, 0.2, 0.8, 0.9] * 10)
    g = np.array([i % 4 for i in range(40)])
    ci = bootstrap_metric_ci(y, p, g, metric="auroc", n_boot=50, seed=0)
    assert ci["point"] == pytest.approx(1.0)
    assert ci["ci_low"] <= ci["point"] <= ci["ci_high"] or ci["n_boot"] == 0
    diff_same = paired_bootstrap_diff(y, p, p, g, metric="auroc", n_boot=50, seed=0)
    assert diff_same["point"] == pytest.approx(0.0)
    diff = paired_bootstrap_diff(y, p, np.array([0.4, 0.6, 0.4, 0.6] * 10), g, metric="auroc", n_boot=50, seed=0)
    assert diff["point"] > 0
    assert diff["ci_low"] <= diff["point"] <= diff["ci_high"]
    summ = summarize_seeds([{"auroc": 0.7}, {"auroc": 0.8}, {"auroc": 0.75}])
    assert summ["auroc"]["mean"] == pytest.approx(0.75)
    assert summ["auroc"]["std"] == pytest.approx(0.05)
    assert summ["auroc"]["n_seeds"] == 3
    with pytest.raises(ValueError):
        bootstrap_metric_ci([0, 1], [0.1, 0.9], [1, 1])  # one group only
