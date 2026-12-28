"""Required baseline methods sharing the same patient-level split."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import GroupKFold

from .data.dataset import TexJEPADataset
from .models import AutoEncoderBaseline, TexJEPA
from .train import get_device


def pca_logreg_baseline(
    bundle: dict[str, Any],
    n_components: int = 50,
    n_splits: int = 5,
    fit_bundle: dict[str, Any] | None = None,
) -> dict[str, dict[str, float]]:
    """PCA + LogisticRegression with patient-grouped cross-validation per split."""
    results: dict[str, dict[str, float]] = {}
    src = fit_bundle or bundle
    for split, loader in bundle["loaders"].items():
        ds: TexJEPADataset = loader.dataset
        X = ds.X.numpy()
        labels = ds.obs["exhaustion_label"].astype(int)
        groups = ds.obs["patient_id"].astype(str)
        valid = labels >= 0  # only target cells carry exhaustion labels
        # Fit PCA on the training data only to avoid leakage.
        train_ds = src["loaders"]["train"].dataset
        pca = PCA(n_components=min(n_components, X.shape[1], len(train_ds) - 1))
        pca.fit(train_ds.X.numpy())
        z = pca.transform(X)
        results[split] = _grouped_probe(z[valid], labels[valid], groups[valid], n_splits)
    return results


def _grouped_probe(z: np.ndarray, y: np.ndarray, groups: np.ndarray, n_splits: int) -> dict[str, float]:
    z = np.asarray(z)
    if z.ndim == 1:
        z = z[:, None]
    n_splits = min(n_splits, len(np.unique(groups)))
    if len(np.unique(y)) < 2 or n_splits < 2:
        return {"auroc": float("nan"), "auprc": float("nan"), "macro_f1": float("nan"), "balanced_accuracy": float("nan")}
    oof = np.zeros(len(y), dtype=np.float64)
    for tr, te in GroupKFold(n_splits=n_splits).split(z, y, groups):
        if len(np.unique(y[tr])) < 2:
            continue
        clf = LogisticRegression(max_iter=1000, class_weight="balanced")
        clf.fit(z[tr], y[tr])
        oof[te] = clf.predict_proba(z[te])[:, 1]
    pred = (oof >= 0.5).astype(int)
    return {
        "auroc": float(roc_auc_score(y, oof)),
        "auprc": float(average_precision_score(y, oof)),
        "macro_f1": float(f1_score(y, pred, average="macro")),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
    }


def train_supervised_mlp(
    bundle: dict[str, Any],
    cfg: dict[str, Any],
    epochs: int = 20,
    eval_loader=None,
    legacy_probe: bool = False,
) -> dict[str, dict[str, float]]:
    """Supervised MLP baseline evaluated on the held-out test split.

    Parameters
    ----------
    legacy_probe:
        If True, reproduce the v0.3 protocol where the MLP's test-set
        probabilities were fed to a *second* GroupKFold logistic-regression
        probe fitted on test labels (not a pure held-out evaluation). The
        default ``False`` computes metrics directly from the MLP's test
        predictions using the shared :func:`texjepa.evaluate.binary_metrics`.
    """
    device = get_device(cfg["train"]["device"])
    ds: TexJEPADataset = bundle["loaders"]["train"].dataset
    in_dim = ds.X.shape[1]
    hidden = cfg["model"]["hidden_dim"]
    model = nn.Sequential(
        nn.LayerNorm(in_dim),
        nn.Linear(in_dim, hidden),
        nn.GELU(),
        nn.Dropout(cfg["model"]["dropout"]),
        nn.Linear(hidden, cfg["model"]["latent_dim"]),
        nn.GELU(),
        nn.Linear(cfg["model"]["latent_dim"], 2),
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["train"]["lr"])
    train_loader, test_loader = bundle["loaders"]["train"], eval_loader or bundle["loaders"]["test"]
    for _ in range(epochs):
        model.train()
        for batch in train_loader:
            valid = batch["label"] >= 0
            if not valid.any():
                continue
            x, y = batch["context"][valid].to(device), batch["label"][valid].to(device)
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(x), y)
            loss.backward()
            opt.step()
    model.eval()
    zs, ys, gs = [], [], []
    with torch.no_grad():
        for batch in test_loader:
            valid = batch["label"] >= 0
            if not valid.any():
                continue
            zs.append(model(batch["context"][valid].to(device)).cpu().numpy())
            ys.append(batch["label"][valid].numpy())
            gs.extend([str(p) for p, ok in zip(batch["patient_id"], valid.tolist(), strict=True) if ok])
    logits = np.concatenate(zs, axis=0)
    probs = torch.softmax(torch.from_numpy(logits), dim=-1).numpy()[:, 1]
    y_true = np.concatenate(ys)
    groups = np.asarray(gs)
    if legacy_probe:
        return {"test": _grouped_probe(probs, y_true, groups, cfg["eval"]["n_splits"])}
    from .evaluate import binary_metrics

    return {"test": binary_metrics(y_true, probs, groups=groups)}


def train_autoencoder(
    bundle: dict[str, Any],
    cfg: dict[str, Any],
    epochs: int = 20,
    eval_loader=None,
) -> dict[str, dict[str, float]]:
    """Reconstruction-based AutoEncoder baseline on held-out test split."""
    from .evaluate import evaluate_split

    device = get_device(cfg["train"]["device"])
    ds: TexJEPADataset = bundle["loaders"]["train"].dataset
    model = AutoEncoderBaseline(ds.X.shape[1], cfg["model"]["latent_dim"], cfg["model"]["hidden_dim"]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["train"]["lr"])
    train_loader = bundle["loaders"]["train"]
    for _ in range(epochs):
        model.train()
        for batch in train_loader:
            x = batch["context"].to(device)
            opt.zero_grad(set_to_none=True)
            recon, _ = model(x)
            loss = F.mse_loss(recon, x)
            loss.backward()
            opt.step()
    return {"test": evaluate_split(model, eval_loader or bundle["loaders"]["test"], device, cfg["eval"]["n_splits"])}


def build_vanilla_jepa(cfg: dict[str, Any], n_genes: int, tme_dim: int) -> TexJEPA:
    """JEPA without the microenvironment encoder (w/o TME ablation)."""
    return TexJEPA(n_genes=n_genes, tme_dim=tme_dim, use_tme=False, **{
        k: cfg["model"][k] for k in ("hidden_dim", "latent_dim", "cell_layers", "tme_layers", "predictor_layers", "dropout", "ema_decay")
    })
