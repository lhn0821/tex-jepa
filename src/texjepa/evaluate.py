"""Downstream linear probing and patient-level evaluation metrics."""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import torch
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold
from torch.utils.data import DataLoader

from .evaluation.statistics import bootstrap_metric_ci
from .models import TexJEPA
from .train import get_device


def binary_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    scores: np.ndarray | None = None,
    groups: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute binary classification metrics at threshold 0.5."""
    y = np.asarray(y_true)
    p = np.asarray(y_prob, dtype=float)
    pred = (p >= 0.5).astype(int)
    out: dict[str, Any] = {
        "auroc": float(roc_auc_score(y, p)),
        "auprc": float(average_precision_score(y, p)),
        "macro_f1": float(f1_score(y, pred, average="macro")),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "accuracy": float(accuracy_score(y, pred)),
    }
    if scores is not None:
        out["spearman_score"] = float(spearmanr(p, scores).statistic)
    if groups is not None:
        out["n_patients"] = int(len(np.unique(groups)))
    out["n_cells"] = int(len(y))
    return out


def _nan_metrics(n_groups: int, n_cells: int) -> dict[str, float]:
    return {
        "auroc": float("nan"), "auprc": float("nan"), "macro_f1": float("nan"),
        "balanced_accuracy": float("nan"), "accuracy": float("nan"),
        "spearman_score": float("nan"),
        "n_patients": int(n_groups), "n_cells": int(n_cells),
    }


@torch.no_grad()
def extract_embeddings(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    eval_input_mode: str = "dataset",
) -> dict[str, np.ndarray]:
    """Extract virtual T cell embeddings for a DataLoader split.

    ``eval_input_mode``:
      * ``dataset`` / ``masked_context``: use the loader's context view (default; legacy behaviour).
      * ``full``: use the full standardized expression vector ``batch["x"]`` with no mask at inference
        (for controlled input-information fairness comparisons).
    """
    if eval_input_mode not in {"dataset", "masked_context", "full"}:
        raise ValueError(f"Unknown eval_input_mode {eval_input_mode!r}; expected dataset/masked_context/full")
    model.eval()
    embs, labels, scores, patients = [], [], [], []
    for batch in loader:
        if eval_input_mode == "full":
            context = batch["x"].to(device, non_blocking=True)
        else:
            context = batch["context"].to(device, non_blocking=True)
        tme = batch["tme"].to(device, non_blocking=True)
        z = model.encode(context, tme)
        valid = batch["label"] >= 0  # -1 marks non-target (TME context) cells
        if not valid.any():
            continue
        embs.append(z[valid].cpu().numpy())
        labels.append(batch["label"][valid].numpy())
        scores.append(batch["score"][valid].numpy())
        patients.extend([str(p) for p, ok in zip(batch["patient_id"], valid.tolist(), strict=True) if ok])
    if not embs:
        raise ValueError("No labelled target cells found in loader; check exhaustion_label and target_cell_type")
    return {
        "z": np.concatenate(embs, axis=0),
        "label": np.concatenate(labels, axis=0),
        "score": np.concatenate(scores, axis=0),
        "patient_id": np.asarray(patients),
    }


def patient_group_cv(
    z: np.ndarray,
    labels: np.ndarray,
    groups: np.ndarray,
    scores: np.ndarray | None = None,
    n_splits: int = 5,
    max_iter: int = 1000,
    n_bootstrap: int = 0,
    bootstrap_seed: int = 0,
) -> dict[str, float]:
    """GroupKFold logistic probe; never mixes cells from the same patient.

    If a training fold contains only one class, its held-out cells are excluded
    from the final OOF metrics with a warning (v0.3 silently left zero
    probabilities in the OOF array, biasing the metrics).
    """
    labels = np.asarray(labels)
    groups = np.asarray(groups)
    n_unique_groups = int(len(np.unique(groups)))
    n_splits = min(n_splits, n_unique_groups)
    if len(np.unique(labels)) < 2 or n_splits < 2:
        return _nan_metrics(n_unique_groups, len(labels))

    oof_prob = np.zeros(len(labels), dtype=np.float64)
    valid_mask = np.ones(len(labels), dtype=bool)
    splitter = GroupKFold(n_splits=n_splits)
    for fold, (tr, te) in enumerate(splitter.split(z, labels, groups), start=1):
        if len(np.unique(labels[tr])) < 2:
            valid_mask[te] = False
            warnings.warn(
                f"GroupKFold fold {fold} has a single class in training; "
                f"excluding {len(te)} held-out cells from OOF metrics.",
                UserWarning,
                stacklevel=2,
            )
            continue
        clf = LogisticRegression(max_iter=max_iter, class_weight="balanced")
        clf.fit(z[tr], labels[tr])
        oof_prob[te] = clf.predict_proba(z[te])[:, 1]

    y = labels[valid_mask]
    p = oof_prob[valid_mask]
    g = groups[valid_mask]
    sc = scores[valid_mask] if scores is not None else None
    if len(np.unique(y)) < 2:
        out = _nan_metrics(n_unique_groups, len(labels))
        out["n_cells_excluded"] = int((~valid_mask).sum())
        return out
    metrics: dict[str, Any] = binary_metrics(y, p, sc, g)
    metrics["n_cells_excluded"] = int((~valid_mask).sum())
    if n_bootstrap and n_bootstrap > 0:
        for metric_name in ("auroc", "auprc", "balanced_accuracy"):
            ci = bootstrap_metric_ci(y, p, g, metric=metric_name, n_boot=int(n_bootstrap), seed=int(bootstrap_seed))
            metrics[f"{metric_name}_ci95"] = [ci["ci_low"], ci["ci_high"]]
        metrics["bootstrap_n"] = int(n_bootstrap)
        metrics["bootstrap_seed"] = int(bootstrap_seed)
    return metrics


def evaluate_split(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    n_splits: int = 5,
    n_bootstrap: int = 0,
    bootstrap_seed: int = 0,
    eval_input_mode: str = "dataset",
) -> dict[str, float]:
    """Extract embeddings and run patient-grouped linear probing."""
    out = extract_embeddings(model, loader, device, eval_input_mode=eval_input_mode)
    return patient_group_cv(
        out["z"], out["label"], out["patient_id"], out["score"],
        n_splits=n_splits, n_bootstrap=n_bootstrap, bootstrap_seed=bootstrap_seed,
    )


def evaluate_model(
    model: TexJEPA,
    bundle: dict[str, Any],
    cfg: dict[str, Any],
) -> dict[str, dict[str, float]]:
    device = get_device(cfg["train"]["device"])
    model = model.to(device)
    n_boot = int(cfg.get("eval", {}).get("n_bootstrap", 0))
    boot_seed = int(cfg.get("eval", {}).get("bootstrap_seed", cfg.get("seed", 42)))
    eval_input_mode = str(cfg.get("eval", {}).get("eval_input_mode", "dataset"))
    return {
        split: evaluate_split(
            model, loader, device, cfg["eval"]["n_splits"],
            n_bootstrap=n_boot, bootstrap_seed=boot_seed, eval_input_mode=eval_input_mode,
        )
        for split, loader in bundle["loaders"].items()
    }
