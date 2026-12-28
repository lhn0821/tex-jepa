"""Frozen and refit linear probe protocols for representation evaluation.

Two protocols are intentionally kept separate:

``frozen_train_fit_probe``
    A logistic-regression probe is fit once on a training representation
    (with regularization ``C`` selected on validation only) and then applied
    unchanged to a held-out or external cohort. It is the primary protocol used
    for fair comparisons because the classifier cannot adapt to test labels or
    to altered input conditions.

``refit_group_oof_probe``
    A logistic-regression probe is refit with GroupKFold out-of-fold
    predictions inside the evaluated cohort (the historical RC3-style
    protocol). It is transductive within the evaluated cohort and can adapt to
    condition-specific feature changes; it is reported as a secondary protocol.

These functions expose reusable logic for the public benchmark and for running
the same protocols on user-provided representations. They do not read any
private data or paths.
"""

from __future__ import annotations

from typing import Any, Iterable

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold

DEFAULT_C_GRID: tuple[float, ...] = (0.01, 0.1, 1.0, 10.0)


def _binary_metrics(y_true: np.ndarray, prob: np.ndarray) -> dict[str, float]:
    y = np.asarray(y_true).astype(int)
    p = np.asarray(prob, dtype=float)
    pred = (p >= 0.5).astype(int)
    return {
        "auroc": float(roc_auc_score(y, p)),
        "auprc": float(average_precision_score(y, p)),
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
        "n_cells": int(len(y)),
        "n_groups": 0,
    }


def fit_logistic(
    Z: np.ndarray,
    y: np.ndarray,
    C: float = 1.0,
    max_iter: int = 2000,
) -> LogisticRegression:
    """Fit the shared balanced L2 logistic probe (lbfgs) on a representation."""
    clf = LogisticRegression(
        class_weight="balanced",
        solver="lbfgs",
        max_iter=int(max_iter),
        C=float(C),
    )
    clf.fit(np.asarray(Z, dtype=np.float64), np.asarray(y).astype(int))
    return clf


def select_c_on_validation(
    Z_train: np.ndarray,
    y_train: np.ndarray,
    Z_val: np.ndarray,
    y_val: np.ndarray,
    C_grid: Iterable[float] = DEFAULT_C_GRID,
    max_iter: int = 2000,
) -> dict[str, Any]:
    """Select logistic ``C`` using validation AUROC only (tie-break smaller C)."""
    rows: list[dict[str, float]] = []
    for C in C_grid:
        clf = fit_logistic(Z_train, y_train, C=C, max_iter=max_iter)
        prob_val = clf.predict_proba(np.asarray(Z_val, dtype=np.float64))[:, 1]
        rows.append({"C": float(C), "val_auroc": float(roc_auc_score(np.asarray(y_val).astype(int), prob_val))})
    best = max(rows, key=lambda r: (r["val_auroc"], -r["C"]))
    return {
        "selected_C": float(best["C"]),
        "val_auroc": float(best["val_auroc"]),
        "grid": rows,
        "protocol": "train_fit_probe_validation_auroc",
    }


def frozen_probe_predict(
    Z_train: np.ndarray,
    y_train: np.ndarray,
    Z_test: np.ndarray,
    C: float = 1.0,
    max_iter: int = 2000,
) -> tuple[np.ndarray, LogisticRegression]:
    """Fit on training representation only and predict unchanged on target cells."""
    clf = fit_logistic(Z_train, y_train, C=C, max_iter=max_iter)
    prob = clf.predict_proba(np.asarray(Z_test, dtype=np.float64))[:, 1]
    return np.asarray(prob, dtype=float), clf


def evaluate_frozen_probe(
    Z_train: np.ndarray,
    y_train: np.ndarray,
    Z_val: np.ndarray,
    y_val: np.ndarray,
    Z_test: np.ndarray,
    y_test: np.ndarray,
    groups_test: np.ndarray | None = None,
    C_grid: Iterable[float] = DEFAULT_C_GRID,
    select_on_validation: bool = True,
    max_iter: int = 2000,
) -> dict[str, Any]:
    """Evaluate a frozen train-fit probe with validation-only C selection.

    Returns metrics plus ``probabilities`` and ``selected_C``. No test labels are
    used to select the model or classifier regularization.
    """
    if select_on_validation:
        selection = select_c_on_validation(Z_train, y_train, Z_val, y_val, C_grid=C_grid, max_iter=max_iter)
        C = selection["selected_C"]
        val_auroc = selection["val_auroc"]
    else:
        selection = None
        C = 1.0
        val_auroc = None
    prob, clf = frozen_probe_predict(Z_train, y_train, Z_test, C=C, max_iter=max_iter)
    y_test_arr = np.asarray(y_test).astype(int)
    metrics = _binary_metrics(y_test_arr, prob)
    if groups_test is not None:
        metrics["n_groups"] = int(len(np.unique(np.asarray(groups_test).astype(str))))
    return {
        "protocol": "frozen_train_fit_probe",
        "selected_C": float(C),
        "selection_val_auroc": val_auroc,
        "selection_grid": selection["grid"] if selection else None,
        "metrics": metrics,
        "probabilities": prob,
        "classifier": clf,
    }


def refit_group_oof_probe(
    Z: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    C: float = 1.0,
    n_splits: int = 5,
    max_iter: int = 1000,
) -> tuple[np.ndarray, int]:
    """GroupKFold out-of-fold predictions fit inside the evaluated cohort.

    Cells from the same patient/sample group are never split across train and
    held-out folds. Folds whose training portion contains only one class mark
    their held-out rows as invalid (NaN probability) rather than silently
    leaving zeros.
    """
    Z_arr = np.asarray(Z, dtype=np.float64)
    y_arr = np.asarray(y).astype(int)
    g_arr = np.asarray(groups).astype(str)
    if len(Z_arr) != len(y_arr) or len(Z_arr) != len(g_arr):
        raise ValueError("Z, y and groups must have equal length")
    n_groups = int(len(np.unique(g_arr)))
    n_splits = min(int(n_splits), n_groups)
    if n_splits < 2 or len(np.unique(y_arr)) < 2:
        return np.full(len(y_arr), np.nan, dtype=float), 0
    oof = np.full(len(y_arr), np.nan, dtype=float)
    folds = 0
    splitter = GroupKFold(n_splits=n_splits)
    for tr, te in splitter.split(Z_arr, y_arr, g_arr):
        folds += 1
        if len(np.unique(y_arr[tr])) < 2:
            continue
        clf = fit_logistic(Z_arr[tr], y_arr[tr], C=C, max_iter=max_iter)
        oof[te] = clf.predict_proba(Z_arr[te])[:, 1]
    return oof, folds


def evaluate_refit_probe(
    Z: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    C: float = 1.0,
    n_splits: int = 5,
    max_iter: int = 1000,
) -> dict[str, Any]:
    """Evaluate the RC3-style within-cohort GroupKFold refit probe."""
    oof, folds = refit_group_oof_probe(Z, y, groups, C=C, n_splits=n_splits, max_iter=max_iter)
    valid = np.isfinite(oof)
    y_arr = np.asarray(y).astype(int)
    if int(valid.sum()) > 0:
        metrics = _binary_metrics(y_arr[valid], oof[valid])
    else:
        metrics = {"auroc": float("nan"), "auprc": float("nan"), "accuracy": float("nan"),
                   "balanced_accuracy": float("nan"), "macro_f1": float("nan"), "n_cells": 0, "n_groups": 0}
    metrics["n_groups"] = int(len(np.unique(np.asarray(groups).astype(str))))
    metrics["n_cells_excluded"] = int((~valid).sum())
    return {
        "protocol": "refit_group_oof_probe",
        "selected_C": float(C),
        "n_folds": int(folds),
        "metrics": metrics,
        "probabilities": oof,
    }
