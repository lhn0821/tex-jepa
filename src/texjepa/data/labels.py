"""Deterministic exhaustion proxy-label construction with tie handling.

Historical (legacy) code used ``np.argsort(np.argsort(scores))`` which is
unstable for tied scores: identical raw scores could receive different ranks and
different binary labels, and row order could change the labels. The revised
method uses average ranks (row-order independent; equal scores get equal labels),
raises a clear error when labels cannot be defined (missing core genes, constant
scores), and returns provenance metadata.

Legacy behaviour is retained only when ``method="legacy"`` is explicitly
requested (for historical reproduction); new runs default to ``"revised"``.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
from scipy.stats import rankdata

from .constants import CORE_EXHAUSTION_GENES

LABEL_METHODS = ("revised", "legacy")


def assign_exhaustion_labels(
    raw_score: np.ndarray,
    is_target: np.ndarray,
    quantile: float = 0.5,
    method: str = "revised",
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Turn a continuous core-gene score into percentile score and binary labels.

    Parameters
    ----------
    raw_score:
        Continuous expression-derived score for all cells (mean of core genes).
    is_target:
        Boolean mask of cells eligible for the exhaustion label (CD8+ T cells).
    quantile:
        Fraction labelled high (e.g. 0.5 = top 50% by percentile).
    method:
        ``"revised"`` (default): average-rank percentiles, identical scores get
        identical labels, constant/all-tied target scores raise ``ValueError``.
        ``"legacy"``: v0.3 double-argsort behaviour (kept for historical
        reproduction only; tie-unstable).

    Returns
    -------
    score_percentile, label, metadata
    """
    if method not in LABEL_METHODS:
        raise ValueError(f"Unknown label method {method!r}; expected one of {LABEL_METHODS}")
    if not 0.0 < float(quantile) < 1.0:
        raise ValueError("quantile must be in (0, 1)")
    raw = np.asarray(raw_score, dtype=np.float64).ravel()
    mask = np.asarray(is_target, dtype=bool).ravel()
    if raw.shape != mask.shape:
        raise ValueError("raw_score and is_target must have the same length")
    if not mask.any():
        raise ValueError("No target cells available for exhaustion label construction")

    n = int(mask.sum())
    values = raw[mask]
    uniq = np.unique(values)
    if method == "revised" and uniq.size < 2:
        raise ValueError(
            "Exhaustion scores are constant (or missing) across target cells; "
            "cannot define a valid binary exhaustion task. Check core marker genes and QC."
        )

    percentile = np.zeros(len(raw), dtype=np.float32)
    if method == "legacy":
        if n == 1:
            raise ValueError("Need at least 2 target cells for legacy ranking")
        ranked = (np.argsort(np.argsort(values)) / max(n - 1, 1)).astype(np.float32)
    else:
        if n == 1:
            raise ValueError("Need at least 2 target cells for label construction")
        ranks = rankdata(values, method="average")
        ranked = ((ranks - 1.0) / (n - 1)).astype(np.float32)
    percentile[mask] = ranked

    threshold = 1.0 - float(quantile)
    label = np.full(len(raw), -1, dtype=np.int64)
    high = ranked >= threshold
    label[mask] = high.astype(np.int64)

    meta: dict[str, Any] = {
        "label_method": f"{method}_double_argsort" if method == "legacy" else "revised_average_rank",
        "quantile": float(quantile),
        "percentile_threshold": float(threshold),
        "n_target": n,
        "n_unique_scores": int(uniq.size),
        "n_high": int(label[mask].sum()),
        "n_low": int((label[mask] == 0).sum()),
        "tie_handling": (
            "unstable argsort (legacy; identical scores may receive different labels)"
            if method == "legacy"
            else "average rank; identical scores receive identical percentile and label; ties at threshold are high"
        ),
    }
    if uniq.size >= 2:
        counts = {float(v): int((values == v).sum()) for v in uniq}
        max_count = max(counts.values())
        meta["n_tied_groups"] = int(sum(1 for c in counts.values() if c > 1))
        meta["max_tie_size"] = int(max_count)
    else:
        meta["n_tied_groups"] = 1 if n > 0 else 0
        meta["max_tie_size"] = n
    return percentile, label, meta


def compute_core_score(
    X,
    genes: Sequence[str],
    core_genes: Sequence[str] = CORE_EXHAUSTION_GENES,
    context: str = "",
) -> np.ndarray:
    """Mean expression of core exhaustion genes; raises if any required gene is missing."""
    gene_to_idx = {str(g): i for i, g in enumerate(genes)}
    missing = [g for g in core_genes if g not in gene_to_idx]
    if missing:
        where = f" ({context})" if context else ""
        raise ValueError(
            f"Missing core exhaustion genes required for label construction{where}: {missing}. "
            "Cannot define the canonical 8-gene exhaustion proxy label."
        )
    idx = [gene_to_idx[g] for g in core_genes]
    sub = X[:, idx]
    if hasattr(sub, "toarray"):
        sub = sub.toarray()
    return np.asarray(sub, dtype=np.float32).mean(axis=1)


def assign_exhaustion_labels_train_calibrated(
    raw_score: np.ndarray,
    is_target: np.ndarray,
    train_mask: np.ndarray,
    quantile: float = 0.5,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Split-first exhaustion labels calibrated ONLY on training-split target cells.

    The percentile scale is the empirical CDF of training CD8+ T cell scores:
    ``pct(x) = (# training target cells with score < x) / n_train_target``.
    The binarisation threshold (``pct >= 1 - quantile``) is therefore fitted
    solely on the training split and then applied unchanged to validation/test
    cells. Equal scores receive equal percentiles and equal labels (ties at the
    threshold fall into the high class). Constant training scores raise.
    """
    if not 0.0 < float(quantile) < 1.0:
        raise ValueError("quantile must be in (0, 1)")
    raw = np.asarray(raw_score, dtype=np.float64).ravel()
    target = np.asarray(is_target, dtype=bool).ravel()
    train = np.asarray(train_mask, dtype=bool).ravel()
    if raw.shape != target.shape or raw.shape != train.shape:
        raise ValueError("raw_score, is_target and train_mask must have the same length")
    fit_mask = target & train
    n_fit = int(fit_mask.sum())
    if n_fit < 2:
        raise ValueError("Need at least 2 labelled training target cells to calibrate the exhaustion threshold")
    train_scores = raw[fit_mask]
    uniq = np.unique(train_scores)
    if uniq.size < 2:
        raise ValueError(
            "Exhaustion scores are constant across training target cells; cannot define a valid binary exhaustion task."
        )
    sorted_train = np.sort(train_scores)
    pct = np.searchsorted(sorted_train, raw, side="left") / float(n_fit)
    threshold = 1.0 - float(quantile)
    label = np.full(len(raw), -1, dtype=np.int64)
    high_fit = pct[fit_mask] >= threshold
    label[target] = (pct[target] >= threshold).astype(np.int64)
    if not high_fit.any() or high_fit.all():
        raise ValueError(
            f"Train-calibrated threshold at quantile={quantile} yields a single class on the training split "
            f"(n_high={int(high_fit.sum())}/{n_fit}); adjust quantile or inspect tie distribution."
        )
    meta: dict[str, Any] = {
        "label_method": "revised_train_calibrated_cdf",
        "fit_split": "train",
        "quantile": float(quantile),
        "percentile_threshold": float(threshold),
        "n_train_target": int(n_fit),
        "n_target": int(target.sum()),
        "n_unique_train_scores": int(uniq.size),
        "n_high": int(label[target].sum()) if target.any() else 0,
        "n_low": int((label[target] == 0).sum()),
        "n_high_train": int(high_fit.sum()),
        "n_low_train": int((~high_fit).sum()),
        "tie_handling": "training-split empirical CDF; identical scores receive identical percentile/label; ties at threshold high",
        "n_tied_groups": int((np.unique(train_scores, return_counts=True)[1] > 1).sum()),
        "max_tie_size": int(np.unique(train_scores, return_counts=True)[1].max()),
    }
    return pct.astype(np.float32), label, meta
