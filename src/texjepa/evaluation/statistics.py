"""Statistical utilities for patient/group-level uncertainty quantification.

The cell is the unit of observation, but cells from the same patient/sample
group are not independent. Confidence intervals for benchmark metrics must
therefore resample *groups*, not cells. These helpers implement:

* ``bootstrap_metric_ci``: group-level percentile bootstrap CI for a metric;
* ``paired_bootstrap_diff``: paired group bootstrap difference between two
  models evaluated on the same cells/groups (e.g. Tex-JEPA vs. no-TME);
* ``bh_fdr``: Benjamini-Hochberg FDR adjustment;
* ``summarize_seeds``: mean / SD / min / max across repeated seeds.

All functions are deterministic given ``seed`` and return plain Python types.
"""

from __future__ import annotations

from typing import Callable, Iterable, Mapping, Sequence

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    roc_auc_score,
)


def _resolve_metric(metric: str | Callable[[np.ndarray, np.ndarray], float]) -> Callable[[np.ndarray, np.ndarray], float]:
    if callable(metric):
        return metric

    def auc_sklearn(y_true: np.ndarray, y_prob: np.ndarray) -> float:
        if len(np.unique(y_true)) < 2:
            return float("nan")
        return float(roc_auc_score(y_true, y_prob))

    def auprc(y_true: np.ndarray, y_prob: np.ndarray) -> float:
        if len(np.unique(y_true)) < 2:
            return float("nan")
        return float(average_precision_score(y_true, y_prob))

    def acc(y_true: np.ndarray, y_prob: np.ndarray) -> float:
        return float(accuracy_score(y_true, (y_prob >= 0.5).astype(int)))

    def ba(y_true: np.ndarray, y_prob: np.ndarray) -> float:
        pred = (y_prob >= 0.5).astype(int)
        if len(np.unique(y_true)) < 2:
            return float("nan")
        return float(balanced_accuracy_score(y_true, pred))

    def mf1(y_true: np.ndarray, y_prob: np.ndarray) -> float:
        pred = (y_prob >= 0.5).astype(int)
        if len(np.unique(y_true)) < 2:
            return float("nan")
        return float(f1_score(y_true, pred, average="macro"))

    table: dict[str, Callable[[np.ndarray, np.ndarray], float]] = {
        "auroc": auc_sklearn,
        "auprc": auprc,
        "accuracy": acc,
        "balanced_accuracy": ba,
        "macro_f1": mf1,
    }
    key = metric.lower()
    if key not in table:
        raise ValueError(f"Unknown metric {metric!r}; choose from {sorted(table)} or pass a callable")
    return table[key]


def _group_indices(groups: np.ndarray) -> tuple[np.ndarray, list[np.ndarray]]:
    groups = np.asarray(groups)
    uniq = np.unique(groups)
    if uniq.size < 2:
        raise ValueError("At least two independent groups are required for group-level bootstrap")
    idx_by_group = [np.where(groups == g)[0] for g in uniq]
    return uniq, idx_by_group


def bootstrap_metric_ci(
    y_true: Sequence[int] | np.ndarray,
    y_prob: Sequence[float] | np.ndarray,
    groups: Sequence[str] | np.ndarray,
    metric: str | Callable[[np.ndarray, np.ndarray], float] = "auroc",
    n_boot: int = 1000,
    seed: int = 0,
    alpha: float = 0.05,
) -> dict[str, float | int | list[float]]:
    """Group-level percentile bootstrap CI for a binary classification metric.

    Each bootstrap replicate resamples groups with replacement (not cells) and
    pools the selected groups' cells to compute the metric. Missing classes in
    a replicate are skipped; if no replicate is valid a NaN CI is returned.
    """
    y = np.asarray(y_true)
    p = np.asarray(y_prob, dtype=float)
    g = np.asarray(groups)
    if not (len(y) == len(p) == len(g)):
        raise ValueError("y_true, y_prob and groups must have equal length")
    fn = _resolve_metric(metric)
    _, idx_by_group = _group_indices(g)
    n_groups = len(idx_by_group)
    rng = np.random.default_rng(seed)
    point = float(fn(y, p))
    vals: list[float] = []
    for _ in range(int(n_boot)):
        pick = rng.integers(0, n_groups, size=n_groups)
        idx = np.concatenate([idx_by_group[j] for j in pick])
        if len(np.unique(y[idx])) < 2:
            continue
        v = float(fn(y[idx], p[idx]))
        if np.isfinite(v):
            vals.append(v)
    if not vals:
        return {"point": point, "ci_low": float("nan"), "ci_high": float("nan"),
                "n_boot": 0, "n_groups": n_groups, "alpha": alpha}
    lo, hi = np.percentile(vals, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return {
        "point": point,
        "ci_low": float(lo),
        "ci_high": float(hi),
        "n_boot": len(vals),
        "n_groups": n_groups,
        "alpha": alpha,
    }


def paired_bootstrap_diff(
    y_true: Sequence[int] | np.ndarray,
    prob_a: Sequence[float] | np.ndarray,
    prob_b: Sequence[float] | np.ndarray,
    groups: Sequence[str] | np.ndarray,
    metric: str | Callable[[np.ndarray, np.ndarray], float] = "auroc",
    n_boot: int = 1000,
    seed: int = 0,
    alpha: float = 0.05,
) -> dict[str, float | int | list[float]]:
    """Paired group bootstrap for ``metric(a) - metric(b)`` on identical cells.

    Models ``a`` and ``b`` must be evaluated on the same cells in the same
    order. Each replicate resamples groups and computes the difference on the
    same resampled cells for both models, preserving the pairing.
    """
    y = np.asarray(y_true)
    pa = np.asarray(prob_a, dtype=float)
    pb = np.asarray(prob_b, dtype=float)
    g = np.asarray(groups)
    if not (len(y) == len(pa) == len(pb) == len(g)):
        raise ValueError("y_true, prob_a, prob_b and groups must have equal length")
    fn = _resolve_metric(metric)
    _, idx_by_group = _group_indices(g)
    n_groups = len(idx_by_group)
    rng = np.random.default_rng(seed)
    point = float(fn(y, pa) - fn(y, pb))
    vals: list[float] = []
    for _ in range(int(n_boot)):
        pick = rng.integers(0, n_groups, size=n_groups)
        idx = np.concatenate([idx_by_group[j] for j in pick])
        if len(np.unique(y[idx])) < 2:
            continue
        diff = fn(y[idx], pa[idx]) - fn(y[idx], pb[idx])
        if np.isfinite(diff):
            vals.append(float(diff))
    if not vals:
        return {"point": point, "ci_low": float("nan"), "ci_high": float("nan"),
                "p_two_sided": float("nan"), "n_boot": 0, "n_groups": n_groups}
    arr = np.asarray(vals)
    lo, hi = np.percentile(arr, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    p_two = float(2 * min((arr <= 0).mean(), (arr >= 0).mean()))
    return {
        "point": point,
        "ci_low": float(lo),
        "ci_high": float(hi),
        "p_two_sided": min(1.0, p_two),
        "n_boot": int(len(arr)),
        "n_groups": n_groups,
        "alpha": alpha,
    }


def bh_fdr(p_values: Sequence[float] | np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg adjusted q-values (NaN-safe; order preserved)."""
    p = np.asarray(p_values, dtype=float)
    q = np.full(p.shape, np.nan, dtype=float)
    mask = np.isfinite(p)
    if not mask.any():
        return q
    idx = np.where(mask)[0]
    order = idx[np.argsort(p[idx])]
    m = len(order)
    prev = 1.0
    for rank in range(m - 1, -1, -1):
        i = order[rank]
        val = min(prev, p[i] * m / (rank + 1))
        q[i] = min(val, 1.0)
        prev = val
    return q


def summarize_seeds(per_seed: Iterable[Mapping[str, float]] | Sequence[Mapping[str, float]]) -> dict[str, dict[str, float]]:
    """Summarise one or more per-seed metric dicts as ``mean``, ``std``, ``min``, ``max``.

    Uses sample standard deviation (ddof=1) when more than one seed is given;
    with a single seed ``std`` is NaN and ``n_seeds`` is reported.
    """
    rows = list(per_seed)
    if not rows:
        return {}
    keys = sorted({k for row in rows for k in row if isinstance(row[k], (int, float))})
    out: dict[str, dict[str, float]] = {}
    for key in keys:
        vals = np.asarray([row[key] for row in rows if key in row], dtype=float)
        vals = vals[np.isfinite(vals)]
        if vals.size == 0:
            continue
        out[key] = {
            "mean": float(vals.mean()),
            "std": float(vals.std(ddof=1)) if vals.size > 1 else float("nan"),
            "min": float(vals.min()),
            "max": float(vals.max()),
            "n_seeds": int(vals.size),
        }
    return out
