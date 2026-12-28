"""Representation-quality diagnostics for frozen single-cell embeddings.

The functions in this module implement transparent, deterministic diagnostics used
in the Tex-JEPA controlled study:

* cumulative singular-value spectrum and spectral energy;
* entropy-based effective rank and participation ratio;
* per-dimension variance and dead/low-variance dimension counts;
* mean absolute off-diagonal correlation as a redundancy summary;
* pairwise cosine similarity and a Gaussian uniformity estimate;
* linear centered-kernel alignment (CKA).

They are descriptive geometric summaries. They do **not** prove that a model has
undergone complete representation collapse, nor do they establish a causal
mechanism or biological meaning.
"""

from __future__ import annotations

from typing import Any

import numpy as np


def _as_2d_float64(Z: np.ndarray) -> np.ndarray:
    arr = np.asarray(Z, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Representation matrix must be 2-D, got shape {arr.shape}")
    if arr.shape[0] < 2 or arr.shape[1] < 1:
        raise ValueError("Representation matrix needs at least 2 rows and 1 feature")
    if not np.isfinite(arr).all():
        raise ValueError("Representation matrix contains non-finite values")
    return arr


def spectrum_metrics(Z: np.ndarray, top_k: int = 10) -> dict[str, Any]:
    """Cumulative spectral energy, effective rank and participation ratio.

    Columns are centred; singular values are computed with a full SVD
    (``full_matrices=False``). Effective rank is the exponentiated Shannon
    entropy of normalized squared singular values ``p_i = s_i^2 / sum_j s_j^2``.
    It is a continuous measure of geometric dimensionality, not a count of genes
    or literal biological dimensions.
    """
    arr = _as_2d_float64(Z)
    n, d = arr.shape
    centred = arr - arr.mean(axis=0, keepdims=True)
    s = np.linalg.svd(centred, full_matrices=False, compute_uv=False)
    e = s**2
    total = float(e.sum())
    p = np.maximum(e, 0.0) / total if total > 0 else np.zeros_like(e)
    p_nz = p[p > 0]
    effective_rank = float(np.exp(-np.sum(p_nz * np.log(p_nz)))) if len(p_nz) else 0.0
    participation_ratio = float((total**2) / np.sum(e**2)) if float(np.sum(e**2)) > 0 else 0.0
    if total > 0:
        cum = np.cumsum(e / total)
        energy_ratios = (e / total)
    else:
        cum = np.zeros_like(e)
        energy_ratios = np.zeros_like(e)

    def cum_at(k: int) -> float:
        return float(cum[min(k - 1, len(cum) - 1)]) if len(cum) else 0.0

    n_dims_90 = int(np.searchsorted(cum, 0.90) + 1) if len(cum) and cum[-1] >= 0.90 else int(len(cum))
    return {
        "dim": int(d),
        "n_cells": int(n),
        "singular_values_first10": [float(x) for x in s[: min(top_k, len(s))]],
        "effective_rank": effective_rank,
        "effective_rank_normalized": effective_rank / d if d else 0.0,
        "participation_ratio": participation_ratio,
        "top1_energy_ratio": float(energy_ratios[0]) if len(energy_ratios) else 0.0,
        "top5_energy_ratio": float(energy_ratios[:5].sum()) if len(energy_ratios) else 0.0,
        "top10_energy_ratio": float(energy_ratios[:10].sum()) if len(energy_ratios) else 0.0,
        "cumvar_at_10": cum_at(10),
        "cumvar_at_32": cum_at(32),
        "cumvar_at_64": cum_at(64),
        "cumvar_at_128": cum_at(128),
        "n_dims_for_90pct": n_dims_90,
        "max_rank": int(min(n - 1, d)),
    }


def variance_metrics(Z: np.ndarray) -> dict[str, Any]:
    """Per-dimension variance summaries and dead/low-variance dimension counts."""
    arr = _as_2d_float64(Z)
    v = np.maximum(arr.var(axis=0), 0.0)
    mean_v = float(v.mean()) if len(v) else 0.0
    return {
        "mean_dim_var": mean_v,
        "median_dim_var": float(np.median(v)) if len(v) else 0.0,
        "min_dim_var": float(v.min()) if len(v) else 0.0,
        "max_dim_var": float(v.max()) if len(v) else 0.0,
        "dim_var_cv": float(v.std() / mean_v) if mean_v > 0 else 0.0,
        "dead_dims_var_lt_1e-8": int((v < 1e-8).sum()),
        "low_var_dims_lt_1e-4": int((v < 1e-4).sum()),
        "frac_dims_var_lt_1e-4": float((v < 1e-4).mean()),
    }


def correlation_metrics(Z: np.ndarray) -> dict[str, Any]:
    """Mean absolute off-diagonal Pearson correlation (feature redundancy)."""
    arr = _as_2d_float64(Z)
    d = arr.shape[1]
    if d < 2:
        return {
            "mean_abs_offdiag_corr": 0.0,
            "median_abs_offdiag_corr": 0.0,
            "p95_abs_offdiag_corr": 0.0,
            "max_abs_offdiag_corr": 0.0,
            "frac_abs_corr_gt_0.9": 0.0,
            "n_valid_dims": int(d),
        }
    sd = arr.std(axis=0)
    valid = sd > 1e-12
    if int(valid.sum()) < 2:
        return {
            "mean_abs_offdiag_corr": 0.0,
            "median_abs_offdiag_corr": 0.0,
            "p95_abs_offdiag_corr": 0.0,
            "max_abs_offdiag_corr": 0.0,
            "frac_abs_corr_gt_0.9": 0.0,
            "n_valid_dims": int(valid.sum()),
        }
    xs = (arr[:, valid] - arr[:, valid].mean(axis=0)) / sd[valid]
    corr = np.corrcoef(xs, rowvar=False)
    iu = np.triu_indices(corr.shape[0], k=1)
    abs_corr = np.abs(corr[iu])
    return {
        "mean_abs_offdiag_corr": float(abs_corr.mean()),
        "median_abs_offdiag_corr": float(np.median(abs_corr)),
        "p95_abs_offdiag_corr": float(np.percentile(abs_corr, 95)),
        "max_abs_offdiag_corr": float(abs_corr.max()),
        "frac_abs_corr_gt_0.9": float((abs_corr > 0.9).mean()),
        "n_valid_dims": int(valid.sum()),
    }


def cosine_uniformity_metrics(
    Z: np.ndarray,
    n_sample: int = 4000,
    n_pairs: int = 200_000,
    seed: int = 42,
) -> dict[str, Any]:
    """Pairwise cosine similarity and Gaussian uniformity on sampled cell pairs.

    ``uniformity_log_est`` is ``log E[exp(-2 ||u_i - u_j||^2)]`` over normalized
    rows (Wang & Isola, 2020 convention); more negative values indicate more
    uniformly spread directions. Pair sampling is deterministic for a given seed.
    """
    arr = _as_2d_float64(Z)
    rng = np.random.default_rng(int(seed))
    if len(arr) > n_sample:
        arr = arr[rng.choice(len(arr), size=n_sample, replace=False)]
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    unit = arr / np.maximum(norms, 1e-12)
    m = min(int(n_pairs), max(1000, len(unit) * (len(unit) - 1) // 2)) if len(unit) > 1 else 0
    if m <= 0:
        raise ValueError("Need at least two cells to compute pairwise cosine metrics")
    i = rng.integers(0, len(unit), size=m)
    j = rng.integers(0, len(unit), size=m)
    keep = i != j
    if not keep.any():
        i = np.arange(len(unit))
        j = (i + 1) % len(unit)
    else:
        i, j = i[keep], j[keep]
    cos = np.sum(unit[i] * unit[j], axis=1)
    sq = np.sum((unit[i] - unit[j]) ** 2, axis=1)
    t = -2.0 * sq
    tmax = float(t.max())
    log_uniformity = float(tmax + np.log(np.mean(np.exp(t - tmax))))
    return {
        "pairwise_cosine_mean": float(cos.mean()),
        "pairwise_cosine_std": float(cos.std()),
        "pairwise_cosine_p05": float(np.percentile(cos, 5)),
        "pairwise_cosine_p95": float(np.percentile(cos, 95)),
        "cosine_positive_fraction": float((cos > 0).mean()),
        "row_l2_mean": float(norms.mean()),
        "row_l2_std": float(norms.std()),
        "uniformity_log_est": log_uniformity,
        "n_pairs": int(len(cos)),
    }


def _standardized_centered_rows(X: np.ndarray, idx: np.ndarray) -> np.ndarray:
    A = np.asarray(X, dtype=np.float64)[idx]
    A = A - A.mean(axis=0, keepdims=True)
    sd = A.std(axis=0, keepdims=True)
    return A / np.maximum(sd, 1e-12)


def linear_cka(
    X: np.ndarray,
    Y: np.ndarray,
    max_cells: int = 2000,
    seed: int = 42,
) -> float:
    """Linear centered-kernel alignment (CKA) between two representations.

    Rows must correspond to the same cells. Feature dimensions may differ.
    For more than ``max_cells`` rows, a deterministic random subset is used.
    """
    Xa = np.asarray(X, dtype=np.float64)
    Ya = np.asarray(Y, dtype=np.float64)
    if Xa.ndim != 2 or Ya.ndim != 2:
        raise ValueError("X and Y must be 2-D arrays")
    if Xa.shape[0] != Ya.shape[0]:
        raise ValueError(f"X and Y must have the same cells: {Xa.shape[0]} vs {Ya.shape[0]}")
    n = Xa.shape[0]
    rng = np.random.default_rng(int(seed))
    idx = np.sort(rng.choice(n, size=max_cells, replace=False)) if n > max_cells else np.arange(n)
    A = _standardized_centered_rows(Xa, idx)
    B = _standardized_centered_rows(Ya, idx)
    K = A @ A.T
    L = B @ B.T
    K = K - K.mean(axis=0, keepdims=True) - K.mean(axis=1, keepdims=True) + K.mean()
    L = L - L.mean(axis=0, keepdims=True) - L.mean(axis=1, keepdims=True) + L.mean()
    denom = float(np.sqrt(np.sum(K * K) * np.sum(L * L)))
    return float(np.sum(K * L) / denom) if denom > 0 else float("nan")


def summarize_representation(
    Z: np.ndarray,
    *,
    include_cosines: bool = True,
    cosine_seed: int = 42,
    cosine_n_pairs: int = 200_000,
) -> dict[str, Any]:
    """Convenience wrapper returning spectrum, variance, correlation and cosine metrics."""
    out: dict[str, Any] = {}
    out.update(spectrum_metrics(Z))
    out.update(variance_metrics(Z))
    out.update(correlation_metrics(Z))
    if include_cosines:
        out.update(cosine_uniformity_metrics(Z, seed=cosine_seed, n_pairs=cosine_n_pairs))
    return out
