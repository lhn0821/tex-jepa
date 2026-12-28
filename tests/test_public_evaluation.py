"""Public tests for representation diagnostics and frozen/refit probe protocols."""

from __future__ import annotations

import numpy as np
import pytest

from texjepa.evaluation.probes import (
    evaluate_frozen_probe,
    evaluate_refit_probe,
    fit_logistic,
    refit_group_oof_probe,
    select_c_on_validation,
)
from texjepa.evaluation.representation import (
    correlation_metrics,
    cosine_uniformity_metrics,
    linear_cka,
    spectrum_metrics,
    summarize_representation,
    variance_metrics,
)


def _toy_representation(seed: int = 0, n: int = 240, dim: int = 20) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.normal(size=(n, dim))


def test_spectrum_metrics_known_structure():
    rng = np.random.default_rng(1)
    # 128 cells, 16 features, but only first 4 dimensions carry variance.
    Z = np.zeros((128, 16))
    Z[:, :4] = rng.normal(size=(128, 4))
    m = spectrum_metrics(Z)
    assert m["dim"] == 16 and m["n_cells"] == 128
    assert m["effective_rank"] == pytest.approx(4.0, abs=0.15)
    assert m["effective_rank_normalized"] == pytest.approx(m["effective_rank"] / 16.0, abs=1e-12)
    assert m["top10_energy_ratio"] == pytest.approx(1.0, abs=1e-9)
    assert m["max_rank"] == min(127, 16)
    dense = rng.normal(size=(2000, 32))
    dm = spectrum_metrics(dense)
    assert dm["effective_rank"] > m["effective_rank"] * 3
    assert dm["effective_rank_normalized"] > 0.5


def test_representation_metrics_validation_and_dead_dimensions():
    with pytest.raises(ValueError, match="2-D"):
        spectrum_metrics(np.zeros(5))
    with pytest.raises(ValueError, match="at least 2 rows"):
        spectrum_metrics(np.zeros((1, 4)))
    bad = np.ones((4, 3), dtype=float)
    bad[0, 0] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        spectrum_metrics(bad)
    Z = np.random.default_rng(2).normal(size=(80, 6))
    Z[:, 4:] = 0.0
    vm = variance_metrics(Z)
    assert vm["dead_dims_var_lt_1e-8"] == 2
    assert vm["min_dim_var"] <= 1e-8
    cm = correlation_metrics(Z)
    assert cm["n_valid_dims"] == 4
    assert 0.0 <= cm["mean_abs_offdiag_corr"] <= 1.0


def test_cosine_uniformity_and_cka_properties():
    rng = np.random.default_rng(3)
    Z = rng.normal(size=(500, 12))
    cm = cosine_uniformity_metrics(Z, n_sample=200, n_pairs=5000, seed=7)
    assert {"pairwise_cosine_mean", "uniformity_log_est", "n_pairs"} <= set(cm)
    assert -1.0 <= cm["pairwise_cosine_mean"] <= 1.0
    assert cm["n_pairs"] <= 5000
    assert np.isfinite(cm["uniformity_log_est"])
    # identical rows repeated give cosine 1 and zero uniformity for positive scale
    aligned = np.ones((20, 3))
    am = cosine_uniformity_metrics(aligned, n_pairs=2000, seed=1)
    assert am["pairwise_cosine_mean"] == pytest.approx(1.0, abs=1e-6)
    a = rng.normal(size=(120, 8))
    b = rng.normal(size=(120, 5))
    assert linear_cka(a, a) == pytest.approx(1.0, abs=1e-6)
    assert linear_cka(a, b) == pytest.approx(linear_cka(b, a), abs=1e-9)
    with pytest.raises(ValueError, match="same cells"):
        linear_cka(a[:10], b[:9])
    full = summarize_representation(Z, cosine_n_pairs=3000)
    for key in ("effective_rank", "dead_dims_var_lt_1e-8", "mean_abs_offdiag_corr", "pairwise_cosine_mean"):
        assert key in full


def _probe_data(seed: int = 42):
    rng = np.random.default_rng(seed)
    n_tr, n_val, n_te = 180, 90, 120
    X = rng.normal(size=(n_tr + n_val + n_te, 10))
    w = np.array([1.5, -1.0, 0.8, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    score = X @ w + 0.7 * rng.normal(size=len(X))
    y = (score > np.median(score)).astype(int)
    Z = X.copy()
    groups = np.array([f"g{i % 24}" for i in range(len(Z))])
    return (
        Z[:n_tr], y[:n_tr],
        Z[n_tr:n_tr + n_val], y[n_tr:n_tr + n_val],
        Z[n_tr + n_val:], y[n_tr + n_val:],
        groups[n_tr + n_val:],
    )


def test_frozen_probe_selects_c_on_validation_not_test_labels():
    Ztr, ytr, Zva, yva, Zte, yte, groups = _probe_data()
    res = evaluate_frozen_probe(Ztr, ytr, Zva, yva, Zte, yte, groups_test=groups)
    assert res["protocol"] == "frozen_train_fit_probe"
    assert res["selected_C"] in (0.01, 0.1, 1.0, 10.0)
    assert res["selection_val_auroc"] is not None
    assert len(res["selection_grid"]) == 4
    assert res["metrics"]["auroc"] > 0.8
    assert res["metrics"]["n_groups"] == len(np.unique(groups))
    assert res["probabilities"].shape == yte.shape
    # Flipping test labels must not change C selection (validation-only rule).
    res_flipped = evaluate_frozen_probe(Ztr, ytr, Zva, yva, Zte, 1 - yte, groups_test=groups)
    assert res_flipped["selected_C"] == res["selected_C"]
    assert res_flipped["selection_val_auroc"] == res["selection_val_auroc"]
    assert res_flipped["metrics"]["auroc"] == pytest.approx(1.0 - res["metrics"]["auroc"], abs=1e-9)
    # Without validation selection, C is fixed at 1.0 and no grid is used.
    fixed = evaluate_frozen_probe(Ztr, ytr, Zva, yva, Zte, yte, select_on_validation=False)
    assert fixed["selected_C"] == 1.0 and fixed["selection_grid"] is None


def test_probe_helpers_and_refit_group_oof():
    Ztr, ytr, Zva, yva, Zte, yte, groups = _probe_data(7)
    sel = select_c_on_validation(Ztr, ytr, Zva, yva, C_grid=(0.1, 1.0))
    assert sel["selected_C"] in (0.1, 1.0)
    clf = fit_logistic(Ztr, ytr, C=1.0)
    assert clf.coef_.shape == (1, Ztr.shape[1])
    refit = evaluate_refit_probe(Zte, yte, groups, C=1.0, n_splits=5, max_iter=500)
    assert refit["protocol"] == "refit_group_oof_probe"
    assert refit["n_folds"] == 5
    assert refit["metrics"]["n_cells"] == len(yte)
    assert np.isfinite(refit["metrics"]["auroc"])
    oof, folds = refit_group_oof_probe(Zte, yte, groups, C=1.0, n_splits=5, max_iter=500)
    assert folds == 5 and oof.shape == yte.shape
    # One-class or too-few-group data returns NaN probabilities rather than a fake score.
    bad_oof, bad_folds = refit_group_oof_probe(Zte, np.zeros_like(yte), groups, n_splits=5)
    assert bad_folds == 0 and np.isnan(bad_oof).all()
    with pytest.raises(ValueError, match="equal length"):
        refit_group_oof_probe(Zte, yte, groups[:-1])
