"""RC2 label reliability tests: tie handling, row permutation, constant scores, missing markers."""

from __future__ import annotations

import numpy as np
import pytest

from texjepa.data.constants import CORE_EXHAUSTION_GENES
from texjepa.data.labels import assign_exhaustion_labels, compute_core_score


def test_legacy_reproduces_tie_bug_20_identical_scores():
    scores = np.full(20, 0.7)
    mask = np.ones(20, dtype=bool)
    pct, label, meta = assign_exhaustion_labels(scores, mask, quantile=0.5, method="legacy")
    assert meta["n_high"] == 10 and meta["n_low"] == 10
    assert meta["label_method"] == "legacy_double_argsort"
    # identical raw scores receive different labels under legacy ordering
    assert set(np.unique(label)) == {0, 1}
    assert len(np.unique(pct)) == 20


def test_legacy_row_order_changes_per_cell_labels():
    scores = np.array([0.0] * 10 + [0.0] * 10)  # all tied
    mask = np.ones(20, dtype=bool)
    _, label1, _ = assign_exhaustion_labels(scores, mask, method="legacy")
    perm = np.arange(20)[::-1]
    _, label2_perm, _ = assign_exhaustion_labels(scores[perm], mask, method="legacy")
    label2 = np.empty_like(label2_perm)
    label2[perm] = label2_perm
    assert not np.array_equal(label1, label2), "legacy labels depend on row order for tied scores"


def test_revised_constant_scores_raise():
    scores = np.full(20, 0.0)
    mask = np.ones(20, dtype=bool)
    with pytest.raises(ValueError, match="constant"):
        assign_exhaustion_labels(scores, mask, method="revised")


def test_revised_ties_same_label_and_row_order_invariant():
    rng = np.random.default_rng(0)
    base = np.array([0.0] * 10 + [1.0] * 10 + [2.0] * 5)
    mask = np.ones(len(base), dtype=bool)
    pct, label, meta = assign_exhaustion_labels(base, mask, quantile=0.5, method="revised")
    # identical raw scores receive identical percentiles and labels
    for val in np.unique(base):
        idx = base == val
        assert len(np.unique(pct[idx])) == 1
        assert len(np.unique(label[idx])) == 1
    assert meta["label_method"] == "revised_average_rank"
    assert meta["n_high"] + meta["n_low"] == meta["n_target"] == len(base)
    assert meta["n_unique_scores"] == 3
    assert meta["max_tie_size"] == 10
    # row permutation invariance
    perm = rng.permutation(len(base))
    pct2_perm, label2_perm, meta2 = assign_exhaustion_labels(base[perm], mask, quantile=0.5, method="revised")
    assert np.allclose(pct2_perm, pct[perm])
    assert np.array_equal(label2_perm, label[perm])
    assert meta2["n_high"] == meta["n_high"]
    # boundary ties go high under average-rank >= threshold
    vals = np.array([0.0, 0.0, 1.0, 1.0, 2.0])
    _, lab, _ = assign_exhaustion_labels(vals, np.ones(5, bool), quantile=0.5, method="revised")
    assert lab.tolist() == [0, 0, 1, 1, 1]


def test_revised_non_target_cells_label_minus_one():
    scores = np.array([0.0, 1.0, 2.0, 3.0])
    mask = np.array([True, True, False, False])
    pct, label, meta = assign_exhaustion_labels(scores, mask, method="revised")
    assert label.tolist() == [0, 1, -1, -1]
    assert pct[2] == 0 and pct[3] == 0
    assert meta["n_target"] == 2


def test_missing_core_genes_raises_clear_error():
    X = np.ones((4, 5), dtype=np.float32)
    genes = ["G0", "G1"] + list(CORE_EXHAUSTION_GENES[:3])
    with pytest.raises(ValueError, match="Missing core exhaustion genes"):
        compute_core_score(X, genes)
    full_genes = list(CORE_EXHAUSTION_GENES) + ["EXTRA"]
    score = compute_core_score(np.zeros((4, len(full_genes))), full_genes)
    assert score.shape == (4,) and np.allclose(score, 0)


def test_no_target_cells_and_invalid_quantile_raise():
    with pytest.raises(ValueError, match="No target cells"):
        assign_exhaustion_labels(np.array([0.0, 1.0]), np.array([False, False]))
    with pytest.raises(ValueError, match="quantile"):
        assign_exhaustion_labels(np.array([0.0, 1.0, 2.0]), np.ones(3, bool), quantile=1.0)
    with pytest.raises(ValueError, match="Unknown label method"):
        assign_exhaustion_labels(np.array([0.0, 1.0]), np.ones(2, bool), method="bogus")
