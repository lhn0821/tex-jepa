"""Data format, loading, masking, TME and label-gene checks."""

from __future__ import annotations

import json
import warnings

import numpy as np
import pandas as pd
import pytest

from texjepa.data.constants import EXHAUSTION_MARKER_GENES
from texjepa.data.dataset import (
    TexJEPADataset,
    build_tme_profiles,
    exclude_label_genes,
    load_h5ad,
    patient_split,
)
from texjepa.data.masking import GeneModuleMasker
from texjepa.data.synthetic import generate_demo_data


def test_synthetic_data_format_and_labels():
    data = generate_demo_data(n_patients=6, n_cells_per_patient=30, n_genes=120, seed=3)
    X, obs, genes = data["X"], data["obs"], data["gene_names"]
    assert X.shape == (180, 120)
    assert X.dtype == np.float32
    assert np.isfinite(X).all()
    assert len(genes) == 120
    assert set(["patient_id", "sample_id", "cell_type", "exhaustion_score", "exhaustion_label"]) <= set(obs.dtype.names)
    is_cd8 = obs["cell_type"] == "CD8_T"
    assert (obs["exhaustion_label"][~is_cd8] == -1).all(), "non-CD8 labels must be -1"
    assert set(np.unique(obs["exhaustion_label"][is_cd8])) <= {0, 1}
    assert obs["exhaustion_score"].max() <= 1.0 + 1e-6
    assert obs["exhaustion_score"].min() >= 0.0


def test_exclude_label_genes_removes_16_and_keeps_activation_genes():
    data = generate_demo_data(n_patients=4, n_cells_per_patient=10, n_genes=120, seed=1)
    X, genes, dropped = exclude_label_genes(data["X"], data["gene_names"], EXHAUSTION_MARKER_GENES)
    assert len(dropped) == 16
    assert "PDCD1" not in genes
    assert set(dropped).isdisjoint(genes)
    assert X.shape[1] == len(genes) == 120 - 16
    # Activation marker genes are intentionally retained as a documented residual channel
    assert "GZMB" in genes or "GZMB" not in data["gene_names"]


def test_masking_disjoint_all_strategies(tmp_path):
    for strategy in ("random", "pathway"):
        masker = GeneModuleMasker(n_genes=200, strategy=strategy, mask_ratio=0.4, n_modules=12, seed=7)
        for _ in range(10):
            ctx, tgt = masker.sample()
            assert ctx.shape == (200,) and tgt.shape == (200,)
            assert not np.any(ctx & tgt)
            assert 0 < tgt.sum() < 200
    # functional_module with a temporary module JSON
    modules = [[0, 1, 2], [3, 4, 5], [6, 7, 8, 9], [10, 11]]
    mod_path = tmp_path / "modules.json"
    mod_path.write_text(json.dumps(modules), encoding="utf-8")
    masker = GeneModuleMasker(n_genes=15, strategy="functional_module", mask_ratio=0.5,
                              module_genes_path=str(mod_path), seed=2)
    ctx, tgt = masker.sample()
    assert ctx.shape == (15,) and tgt.shape == (15,)
    assert not np.any(ctx & tgt)
    assert tgt.any() and ctx.any()
    # remainder genes (12,13,14) form an extra module and are covered
    assert set(np.where(tgt)[0]).issubset(set(range(15)))
    with pytest.raises(ValueError):
        GeneModuleMasker(n_genes=10, strategy="functional_module", mask_ratio=0.5,
                         module_genes_path=None)


def test_masking_deterministic_seed_and_reproducible():
    m1 = GeneModuleMasker(100, strategy="pathway", mask_ratio=0.4, n_modules=10, seed=7)
    m2 = GeneModuleMasker(100, strategy="pathway", mask_ratio=0.4, n_modules=10, seed=7)
    c1, t1 = m1.sample(seed=123)
    c2, t2 = m2.sample(seed=123)
    assert np.array_equal(c1, c2) and np.array_equal(t1, t2)
    c3, t3 = m1.sample()
    c4, t4 = m2.sample()
    assert np.array_equal(c3, c4) and np.array_equal(t3, t4)


def test_patient_split_disjoint_and_validation():
    patients = [f"P{i:03d}" for i in range(30) for _ in range(5)]
    splits = patient_split(patients, 0.7, 0.15, 0.15, seed=42)
    sets = {k: set(map(str, v)) for k, v in splits.items()}
    assert sets["train"].isdisjoint(sets["val"])
    assert sets["train"].isdisjoint(sets["test"])
    assert sets["val"].isdisjoint(sets["test"])
    assert sets["train"] | sets["val"] | sets["test"] == {f"P{i:03d}" for i in range(30)}
    assert len(splits["train"]) == 21 and len(splits["val"]) == 4 and len(splits["test"]) == 5
    with pytest.raises(ValueError):
        patient_split(patients, 0.5, 0.2, 0.2)
    with pytest.raises(ValueError):
        patient_split(["P1", "P2"], 0.7, 0.15, 0.15)


def test_build_tme_profiles_sample_level():
    data = generate_demo_data(n_patients=5, n_cells_per_patient=40, n_genes=100, seed=4)
    X, obs = data["X"], data["obs"]
    tme = ["CD4_T", "Macrophage", "Tumor"]
    profiles, comp = build_tme_profiles(X, obs, tme)
    assert len(profiles) == 5
    first = next(iter(profiles.values()))
    assert first.shape == (100,)
    assert next(iter(comp.values())).shape == (3,)
    assert np.isfinite(first).all()
    with pytest.raises(ValueError):
        build_tme_profiles(X, obs, ["NotACellType"])


def test_texjepa_dataset_deterministic_masks():
    data = generate_demo_data(n_patients=4, n_cells_per_patient=20, n_genes=80, seed=5)
    obs = data["obs"]
    profiles, _ = build_tme_profiles(data["X"], obs, ["CD4_T", "Tumor"])
    m1 = GeneModuleMasker(80, strategy="pathway", mask_ratio=0.4, n_modules=8, seed=11)
    m2 = GeneModuleMasker(80, strategy="pathway", mask_ratio=0.4, n_modules=8, seed=11)
    ds1 = TexJEPADataset(data["X"], obs, profiles, m1, deterministic_masks=True)
    ds2 = TexJEPADataset(data["X"], obs, profiles, m2, deterministic_masks=True)
    for i in (0, 5, 17):
        a, b = ds1[i], ds2[i]
        assert np.allclose(a["context"].numpy(), b["context"].numpy())
        assert np.allclose(a["target"].numpy(), b["target"].numpy())
        assert np.allclose(a["tme"].numpy(), b["tme"].numpy())
        assert int(a["label"]) == int(obs["exhaustion_label"][i])


def test_load_h5ad_paths_and_warnings(tmp_path):
    import anndata as ad
    rng = np.random.default_rng(0)
    n, g = 24, 40
    X = rng.poisson(2.0, size=(n, g)).astype(np.float32)
    obs = pd.DataFrame({
        "patient_id": [f"P{i // 6}" for i in range(n)],
        "sample_id": [f"S{i // 6}" for i in range(n)],
        "cell_type": ["CD8_T" if i % 2 == 0 else "Tumor" for i in range(n)],
    })
    var = pd.DataFrame(index=[f"G{i}" for i in range(g)])
    a = ad.AnnData(X=X, obs=obs, var=var)
    raw_path = tmp_path / "raw.h5ad"
    a.write_h5ad(raw_path)

    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        d = load_h5ad(str(raw_path), target_cell_type="CD8_T", tme_cell_types=["Tumor"],
                      exclude_labels=False, min_genes=0, max_pct_mt=100, hvg_top=0)
        assert any("exhaustion_label" in str(x.message) for x in w)
    assert d["X"].shape == (n, g)
    assert np.isfinite(d["X"]).all()
    assert (d["obs"]["exhaustion_label"] == -1).all()

    # already-normalised path skips the second log1p(CP10K) transform
    a_norm = ad.AnnData(X=np.log1p(X), obs=obs, var=var)
    a_norm.uns["texjepa_prep"] = {"normalization": "log1p(CP10K)"}
    norm_path = tmp_path / "norm.h5ad"
    a_norm.write_h5ad(norm_path)
    d_norm = load_h5ad(str(norm_path), target_cell_type="CD8_T", tme_cell_types=["Tumor"],
                       exclude_labels=False, min_genes=0, max_pct_mt=100, hvg_top=0,
                       already_lognormalized=True)
    assert np.allclose(d_norm["X"], np.log1p(X), atol=1e-5)
    with warnings.catch_warnings(record=True) as w2:
        warnings.simplefilter("always")
        d_legacy = load_h5ad(str(norm_path), target_cell_type="CD8_T", tme_cell_types=["Tumor"],
                             exclude_labels=False, min_genes=0, max_pct_mt=100, hvg_top=0,
                             already_lognormalized=False)
        assert any("second log1p" in str(x.message) for x in w2)
    assert not np.allclose(d_legacy["X"], d_norm["X"])


def test_load_h5ad_label_exclusion_option(tmp_path):
    import anndata as ad
    n, g = 12, 30
    rng = np.random.default_rng(1)
    X = rng.poisson(1.0, size=(n, g)).astype(np.float32)
    names = list(EXHAUSTION_MARKER_GENES[:16]) + [f"G{i}" for i in range(g - 16)]
    obs = pd.DataFrame({
        "patient_id": ["P1"] * n, "sample_id": ["S1"] * n,
        "cell_type": ["CD8_T"] * n,
        "exhaustion_score": np.linspace(0, 1, n),
        "exhaustion_label": (np.arange(n) >= n // 2).astype(int),
    })
    a = ad.AnnData(X=X, obs=obs, var=pd.DataFrame(index=names))
    path = tmp_path / "with_markers.h5ad"
    a.write_h5ad(path)
    d = load_h5ad(str(path), target_cell_type="CD8_T", tme_cell_types=["Tumor"],
                  exclude_labels=True, min_genes=0, max_pct_mt=100, hvg_top=0)
    assert len(d["gene_names"]) == g - 16
    assert set(EXHAUSTION_MARKER_GENES).isdisjoint(d["gene_names"])
    assert (d["obs"]["exhaustion_label"] == obs["exhaustion_label"].to_numpy()).all()
