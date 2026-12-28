"""Data-isolation tests: train-only HVG, split-first preprocessing, protocol metadata."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import anndata as ad
import h5py
import numpy as np
import pandas as pd
from scipy import sparse

from texjepa.data.constants import EXHAUSTION_MARKER_GENES
from texjepa.data.dataset import load_h5ad, patient_split

ROOT = Path(__file__).resolve().parent.parent


def _make_hvg_h5ad(tmp_path: Path):
    n_pat, per = 10, 5
    n = n_pat * per
    patients = np.repeat([f"P{i}" for i in range(n_pat)], per)
    split = patient_split(patients, 0.7, 0.15, 0.15, seed=42)
    train_set = set(map(str, split["train"]))
    X = np.zeros((n, 10), dtype=np.float32)
    # G1: high variance in TRAIN patients only
    train_mask = np.isin(patients, list(train_set))
    X[train_mask, 1] = np.where(np.arange(train_mask.sum()) % 2 == 0, 8.0, 0.0)
    # G0: huge variance in TEST/val patients only (should NOT be selected when fit on train)
    test_mask = ~train_mask
    X[test_mask, 0] = np.where(np.arange(test_mask.sum()) % 2 == 0, 100.0, 0.0)
    obs = pd.DataFrame({
        "patient_id": patients,
        "sample_id": patients,
        "cell_type": ["CD8_T"] * n,
        "exhaustion_score": np.linspace(0, 1, n),
        "exhaustion_label": (np.arange(n) % 2).astype(int),
    })
    a = ad.AnnData(X=sparse.csr_matrix(X), obs=obs, var=pd.DataFrame(index=[f"G{i}" for i in range(10)]))
    p = tmp_path / "hvg.h5ad"
    a.write_h5ad(p)
    return p


def test_load_h5ad_hvg_fit_on_train_vs_all(tmp_path):
    p = _make_hvg_h5ad(tmp_path)
    d_train = load_h5ad(str(p), target_cell_type="CD8_T", tme_cell_types=None, exclude_labels=False,
                        min_genes=0, max_pct_mt=100, hvg_top=1, already_lognormalized=True,
                        hvg_fit_on_train=True, train_frac=0.7, val_frac=0.15, test_frac=0.15, seed=42)
    assert d_train["gene_names"] == ["G1"]
    assert d_train["preprocessing"]["hvg_fit"] == "train_split"
    d_all = load_h5ad(str(p), target_cell_type="CD8_T", tme_cell_types=None, exclude_labels=False,
                      min_genes=0, max_pct_mt=100, hvg_top=1, already_lognormalized=True,
                      hvg_fit_on_train=False)
    assert d_all["gene_names"] == ["G0"]
    assert d_all["preprocessing"]["hvg_fit"] == "all_loaded"


def _make_prep_fixtures(tmp_path: Path):
    rng = np.random.default_rng(1)
    n_pat, per = 12, 8
    n = n_pat * per
    genes = list(EXHAUSTION_MARKER_GENES) + [f"G{i}" for i in range(30)]
    g = len(genes)
    counts = rng.poisson(1.5, size=(n, g)).astype(np.float32)
    counts[np.arange(n) % 2 == 0, :16] = rng.poisson(2.0, size=(int((np.arange(n) % 2 == 0).sum()), 16))
    counts[: n // 2, :8] = 0  # induce ties
    barcodes = [f"BC{i:04d}" for i in range(n)]
    meta = pd.DataFrame({
        "barcode": barcodes,
        "sample": [f"S{i // per}" for i in range(n)],
        "study": ["ST1"] * n,
        "cancer": ["Breast"] * n,
        "site": ["tumor"] * n,
        "cellType_fine": ["Lym T CD8+/GZMK+" if i % 2 == 0 else "Myl Mac C1QC+" for i in range(n)],
    })
    meta_path = tmp_path / "meta.csv"
    meta.to_csv(meta_path, index=False)
    adata = ad.AnnData(X=sparse.csr_matrix(counts), obs=pd.DataFrame(index=barcodes),
                       var=pd.DataFrame(index=genes))
    h5ad_path = tmp_path / "counts.h5ad"
    adata.write_h5ad(h5ad_path)
    # 10x CSC HDF5 (genes x cells)
    h5_path = tmp_path / "counts.h5"
    with h5py.File(h5_path, "w") as fh:
        root = fh.create_group("matrix")
        csc = sparse.csc_matrix(counts.T)
        root.create_dataset("data", data=csc.data.astype(np.float32))
        root.create_dataset("indices", data=csc.indices.astype(np.int32))
        root.create_dataset("indptr", data=csc.indptr.astype(np.int64))
        root.create_dataset("shape", data=np.array(csc.shape, dtype=np.int64))
        feat = root.create_group("features")
        feat.create_dataset("name", data=np.array(genes, dtype="S"))
        root.create_dataset("barcodes", data=np.array(barcodes, dtype="S"))
    return h5ad_path, h5_path, meta_path


def _run_prep(tmp_path: Path, count_path: Path, meta_path: Path, out_name: str, extra: list[str]) -> subprocess.CompletedProcess:
    cmd = [
        sys.executable, "scripts/prep_tmeatlas.py", "--counts", str(count_path), "--meta", str(meta_path),
        "--out-dir", str(tmp_path / out_name), "--n-patients", "12", "--hvg-top", "8",
        "--cancers", "Breast", "--include-tissue", "tumor", "--min-genes", "0",
        "--max-pct-mt", "100", "--seed", "42", *extra,
    ]
    return subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, timeout=180)


def test_prep_tmeatlas_revised_split_first_and_provenance(tmp_path):
    h5ad_path, h5_path, meta_path = _make_prep_fixtures(tmp_path)
    r = _run_prep(tmp_path, h5ad_path, meta_path, "out_rev", [])
    assert r.returncode == 0, r.stderr[-2000:]
    s = json.loads((tmp_path / "out_rev" / "summary.json").read_text())
    assert s["preprocessing_protocol"] == "revised"
    assert s["split_fit_order"] == "split_first"
    assert s["hvg_fit_split"] == "train"
    assert s["label_method"] == "revised_train_calibrated_cdf"
    assert s["label_metadata"]["fit_split"] == "train"
    assert s["label_metadata"]["n_train_target"] >= 2
    assert len(s["excluded_label_genes"]) == 16
    assert s["group_unit"].startswith("study__sample")
    sets = {k: set(v["patients"]) for k, v in s["splits"].items()}
    assert sets["train"].isdisjoint(sets["val"]) and sets["train"].isdisjoint(sets["test"]) and sets["val"].isdisjoint(sets["test"])
    a = ad.read_h5ad(tmp_path / "out_rev" / "train.h5ad", backed="r")
    assert set(map(str, a.var_names)).isdisjoint(EXHAUSTION_MARKER_GENES)
    assert a.uns["texjepa_prep"]["preprocessing_protocol"] == "revised"
    # legacy flag preserves old ordering and marks metadata
    rleg = _run_prep(tmp_path, h5ad_path, meta_path, "out_leg", ["--legacy-preprocessing"])
    assert rleg.returncode == 0, rleg.stderr[-2000:]
    sl = json.loads((tmp_path / "out_leg" / "summary.json").read_text())
    assert sl["preprocessing_protocol"] == "legacy"
    assert sl["split_fit_order"] == "legacy_scores_hvg_before_split"
    assert sl["label_method"] == "legacy_double_argsort"


def test_prep_tmeatlas_stream_revised(tmp_path):
    h5ad_path, h5_path, meta_path = _make_prep_fixtures(tmp_path)
    r = _run_prep(tmp_path, h5_path, meta_path, "out_stream", ["--stream", "--chunk-size", "7"])
    assert r.returncode == 0, r.stderr[-2000:]
    s = json.loads((tmp_path / "out_stream" / "summary.json").read_text())
    assert s["preprocessing_protocol"] == "revised"
    assert s["hvg_fit_split"] == "train"
    assert s["label_metadata"]["fit_split"] == "train"
    assert len(s["excluded_label_genes"]) == 16


def test_public_benchmark_tables_document_group_disjointness_and_independence_limits():
    import pandas as pd

    ind = pd.read_csv(ROOT / "benchmarks" / "results" / "cohort_independence.csv")
    assert ind["exact_sample_or_study_overlap_with_tmeatlas"].astype(str).isin(["0", "0.0"]).all()
    assert ind["patient_identity_verifiable"].astype(str).str.lower().eq("false").all()
    assert ind["previously_inspected_in_rc3"].astype(str).str.lower().eq("true").all()
    comp = pd.read_csv(ROOT / "benchmarks" / "results" / "model_comparison.csv")
    assert comp["cohort_status"].astype(str).str.contains("previously inspected").all()
    ev = comp["evidence_level"].astype(str).str.upper()
    non_ref = comp.loc[ev != "REFERENCE", "evidence_level"].astype(str).str.upper()
    assert non_ref.str.startswith("L0").all()
