#!/usr/bin/env python3
"""Prepare TMEAtlas (or any 10x HDF5 / H5AD + cell metadata) for Tex-JEPA.

Pipeline
--------
1. ``--inspect``: report discovered files, HDF5 structure and metadata columns
   without loading the full expression matrix. Run this FIRST on new downloads.
2. Load raw counts (dense in-memory for small datasets, chunked streaming for
   the 12.86M-cell TMEAtlas HDF5) and align per-cell metadata.
3. Light QC (min genes, percent mitochondrial) and log1p CP10K normalization.
4. Compute a CD8+ exhaustion-associated transcriptional score and an activation
   score from marker genes, then **remove label-defining genes from X before
   HVG selection** to prevent label leakage.
5. Standardize cell-type names to Tex-JEPA's canonical vocabulary.
6. Sample <= N independent patients / <= M cells, split by ``patient_id`` (or
   ``study+sample`` for TMEAtlas, which has no explicit patient column), and
   export ``train.h5ad`` / ``val.h5ad`` / ``test.h5ad`` plus a ready-to-use
   training config and a summary JSON.

Requires ``pip install -e ".[data]"`` (anndata, h5py, scipy, pandas).
"""

from __future__ import annotations

import argparse
import gzip
import json
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

from texjepa.data.constants import ACTIVATION_MARKER_GENES, CORE_EXHAUSTION_GENES, EXHAUSTION_MARKER_GENES
from texjepa.data.dataset import patient_split
from texjepa.data.features import (
    build_feature_exclusion_provenance,
    build_feature_manifest,
)
from texjepa.data.labels import (
    assign_exhaustion_labels,
    assign_exhaustion_labels_train_calibrated,
    compute_core_score,
)

CANONICAL_CELL_TYPES = {
    "CD8_T": r"(^|[^a-z0-9])cd8([^a-z0-9]|$)|cd8[\s\+\-]*t\s*cell|cytotoxic\s*t\s*cell",
    "CD4_T": r"(^|[^a-z0-9])cd4([^a-z0-9]|$)|cd4[\s\+\-]*t\s*cell",
    "Treg": r"\btreg\b|regulatory\s*t\s*cell|t\s*reg",
    "NK": r"(^|[^a-z0-9])nk([^a-z0-9]|$)|natural\s*killer",
    "Macrophage": r"macrophage|\btam\b|monocyte[- ]derived\s*macro",
    "Monocyte": r"monocyte",
    "DC": r"\bdc\d?\b|dendritic\s*cell|\bpdc\b|\bmdc\b",
    "B": r"(^|[^a-z0-9])b([^a-z0-9]|$)|b[\s\+\-]*cell|plasma\s*cell",
    "CAF": r"\bcaf\b|cancer[- ]associated\s*fibroblast|fibroblast",
    "Endothelial": r"endothelial|\bec\b",
    "Tumor": r"tumor\s*cell|malignant|epithelial\s*cell|carcinoma\s*cell",
}

SUBTYPE_HINTS = ("cellType_fine", "cell_subtype", "subtype", "cellType_fine_abbr")

COLUMN_HINTS = {
    "patient": ("patient_id", "patient", "donor_id", "donor", "subject_id", "subject"),
    "sample": ("sample_id", "sample", "gsm", "sample_name", "orig.ident"),
    "study": ("study", "dataset", "project_id", "gse"),
    "celltype": ("cellType_fine", "cell_type", "celltype", "celltype_lv1", "lv1_annot", "consensus_cell_type", "celltype_annotation", "annotation", "cell_label"),
    "cancer": ("cancer", "cancer_type", "tumor_type", "disease", "organ"),
    "tissue": ("site", "tissue_type", "tissue", "tissue_general"),
    "barcode": ("barcode", "barcodes", "cell_barcode", "cell_id", "cell"),
}

SPLIT_PART_RE = re.compile(r"(\.part\d+\.\d+|\.part\d+|\.z\d{2}|\.0\d{2}|_part\d+)$", re.IGNORECASE)


# --------------------------------------------------------------------------- #
# Discovery & inspection
# --------------------------------------------------------------------------- #
def discover_files(input_dir: str) -> dict[str, list[Path]]:
    root = Path(input_dir)
    files = sorted(p for p in root.rglob("*") if p.is_file())
    groups: dict[str, list[Path]] = {"counts": [], "meta": [], "parts": [], "other": []}
    for p in files:
        low = p.name.lower()
        if SPLIT_PART_RE.search(low):
            groups["parts"].append(p)
        elif low.endswith((".h5ad", ".h5", ".hdf5")):
            groups["counts"].append(p)
        elif low.endswith((".csv", ".csv.gz", ".tsv", ".tsv.gz", ".parquet", ".txt", ".txt.gz")):
            if any(k in low for k in ("barcode", "feature", "gene_list", "embedding", "umap", "harmony", "manifest")):
                groups["other"].append(p)
            else:
                groups["meta"].append(p)
        else:
            groups["other"].append(p)
    return groups


def inspect_input(input_dir: str, counts: str | None, meta: str | None) -> None:
    import h5py

    found = discover_files(input_dir) if input_dir else {"counts": [], "meta": [], "parts": [], "other": []}
    print("=== Discovered files ===")
    for group, paths in found.items():
        print(f"[{group}] ({len(paths)})")
        for p in paths[:25]:
            print(f"  {p}  ({p.stat().st_size / 1e6:.1f} MB)")
    if found["parts"]:
        print("\n[!] Split archive parts detected. Reassemble before parsing, e.g.:")
        print(f"    cat {found['parts'][0].parent}/tme_atlas_human_counts.h5.xz.part* > tme_atlas_human_counts.h5.xz")
        print("    xz -d tme_atlas_human_counts.h5.xz")

    count_path = Path(counts) if counts else (found["counts"][0] if found["counts"] else None)
    meta_path = Path(meta) if meta else (found["meta"][0] if found["meta"] else None)

    if count_path and count_path.exists():
        print(f"\n=== Counts: {count_path} ===")
        if count_path.suffix == ".h5ad":
            import anndata as ad
            with ad.read_h5ad(count_path, backed="r") as a:
                print(f"  shape={a.shape}, obs={list(a.obs.columns)}, var={list(a.var.columns)[:10]}")
        elif count_path.suffix in (".h5", ".hdf5") and not count_path.name.endswith(".xz"):
            with h5py.File(count_path, "r") as fh:
                def walk(name, obj):
                    if isinstance(obj, h5py.Dataset):
                        print(f"  {name}: shape={obj.shape}, dtype={obj.dtype}")
                    else:
                        print(f"  {name}/ (group)")
                fh.visititems(walk)
    if meta_path and meta_path.exists():
        print(f"\n=== Metadata: {meta_path} ===")
        df = read_meta(meta_path)
        print(f"  shape={df.shape}, columns={list(df.columns)}")
        print(df.head(3).to_string())
        for key, hints in COLUMN_HINTS.items():
            col = guess_column(df, hints)
            if col:
                print(f"  guessed {key}: {col} (n_unique={df[col].nunique()})")


def read_meta(path: Path) -> pd.DataFrame:
    low = str(path).lower()
    if low.endswith(".parquet"):
        return pd.read_parquet(path)
    sep = "\t" if (".tsv" in low or ".txt" in low) else ","
    opener = gzip.open if low.endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8", errors="replace") as fh:
        return pd.read_csv(fh, sep=sep, low_memory=False)


def guess_column(df: pd.DataFrame, hints: tuple[str, ...]) -> str | None:
    lower = {c.lower(): c for c in df.columns}
    for hint in hints:
        if hint in lower:
            return lower[hint]
    for hint in hints:
        for c in df.columns:
            if hint in c.lower():
                return c
    return None


def read_text_list(path: str) -> np.ndarray:
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as fh:
        return np.asarray([line.strip() for line in fh if line.strip()], dtype=str)


# --------------------------------------------------------------------------- #
# Count matrix readers
# --------------------------------------------------------------------------- #
def read_counts(path: Path, features_path: str | None = None, barcodes_path: str | None = None):
    """Return ``(csr_matrix, gene_names, barcodes)`` from 10x HDF5, H5AD or NPZ."""
    low = str(path).lower()
    if low.endswith(".h5ad"):
        import anndata as ad
        a = ad.read_h5ad(path)
        return sparse.csr_matrix(a.X, dtype=np.float32), np.asarray(a.var_names, dtype=str), np.asarray(a.obs_names, dtype=str)

    if low.endswith((".h5", ".hdf5")):
        import h5py
        with h5py.File(path, "r") as fh:
            root = fh["matrix"] if "matrix" in fh else fh
            if "features" in root:
                genes = np.asarray([x.decode() if isinstance(x, bytes) else str(x) for x in root["features"]["name"][:]])
            elif "gene_names" in root:
                genes = np.asarray([x.decode() if isinstance(x, bytes) else str(x) for x in root["gene_names"][:]])
            elif features_path:
                genes = read_text_list(features_path)
            else:
                raise ValueError("HDF5 has no features/name; pass --features")

            if "barcodes" in root:
                barcodes = np.asarray([x.decode() if isinstance(x, bytes) else str(x) for x in root["barcodes"][:]])
            elif "cell_names" in root:
                barcodes = np.asarray([x.decode() if isinstance(x, bytes) else str(x) for x in root["cell_names"][:]])
            elif barcodes_path:
                barcodes = read_text_list(barcodes_path)
            else:
                barcodes = np.asarray([])

            data, indices, indptr = root["data"][:], root["indices"][:], root["indptr"][:]
            if "shape" in root:
                s = tuple(int(v) for v in root["shape"][:])
                if s == (len(genes), len(barcodes)) and len(indptr) == len(barcodes) + 1:
                    mat = sparse.csc_matrix((data, indices, indptr), shape=s).T.tocsr()
                elif s == (len(barcodes), len(genes)) and len(indptr) == len(barcodes) + 1:
                    mat = sparse.csr_matrix((data, indices, indptr), shape=s)
                else:
                    raise ValueError(f"Unexpected HDF5 shape {s} vs genes={len(genes)}, barcodes={len(barcodes)}")
            else:
                n_rows = len(indptr) - 1
                if n_rows == len(barcodes):
                    mat = sparse.csr_matrix((data, indices, indptr), shape=(n_rows, len(genes)))
                else:
                    mat = sparse.csc_matrix((data, indices, indptr), shape=(len(genes), n_rows)).T.tocsr()
            if len(barcodes) == 0:
                barcodes = np.asarray([f"CELL{i:08d}" for i in range(mat.shape[0])])
            return mat.astype(np.float32), genes, barcodes

    if low.endswith(".npz"):
        with np.load(path, allow_pickle=True) as npz:
            X = sparse.csr_matrix((npz["data"], npz["indices"], npz["indptr"]), shape=tuple(npz["shape"]))
            return X.astype(np.float32), np.asarray(npz["gene_names"], dtype=str), np.asarray(npz["barcodes"], dtype=str)

    raise ValueError(f"Unsupported counts format: {path}")


def read_h5_csc_columns(fh, start: int, end: int, gene_idx: np.ndarray | None = None):
    """Read contiguous CSC columns [start, end) of a (genes x cells) 10x HDF5.

    Returns CSR of shape (end - start, n_selected_genes).
    """
    root = fh["matrix"] if "matrix" in fh else fh
    indptr = root["indptr"]
    lo, hi = int(indptr[start]), int(indptr[end])
    idx = np.asarray(root["indices"][lo:hi], dtype=np.int32)
    dat = np.asarray(root["data"][lo:hi], dtype=np.float32)
    col_ptr = np.asarray(indptr[start : end + 1], dtype=np.int64) - lo
    n_genes = int(root["shape"][0])
    if gene_idx is not None:
        remap = np.full(n_genes, -1, dtype=np.int32)
        remap[gene_idx] = np.arange(len(gene_idx), dtype=np.int32)
        ok = remap[idx] >= 0
        col_of_nnz = np.repeat(np.arange(end - start, dtype=np.int32), np.diff(col_ptr))
        new_counts = np.bincount(col_of_nnz[ok], minlength=end - start)
        col_ptr = np.zeros(end - start + 1, dtype=np.int64)
        np.cumsum(new_counts, out=col_ptr[1:])
        idx, dat = remap[idx[ok]], dat[ok]
        n_rows = len(gene_idx)
    else:
        n_rows = n_genes
    return sparse.csc_matrix((dat, idx, col_ptr), shape=(n_rows, end - start)).T.tocsr()


def contiguous_runs(indices: np.ndarray, max_len: int) -> list[tuple[int, int]]:
    """Split sorted cell indices into contiguous runs of at most max_len columns."""
    if len(indices) == 0:
        return []
    runs: list[tuple[int, int]] = []
    start = prev = int(indices[0])
    for v in indices[1:]:
        v = int(v)
        if v != prev + 1 or v - start + 1 > max_len:
            runs.append((start, prev + 1))
            start = v
        prev = v
    runs.append((start, prev + 1))
    return runs


def normalize_cell_type(label: str) -> str:
    if pd.isna(label):
        return "Other"
    low = str(label).strip().lower()
    # TMEAtlas consensus nomenclature: "Lym T CD8+/GZMB+", "Myl Mac C1QC+", "Fib mCAF LRRC15+", ...
    if low.startswith("lym t cd8") or "t cd8" in low:
        return "CD8_T"
    if low.startswith("lym t cd4") or "t cd4" in low:
        return "CD4_T"
    if low.startswith("lym treg") or "treg" in low:
        return "Treg"
    if low.startswith("lym nk"):
        return "NK"
    if low.startswith("lym b ") or low.startswith("lym plasma") or "plasma" in low:
        return "B"
    if low.startswith("myl mac"):
        return "Macrophage"
    if low.startswith("myl mono"):
        return "Monocyte"
    if low.startswith("myl dc"):
        return "DC"
    if low.startswith("fib"):
        return "CAF"
    if low.startswith("end"):
        return "Endothelial"
    if low.startswith("epi"):
        return "Tumor"
    for canonical, pattern in CANONICAL_CELL_TYPES.items():
        if re.search(pattern, low, flags=re.IGNORECASE):
            return canonical
    return "Other"


def log_normalize(mat, n_umi: np.ndarray):
    mat = mat.multiply(1e4 / np.maximum(n_umi, 1.0)[:, None]).tocsr()
    mat.data = np.log1p(mat.data)
    mat.eliminate_zeros()
    return mat


def compute_scores(
    X,
    genes: np.ndarray,
    obs: pd.DataFrame,
    quantile: float,
    label_method: str = "revised",
    train_mask: np.ndarray | None = None,
):
    """Compute activation score and CD8+ exhaustion proxy labels.

    Revised protocol (default): if ``train_mask`` is provided, the percentile
    scale and threshold are calibrated on training-split CD8+ T cells only and
    applied to validation/test cells (no test-label information in threshold
    fitting). Legacy protocol reproduces the historical all-cell double-argsort
    ranking for reproducibility only.
    """
    gene_to_idx = {str(g): i for i, g in enumerate(genes)}
    act_idx = [gene_to_idx[g] for g in ACTIVATION_MARKER_GENES if g in gene_to_idx]
    print(f"[prep] Activation genes found: {len(act_idx)}/{len(ACTIVATION_MARKER_GENES)}")
    core_score = compute_core_score(X, genes, context="TMEAtlas")
    act_score = (
        np.asarray(X[:, act_idx].mean(axis=1)).ravel().astype(np.float32)
        if act_idx else np.zeros(X.shape[0], dtype=np.float32)
    )
    is_cd8 = (obs["cell_type"] == "CD8_T").to_numpy()
    if label_method == "revised" and train_mask is not None:
        ranked, labels, meta = assign_exhaustion_labels_train_calibrated(
            core_score, is_cd8, np.asarray(train_mask, dtype=bool), quantile=quantile
        )
    else:
        ranked, labels, meta = assign_exhaustion_labels(
            core_score, is_cd8, quantile=quantile, method=label_method
        )
    obs["exhaustion_score"] = ranked.astype(np.float32)
    obs["exhaustion_label"] = labels.astype(np.int64)
    obs["activation_score"] = act_score.astype(np.float32)
    obs["raw_core_score"] = np.asarray(core_score, dtype=np.float32)
    print(f"[prep] CD8_T cells: {int(is_cd8.sum())}; exhaustion-high: {(labels == 1).sum()}, low: {(labels == 0).sum()}")
    print(f"[prep] Label method: {meta['label_method']} | unique scores={meta.get('n_unique_scores', meta.get('n_unique_train_scores'))} | max tie size={meta.get('max_tie_size')}")
    return meta


def export_split_h5ads(X, genes, obs, splits, out_dir: Path, meta: dict) -> None:
    import anndata as ad
    out_dir.mkdir(parents=True, exist_ok=True)
    str_cols = ["patient_id", "sample_id", "cell_type", "cell_subtype", "cancer", "tissue"]
    num_cols = ["exhaustion_score", "activation_score", "nUMI", "nGene", "percent_mt", "exhaustion_label"]
    for split_name, pats in splits.items():
        idx = np.where(obs["patient_id"].isin(pats))[0]
        obs_part = obs.iloc[idx].copy().reset_index(drop=True)
        obs_part.index = [f"CELL{i:08d}" for i in range(len(obs_part))]
        adata = ad.AnnData(
            X=sparse.csr_matrix(X[idx], dtype=np.float32),
            obs=obs_part.astype({c: str for c in str_cols if c in obs_part.columns}),
        )
        for col in num_cols:
            if col in obs_part.columns:
                adata.obs[col] = obs_part[col].to_numpy()
        adata.var_names = genes.astype(str)
        adata.uns["texjepa_prep"] = meta
        target = out_dir / f"{split_name}.h5ad"
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            adata.write_h5ad(target, compression="gzip")
        print(f"[prep] Wrote {target} ({adata.n_obs} cells, {adata.n_vars} genes, {len(pats)} patients)")


def write_summary_and_config(
    out_dir: Path, X, obs, splits, dropped, args, count_path, meta_path,
    label_meta=None, protocol="revised", hvg_fit_split="train",
    exclusion_prov=None, feature_manifest=None,
) -> None:
    if feature_manifest is not None:
        (out_dir / "feature_manifest.json").write_text(
            json.dumps(feature_manifest, indent=2, ensure_ascii=False), encoding="utf-8"
        )
    summary = {
        "source_counts": str(count_path),
        "source_meta": str(meta_path),
        "n_genes": int(X.shape[1]),
        "n_cells": int(X.shape[0]),
        "n_patients": int(obs["patient_id"].nunique()),
        "n_cd8_cells": int((obs["cell_type"] == "CD8_T").sum()),
        "excluded_label_genes": list(dropped),
        "feature_exclusion_provenance": exclusion_prov or {},
        "feature_manifest": {
            "manifest_version": (feature_manifest or {}).get("manifest_version"),
            "file": "feature_manifest.json" if feature_manifest is not None else None,
            "n_features": (feature_manifest or {}).get("n_features"),
            "sha256": (feature_manifest or {}).get("sha256"),
        },
        "splits": {k: {"n_patients": int(len(v)), "patients": sorted(map(str, v))} for k, v in splits.items()},
        "cell_type_counts": obs["cell_type"].value_counts().to_dict(),
        "cell_subtype_counts": (obs["cell_subtype"].value_counts().to_dict() if "cell_subtype" in obs.columns else {}),
        "seed": args.seed,
        "label_method": (label_meta or {}).get("label_method", "unknown"),
        "label_metadata": label_meta or {},
        "preprocessing_protocol": protocol,
        "hvg_fit_split": hvg_fit_split,
        "split_fit_order": "split_first" if protocol == "revised" else "legacy_scores_hvg_before_split",
        "group_unit": "study__sample (group-level proxy; not proven independent patients)",
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    cfg = {
        "data": {
            "demo": False,
            "h5ad_path": str((out_dir / "train.h5ad").resolve()),
            "target_cell_type": "CD8_T",
            "tme_cell_types": ["CD4_T", "Treg", "NK", "Macrophage", "Monocyte", "DC", "B", "CAF", "Endothelial", "Tumor"],
            "split_mode": "none",
            "exclude_label_genes": False,
            "hvg_top": 0,
            "min_genes": 0,
            "max_pct_mt": 100.0,
            "preprocessing_protocol": protocol,
        }
    }
    (out_dir / "train_config_override.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    print(f"[prep] Done. Merge {out_dir / 'train_config_override.json'} into configs/default.json")


# --------------------------------------------------------------------------- #
# Main preparation
# --------------------------------------------------------------------------- #
def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare TMEAtlas / 10x HDF5 data for Tex-JEPA")
    parser.add_argument("--input-dir", default="", help="Directory with downloaded TMEAtlas files")
    parser.add_argument("--counts", default=None, help="Explicit counts .h5/.h5ad/.npz path")
    parser.add_argument("--meta", default=None, help="Explicit cell metadata .csv/.tsv/.parquet path")
    parser.add_argument("--features", default=None, help="Gene list (if not inside HDF5)")
    parser.add_argument("--barcodes", default=None, help="Barcode list (if not inside HDF5)")
    parser.add_argument("--inspect", action="store_true", help="Inspect structure only, do not load full matrix")
    parser.add_argument("--out-dir", default="data/tmeatlas")
    parser.add_argument("--patient-col", default=None)
    parser.add_argument("--patient-key", default="auto", choices=["auto", "patient_id", "sample", "study+sample"],
                        help="Grouping key for patient-level split; auto uses patient_id if present, else study+sample")
    parser.add_argument("--sample-col", default=None)
    parser.add_argument("--study-col", default=None)
    parser.add_argument("--celltype-col", default=None)
    parser.add_argument("--subtype-col", default=None, help="Optional fine cell-state annotation (e.g. cellType_fine)")
    parser.add_argument("--cancer-col", default=None)
    parser.add_argument("--tissue-col", default=None)
    parser.add_argument("--barcode-col", default=None)
    parser.add_argument("--cancers", default="", help="Comma-separated cancer whitelist, empty = all")
    parser.add_argument("--include-tissue", default="", help="Comma-separated tissue/site whitelist, e.g. tumor")
    parser.add_argument("--n-patients", type=int, default=250)
    parser.add_argument("--max-cells", type=int, default=500_000)
    parser.add_argument("--hvg-top", type=int, default=3000, help="0 = keep all genes")
    parser.add_argument("--min-genes", type=int, default=200)
    parser.add_argument("--max-pct-mt", type=float, default=20.0)
    parser.add_argument("--exhaustion-quantile", type=float, default=0.5)
    parser.add_argument("--no-exclude-label-genes", action="store_true")
    parser.add_argument("--legacy-label-ranking", action="store_true",
                        help="Use historical v0.3 double-argsort ranking (tie-unstable; reproduction only)")
    parser.add_argument("--legacy-preprocessing", action="store_true",
                        help="Reproduce historical v0.3 transductive order (HVG and label ranking before group split). "
                             "Default: revised split-first protocol with train-only HVG and train-calibrated labels.")
    parser.add_argument("--stream", action="store_true", help="Force chunked CSC HDF5 reading (auto for >2M cells)")
    parser.add_argument("--no-stream", action="store_true", help="Force in-memory reading")
    parser.add_argument("--chunk-size", type=int, default=20_000, help="Columns per streaming chunk")
    parser.add_argument("--train-frac", type=float, default=0.7)
    parser.add_argument("--val-frac", type=float, default=0.15)
    parser.add_argument("--test-frac", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    protocol = "legacy" if args.legacy_preprocessing else "revised"
    label_method = "legacy" if (args.legacy_preprocessing or args.legacy_label_ranking) else "revised"
    hvg_fit_split = "all_candidates" if protocol == "legacy" else "train"

    found = discover_files(args.input_dir) if args.input_dir else {"counts": [], "meta": [], "parts": [], "other": []}
    count_path = Path(args.counts) if args.counts else (found["counts"][0] if found["counts"] else None)
    meta_path = Path(args.meta) if args.meta else (found["meta"][0] if found["meta"] else None)
    features_path = args.features or next((str(p) for p in found["other"] if "features" in p.name.lower()), None)
    barcodes_path = args.barcodes or next((str(p) for p in found["other"] if "barcode" in p.name.lower()), None)
    if args.inspect:
        inspect_input(args.input_dir, args.counts, args.meta)
        return
    if count_path is None or meta_path is None:
        raise SystemExit("Could not auto-discover counts and metadata; pass --counts and --meta (use --inspect first).")

    rng = np.random.default_rng(args.seed)
    print(f"[prep] Reading metadata: {meta_path}")
    meta = read_meta(meta_path)
    print(f"[prep] Metadata shape: {meta.shape}")

    # Read HDF5 shape/barcodes cheaply to decide streaming and align metadata.
    import h5py
    is_h5_csc = False
    n_cells_total = len(meta)
    if count_path.suffix in (".h5", ".hdf5"):
        with h5py.File(count_path, "r") as fh:
            root = fh["matrix"] if "matrix" in fh else fh
            s = tuple(int(v) for v in root["shape"][:]) if "shape" in root else None
            if s and "indptr" in root and len(root["indptr"]) == s[1] + 1:
                is_h5_csc = True
                n_cells_total = s[1]
    stream = is_h5_csc and (args.stream or (not args.no_stream and n_cells_total > 2_000_000))
    print(f"[prep] HDF5 CSC={is_h5_csc}, n_cells={n_cells_total}, streaming={stream}")

    if stream:
        X, genes, obs, dropped, label_meta, splits, exclusion_prov = _stream_pipeline(
            args, count_path, meta, rng, features_path, barcodes_path, n_cells_total,
            protocol=protocol, label_method=label_method,
        )
        # _stream_pipeline already applied tissue/cancer/patient/cap filters.
    else:
        print(f"[prep] Reading counts: {count_path}")
        X, genes, barcodes = read_counts(count_path, features_path, barcodes_path)
        print(f"[prep] Counts shape: {X.shape}, genes: {len(genes)}")
        meta, _ = _align_meta(meta, barcodes, args, X.shape[0])
        obs = _build_obs(meta, args)
        X, obs, n_umi, pct_mt = _qc_and_normalize(X, obs, genes, args)
        obs["nUMI"] = n_umi.astype(np.float32)
        obs["nGene"] = np.diff(X.indptr).astype(np.int32)
        obs["percent_mt"] = pct_mt.astype(np.float32)

        if protocol == "legacy":
            # Historical order: label ranking, label-gene exclusion and HVG on all
            # loaded cells before cancer/tissue/patient filtering and group split.
            label_meta = compute_scores(X, genes, obs, args.exhaustion_quantile, label_method, train_mask=None)
            genes_before_exclusion = [str(g) for g in genes]
            present_markers = sorted(set(EXHAUSTION_MARKER_GENES) & set(genes_before_exclusion))
            if not args.no_exclude_label_genes and present_markers:
                keep_genes = np.array([i for i, g in enumerate(genes) if g not in set(present_markers)], dtype=int)
                X = X[:, keep_genes].tocsr()
                genes = genes[keep_genes]
                print(f"[prep] Excluded {len(present_markers)} label genes from X: {present_markers}")
            exclusion_prov = build_feature_exclusion_provenance(
                genes_before_exclusion, [str(g) for g in genes],
                exclusion_enabled=not args.no_exclude_label_genes,
            )
            dropped = exclusion_prov["removed_genes"]
            if args.hvg_top and X.shape[1] > args.hvg_top:
                mean = np.asarray(X.mean(axis=0)).ravel()
                mean_sq = np.asarray(X.multiply(X).mean(axis=0)).ravel()
                top = np.argsort(np.maximum(mean_sq - mean**2, 0.0))[-args.hvg_top :]
                X = X[:, top].tocsr()
                genes = genes[top]
                print(f"[prep] Selected {len(top)} HVGs (legacy: all loaded cells)")
        else:
            label_meta = None
            dropped = []
            splits = None
            exclusion_prov = {}

        # Cancer/tissue whitelist, patient sampling, cell-level cap.
        if args.include_tissue:
            wanted_t = {t.strip() for t in args.include_tissue.split(",") if t.strip()}
            keep = obs["tissue"].isin(wanted_t).to_numpy()
            X, obs = X[keep], obs.iloc[keep].reset_index(drop=True)
            print(f"[prep] Tissue filter {sorted(wanted_t)} -> {X.shape[0]} cells")
        if args.cancers:
            wanted = {c.strip() for c in args.cancers.split(",") if c.strip()}
            keep = obs["cancer"].isin(wanted).to_numpy()
            X, obs = X[keep], obs.iloc[keep].reset_index(drop=True)
            print(f"[prep] Cancer filter {sorted(wanted)} -> {X.shape[0]} cells")
        patients = np.array(sorted(obs["patient_id"].unique()))
        if len(patients) > args.n_patients:
            patients = np.sort(rng.choice(patients, size=args.n_patients, replace=False))
        keep = obs["patient_id"].isin(patients).to_numpy()
        X, obs = X[keep], obs.iloc[keep].reset_index(drop=True)
        print(f"[prep] Selected {len(patients)} patients, {X.shape[0]} cells")
        if X.shape[0] > args.max_cells:
            cap = args.max_cells / X.shape[0]
            picked = [rng.choice(idx, size=max(1, int(round(len(idx) * cap))), replace=False)
                      for _, idx in obs.groupby("patient_id", sort=False).indices.items()]
            sel = np.sort(np.concatenate(picked))
            X, obs = X[sel], obs.iloc[sel].reset_index(drop=True)
            print(f"[prep] Subsampled to {X.shape[0]} cells (~{cap:.1%})")

        if protocol == "revised":
            # Split groups FIRST, then fit label threshold and HVG statistics on
            # training groups only.
            splits = patient_split(obs["patient_id"], args.train_frac, args.val_frac, args.test_frac, seed=args.seed)
            train_mask = obs["patient_id"].isin(splits["train"]).to_numpy()
            label_meta = compute_scores(X, genes, obs, args.exhaustion_quantile, label_method, train_mask=train_mask)
            genes_before_exclusion = [str(g) for g in genes]
            present_markers = sorted(set(EXHAUSTION_MARKER_GENES) & set(genes_before_exclusion))
            if not args.no_exclude_label_genes and present_markers:
                keep_genes = np.array([i for i, g in enumerate(genes) if g not in set(present_markers)], dtype=int)
                X = X[:, keep_genes].tocsr()
                genes = genes[keep_genes]
                print(f"[prep] Excluded {len(present_markers)} label genes from X: {present_markers}")
            exclusion_prov = build_feature_exclusion_provenance(
                genes_before_exclusion, [str(g) for g in genes],
                exclusion_enabled=not args.no_exclude_label_genes,
            )
            dropped = exclusion_prov["removed_genes"]
            if args.hvg_top and X.shape[1] > args.hvg_top:
                train_idx = np.where(train_mask)[0]
                if train_idx.size == 0:
                    raise ValueError("No training cells available for training-only HVG selection")
                Xtr = X[train_idx]
                mean = np.asarray(Xtr.mean(axis=0)).ravel()
                mean_sq = np.asarray(Xtr.multiply(Xtr).mean(axis=0)).ravel()
                top = np.argsort(np.maximum(mean_sq - mean**2, 0.0))[-args.hvg_top :]
                X = X[:, top].tocsr()
                genes = genes[top]
                print(f"[prep] Selected {len(top)} HVGs (revised: training split only, n={train_idx.size} cells)")
        else:
            splits = patient_split(obs["patient_id"], args.train_frac, args.val_frac, args.test_frac, seed=args.seed)

    feature_manifest = build_feature_manifest(
        [str(g) for g in genes],
        extra={
            "preprocessing_protocol": protocol,
            "hvg_fit_split": hvg_fit_split,
            "label_method": (label_meta or {}).get("label_method", "unknown"),
            "feature_exclusion_provenance": exclusion_prov,
        },
    )
    out_dir = Path(args.out_dir)
    export_split_h5ads(X, genes, obs, splits, out_dir, {
        "source": str(count_path),
        "excluded_label_genes": dropped,
        "exhaustion_quantile": args.exhaustion_quantile,
        "normalization": "log1p(CP10K)",
        "seed": args.seed,
        "label_method": (label_meta or {}).get("label_method", "unknown"),
        "label_metadata": label_meta or {},
        "preprocessing_protocol": protocol,
        "hvg_fit_split": hvg_fit_split,
        "feature_manifest_version": feature_manifest["manifest_version"],
        "feature_sha256": feature_manifest["sha256"],
        "feature_exclusion_provenance": exclusion_prov,
    })
    write_summary_and_config(
        out_dir, X, obs, splits, dropped, args, count_path, meta_path,
        label_meta=label_meta, protocol=protocol, hvg_fit_split=hvg_fit_split,
        exclusion_prov=exclusion_prov, feature_manifest=feature_manifest,
    )


def _align_meta(meta: pd.DataFrame, barcodes: np.ndarray, args, n_cells: int):
    bc_col = args.barcode_col or guess_column(meta, COLUMN_HINTS["barcode"])
    if bc_col and len(meta) >= n_cells and bc_col in meta.columns:
        meta = meta.set_index(bc_col)
        pos = pd.Series(np.arange(len(meta)), index=meta.index.astype(str))
        order = pos.reindex(barcodes.astype(str)).to_numpy()
        if np.isfinite(order).all():
            return meta.iloc[order.astype(int)].reset_index(drop=True), args
        print(f"[prep] Warning: barcode alignment incomplete ({np.isfinite(order).mean():.1%}); using first {n_cells} rows")
    if len(meta) >= n_cells:
        return meta.iloc[:n_cells].reset_index(drop=True), args
    raise ValueError(f"Metadata has {len(meta)} rows but matrix has {n_cells} cells")


def _build_obs(meta: pd.DataFrame, args) -> pd.DataFrame:
    pc = args.patient_col or guess_column(meta, COLUMN_HINTS["patient"])
    sc = args.sample_col or guess_column(meta, COLUMN_HINTS["sample"])
    stc = args.study_col or guess_column(meta, COLUMN_HINTS["study"])
    ctc = args.celltype_col or guess_column(meta, COLUMN_HINTS["celltype"])
    cc = args.cancer_col or guess_column(meta, COLUMN_HINTS["cancer"])
    tc = args.tissue_col or guess_column(meta, COLUMN_HINTS["tissue"])
    print(f"[prep] Columns -> patient={pc}, study={stc}, sample={sc}, celltype={ctc}, cancer={cc}, tissue={tc}")
    if ctc is None:
        raise SystemExit("Missing cell_type column; identify it with --inspect and pass --celltype-col")

    key = args.patient_key
    if key == "auto":
        key = "patient_id" if pc else ("study+sample" if (stc and sc) else ("sample" if sc else "none"))
    obs = pd.DataFrame(index=[f"CELL{i:08d}" for i in range(len(meta))])
    if key == "patient_id" and pc:
        obs["patient_id"] = meta[pc].astype(str).to_numpy()
    elif key == "study+sample" and stc and sc:
        obs["patient_id"] = (meta[stc].astype(str) + "__" + meta[sc].astype(str)).to_numpy()
    elif key == "sample" and sc:
        obs["patient_id"] = meta[sc].astype(str).to_numpy()
    else:
        obs["patient_id"] = "UNKNOWN"
    print(f"[prep] Patient grouping key: {key}")
    obs["sample_id"] = meta[sc].astype(str).to_numpy() if sc else obs["patient_id"]
    obs["cell_type"] = meta[ctc].map(normalize_cell_type).to_numpy()
    subc = args.subtype_col or next((c for c in SUBTYPE_HINTS if c in meta.columns), None)
    if subc is not None:
        obs["cell_subtype"] = meta[subc].astype(str).to_numpy()
        print(f"[prep] Fine subtype column: {subc}")
    obs["cancer"] = meta[cc].astype(str).to_numpy() if cc else "UNKNOWN"
    obs["tissue"] = meta[tc].astype(str).to_numpy() if tc else "UNKNOWN"
    return obs


def _qc_and_normalize(X, obs, genes, args):
    n_gene = np.diff(X.indptr)
    n_umi = np.asarray(X.sum(axis=1)).ravel()
    mt_idx = np.array([i for i, g in enumerate(genes) if str(g).upper().startswith("MT-")], dtype=int)
    pct_mt = np.asarray(X[:, mt_idx].sum(axis=1)).ravel() / np.maximum(n_umi, 1.0) * 100.0 if mt_idx.size else np.zeros(X.shape[0])
    keep = (n_gene >= args.min_genes) & (pct_mt < args.max_pct_mt) & (n_umi > 0)
    print(f"[prep] QC keeps {keep.sum()}/{keep.size} cells ({keep.mean():.1%})")
    return log_normalize(X[keep], n_umi[keep]), obs.iloc[keep].reset_index(drop=True), n_umi[keep], pct_mt[keep]


def _stream_pipeline(args, count_path: Path, meta: pd.DataFrame, rng, features_path, barcodes_path, n_cells: int,
                     protocol: str = "revised", label_method: str = "revised"):
    """Two-pass chunked reader for very large 10x CSC HDF5 (TMEAtlas)."""
    import h5py

    with h5py.File(count_path, "r") as fh:
        root = fh["matrix"] if "matrix" in fh else fh
        if "features" in root:
            genes = np.asarray([x.decode() if isinstance(x, bytes) else str(x) for x in root["features"]["name"][:]], dtype=str)
        elif features_path:
            genes = read_text_list(features_path)
        else:
            raise ValueError("HDF5 has no features/name; pass --features")
        barcodes = read_text_list(barcodes_path) if barcodes_path else np.asarray([])
        if len(barcodes) == n_cells:
            meta, _ = _align_meta(meta, barcodes, args, n_cells)
        elif len(meta) >= n_cells:
            meta = meta.iloc[:n_cells].reset_index(drop=True)
        else:
            raise ValueError(f"Metadata has {len(meta)} rows but HDF5 has {n_cells} cells")
        obs = _build_obs(meta, args)

        # Metadata-level prefilter: keep target + TME lineages, cancer whitelist, patient cap.
        keep_ct = obs["cell_type"].isin(
            ["CD8_T", "CD4_T", "Treg", "NK", "Macrophage", "Monocyte", "DC", "B", "CAF", "Endothelial", "Tumor"]
        ).to_numpy(copy=True)
        if args.cancers:
            wanted = {c.strip() for c in args.cancers.split(",") if c.strip()}
            keep_ct &= obs["cancer"].isin(wanted).to_numpy()
        if args.include_tissue:
            wanted_t = {t.strip() for t in args.include_tissue.split(",") if t.strip()}
            keep_ct &= obs["tissue"].isin(wanted_t).to_numpy()
        candidates = np.where(keep_ct)[0]
        patients = np.array(sorted(np.unique(obs["patient_id"].to_numpy()[keep_ct])))
        if len(patients) > args.n_patients:
            patients = np.sort(rng.choice(patients, size=args.n_patients, replace=False))
        patient_set = set(patients)
        candidates = np.array([i for i in candidates if obs["patient_id"].iat[i] in patient_set], dtype=int)
        cap = min(args.max_cells, len(candidates))
        if cap < len(candidates):
            by_patient = {}
            for i in candidates:
                by_patient.setdefault(obs["patient_id"].iat[i], []).append(i)
            picked = []
            for idxs in by_patient.values():
                n = max(1, int(round(len(idxs) * cap / len(candidates))))
                picked.extend(rng.choice(idxs, size=min(n, len(idxs)), replace=False))
            candidates = np.sort(np.asarray(picked, dtype=int))
        print(f"[prep] Streaming {len(candidates)} prefiltered cells from {len(patients)} patients")

        # Revised protocol: split selected groups first; HVG statistics use training groups only.
        if protocol == "revised":
            cand_patients = obs["patient_id"].to_numpy()[candidates]
            split_probe = patient_split(cand_patients, args.train_frac, args.val_frac, args.test_frac, seed=args.seed)
            train_pat_set = set(map(str, split_probe["train"]))
            hvg_cells = np.array([i for i in candidates if obs["patient_id"].iat[i] in train_pat_set], dtype=int)
            if hvg_cells.size == 0:
                raise ValueError("No training cells available for training-only HVG selection")
        else:
            hvg_cells = candidates

        # Pass A: HVG selection from up to 80k random candidate cells (all genes).
        stats_cells = np.sort(rng.choice(hvg_cells, size=min(80_000, len(hvg_cells)), replace=False))
        runs = contiguous_runs(stats_cells, args.chunk_size)
        s_sum = np.zeros(len(genes), dtype=np.float64)
        s_sq = np.zeros(len(genes), dtype=np.float64)
        n_seen = 0
        for a, b in runs:
            M = read_h5_csc_columns(fh, a, b)
            n_umi = np.asarray(M.sum(axis=1)).ravel()
            M = log_normalize(M, n_umi)
            s_sum += np.asarray(M.sum(axis=0)).ravel()
            s_sq += np.asarray(M.multiply(M).sum(axis=0)).ravel()
            n_seen += M.shape[0]
        mean = s_sum / max(n_seen, 1)
        var = np.maximum(s_sq / max(n_seen, 1) - mean**2, 0.0)
        label_genes = [g for g in set(EXHAUSTION_MARKER_GENES) | set(ACTIVATION_MARKER_GENES) | set(CORE_EXHAUSTION_GENES) if g in set(genes)]
        mt_genes = [g for g in genes if str(g).upper().startswith("MT-")]
        hvg_n = min(args.hvg_top, len(genes)) if args.hvg_top else len(genes)
        hvg_idx = np.argsort(var)[-hvg_n:]
        keep_names = set(genes[hvg_idx]) | set(label_genes) | set(mt_genes)
        gene_idx = np.sort(np.array([i for i, g in enumerate(genes) if g in keep_names], dtype=int))
        keep_genes = genes[gene_idx]
        print(f"[prep] Pass A: {n_seen} cells -> {len(gene_idx)} genes ({len(label_genes)} marker + {len(mt_genes)} MT)")

        # Pass B: read selected columns x selected genes, QC, score, normalize.
        runs = contiguous_runs(candidates, args.chunk_size)
        indptr = root["indptr"]
        gene_to_pos = {g: i for i, g in enumerate(keep_genes)}
        X_parts, obs_parts = [], []
        for a, b in runs:
            M = read_h5_csc_columns(fh, a, b, gene_idx=gene_idx)
            n_gene_full = np.diff(indptr[a : b + 1])  # full-gene counts for QC
            n_umi = np.asarray(M.sum(axis=1)).ravel()
            mt_pos = [gene_to_pos[g] for g in mt_genes if g in gene_to_pos]
            pct_mt = np.asarray(M[:, mt_pos].sum(axis=1)).ravel() / np.maximum(n_umi, 1.0) * 100.0 if mt_pos else np.zeros(M.shape[0])
            ok = (n_gene_full >= args.min_genes) & (pct_mt < args.max_pct_mt) & (n_umi > 0)
            if not ok.any():
                continue
            M = log_normalize(M[ok], n_umi[ok])
            part = obs.iloc[a:b].reset_index(drop=True).iloc[ok].copy()
            part["nUMI"] = n_umi[ok].astype(np.float32)
            part["nGene"] = n_gene_full[ok].astype(np.int32)
            part["percent_mt"] = pct_mt[ok].astype(np.float32)
            X_parts.append(M)
            obs_parts.append(part)
        X = sparse.vstack(X_parts, format="csr")
        obs = pd.concat(obs_parts, ignore_index=True)
        print(f"[prep] Pass B: assembled {X.shape} from {len(runs)} chunks")

    splits = patient_split(obs["patient_id"], args.train_frac, args.val_frac, args.test_frac, seed=args.seed)
    train_mask = obs["patient_id"].isin(splits["train"]).to_numpy() if protocol == "revised" else None
    label_meta = compute_scores(X, keep_genes, obs, args.exhaustion_quantile, label_method, train_mask=train_mask)
    genes_before_exclusion = [str(g) for g in keep_genes]
    present_markers = sorted(set(EXHAUSTION_MARKER_GENES) & set(genes_before_exclusion))
    if not args.no_exclude_label_genes and present_markers:
        g_keep = np.array([i for i, g in enumerate(keep_genes) if g not in set(present_markers)], dtype=int)
        X = X[:, g_keep].tocsr()
        keep_genes = keep_genes[g_keep]
        print(f"[prep] Excluded {len(present_markers)} label genes from X: {present_markers}")
    exclusion_prov = build_feature_exclusion_provenance(
        genes_before_exclusion, [str(g) for g in keep_genes],
        exclusion_enabled=not args.no_exclude_label_genes,
    )
    dropped = exclusion_prov["removed_genes"]
    return X, keep_genes, obs, dropped, label_meta, splits, exclusion_prov


if __name__ == "__main__":
    main()
