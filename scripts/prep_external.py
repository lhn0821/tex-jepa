#!/usr/bin/env python3
"""Prepare external validation cohorts for Tex-JEPA.

Supported presets
-----------------
``gse115978``
    Melanoma immune-checkpoint cohort (Jerby-Arnon et al., Cell 2018).
    Smart-seq2 raw counts + author cell-type annotations: 7,186 cells / 32 patients.

``gse253352_bx``
    GPC3 CAR-T solid-tumour biopsy cohort (Steffin et al., Nature 2025).
    10x raw counts + Seurat metadata: 36,470 cells / 8 patients. The GEO
    metadata have no cell-type column, so coarse cell types are recovered from
    cluster-level marker programs.

The exported H5AD is restricted to the *exact* training feature set (same gene
order as ``train.h5ad``). Genes absent from the external panel are filled with
the training gene mean, so that the training-fit z-scoring maps them to zero and
they contribute no shift to the encoder input.

Usage
-----
    python scripts/prep_external.py --dataset gse115978 \\
        --counts data/external/GSE115978_counts.csv.gz \\
        --meta data/external/GSE115978_cell.annotations.csv.gz \\
        --train-stats data/tmeatlas/train_gene_stats.json \\
        --out data/external/gse115978.h5ad
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

from texjepa.data.features import build_feature_manifest
from texjepa.data.labels import assign_exhaustion_labels, compute_core_score

CORE_EXHAUSTION_GENES = (
    "PDCD1", "HAVCR2", "LAG3", "TIGIT", "TOX", "CXCL13", "ENTPD1", "CTLA4",
)
ACTIVATION_MARKER_GENES = (
    "IL2RA", "CD69", "CD44", "ICOS", "TNFRSF4", "IFNG", "GZMB", "PRF1", "CCL3", "CCL4",
)

GSE115978_CELL_TYPE_MAP = {
    "T.CD8": "CD8_T",
    "T.CD4": "CD4_T",
    "NK": "NK",
    "Macrophage": "Macrophage",
    "B.cell": "B",
    "CAF": "CAF",
    "Endo.": "Endothelial",
    "Mal": "Tumor",
    "T.cell": "Other",
    "?": "Other",
}

# Cluster-level marker programs used only for the CAR-T biopsy cohort, whose
# GEO metadata carry no cell-type column. Values are canonical Tex-JEPA labels.
GSE253352_PANELS = {
    "CD8_T": ["CD8A", "CD8B", "CD3D", "CD3E", "CD3G", "TRAC"],
    "CD4_T": ["CD4", "CD3D", "CD3E", "CD3G", "TRAC", "IL7R"],
    "Treg": ["FOXP3", "IL2RA", "TNFRSF4", "CTLA4"],
    "NK": ["NKG7", "GNLY", "KLRD1", "KLRF1", "NCAM1", "TYROBP"],
    "B": ["MS4A1", "CD79A", "CD79B", "MZB1", "CD19"],
    "Macrophage": ["CD68", "CD14", "LYZ", "S100A8", "S100A9", "ITGAM", "FCGR3A", "C1QA"],
    "CAF": ["COL1A1", "COL1A2", "COL3A1", "DCN", "LUM", "ACTA2"],
    "Endothelial": ["PECAM1", "VWF", "CDH5", "KDR", "CLDN5"],
    "Tumor": ["EPCAM", "KRT8", "KRT18", "KRT19", "GPC3", "ALB", "AFP", "KRT7", "KRT17", "KRT6A"],
}


def load_train_stats(path: str) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Read the training gene order and the training-fit mean/std."""
    with open(path, encoding="utf-8") as fh:
        stats = json.load(fh)
    genes = [str(g) for g in stats["genes"]]
    mean = np.asarray(stats["mean"], dtype=np.float32)
    std = np.asarray(stats["std"], dtype=np.float32)
    if len(genes) != len(mean) or len(mean) != len(std):
        raise ValueError("train-stats genes/mean/std length mismatch")
    return genes, mean, std


def read_gene_panel(counts_path: str, wanted: set[str], chunksize: int = 500) -> pd.DataFrame:
    """Stream a genes x cells count CSV and keep only wanted genes."""
    parts: list[pd.DataFrame] = []
    n_rows = 0
    for chunk in pd.read_csv(counts_path, index_col=0, chunksize=chunksize, low_memory=False):
        n_rows += len(chunk)
        names = chunk.index.to_numpy(dtype=str)
        mask = np.fromiter((g in wanted for g in names), dtype=bool, count=len(names))
        if mask.any():
            kept = chunk.iloc[np.where(mask)[0]].copy()
            kept.index = [str(n) for n in names[mask]]
            parts.append(kept)
    if not parts:
        raise ValueError(f"No wanted genes found in {counts_path}")
    df = pd.concat(parts)
    df = df[~df.index.duplicated(keep="first")]
    print(f"[external] read {n_rows} rows -> kept {len(df)} genes x {df.shape[1]} cells", flush=True)
    return df


def compute_scores(
    X: np.ndarray,
    genes: list[str],
    cell_types: np.ndarray,
    quantile: float,
    label_method: str = "revised",
):
    """Binary exhaustion-high label from the 8 core markers, computed inside CD8_T cells.

    Uses the shared deterministic label module: missing core markers or constant
    target scores raise a clear error under the revised method. The historical
    double-argsort method can be requested explicitly for legacy reproduction.
    """
    g2i = {g: i for i, g in enumerate(genes)}
    act_idx = [g2i[g] for g in ACTIVATION_MARKER_GENES if g in g2i]
    core = compute_core_score(X, genes, context="external cohort")
    activation = X[:, act_idx].mean(axis=1).astype(np.float32) if act_idx else np.zeros(len(X), np.float32)
    is_cd8 = cell_types == "CD8_T"
    ranked, label, meta = assign_exhaustion_labels(core, is_cd8, quantile=quantile, method=label_method)
    print(
        f"[external] Label method: {meta['label_method']} | n_target={meta['n_target']} | "
        f"high={meta['n_high']} low={meta['n_low']} | unique={meta['n_unique_scores']} | max_tie={meta.get('max_tie_size')}",
        flush=True,
    )
    return ranked.astype(np.float32), label.astype(np.int64), activation, meta


def annotate_clusters(
    X: np.ndarray, genes: list[str], clusters: np.ndarray, panels: dict[str, list[str]]
) -> tuple[np.ndarray, list[dict]]:
    """Assign each cell the marker program of its cluster (cluster-level argmax)."""
    g2i = {g: i for i, g in enumerate(genes)}
    cols = {}
    for name, gl in panels.items():
        idx = [g2i[g] for g in gl if g in g2i]
        if not idx:
            continue
        sub = X[:, idx]
        mu = sub.mean(axis=0, keepdims=True)
        sd = sub.std(axis=0, keepdims=True) + 1e-6
        cols[name] = ((sub - mu) / sd).mean(axis=1)
    scores = pd.DataFrame(cols)
    rows = []
    mapping = {}
    for c in pd.unique(clusters):
        mask = clusters == c
        means = scores[mask].mean(axis=0)
        best = str(means.idxmax())
        mapping[c] = best
        rows.append({
            "cluster": str(c), "n_cells": int(mask.sum()), "assigned": best,
            "top_means": {k: round(float(v), 2) for k, v in means.sort_values(ascending=False).head(4).items()},
        })
    cell_types = np.asarray([mapping[c] for c in clusters], dtype=object)
    return cell_types, rows


def _meta_numeric(meta: pd.DataFrame, col: str) -> np.ndarray:
    """Numeric metadata column as float64; NaN array when the column is absent."""
    if col not in meta.columns:
        return np.full(len(meta), np.nan, dtype=np.float64)
    return pd.to_numeric(meta[col], errors="coerce").to_numpy(dtype=np.float64)


def build_obs_common(meta: pd.DataFrame, cell_types: np.ndarray) -> pd.DataFrame:
    obs = pd.DataFrame(index=meta.index.copy())
    obs["cell_type"] = np.asarray(cell_types, dtype=object)
    return obs


def prep_gse115978(args, train_genes, train_mean, meta: pd.DataFrame, counts: pd.DataFrame, meta_raw=None):
    cell_order = meta.index.to_numpy(dtype=str)
    counts = counts.reindex(columns=cell_order, fill_value=0)
    meta = meta.loc[counts.columns].copy()

    n_counts_meta = _meta_numeric(meta, "no.of.reads")
    n_genes_meta = _meta_numeric(meta, "no.of.genes")
    lib = n_counts_meta.copy()
    if not np.isfinite(lib).all() or (lib <= 0).any():
        lib = counts.to_numpy(dtype=np.float32).sum(axis=0).astype(np.float64)
        print("[external] library size fallback: sum of selected genes", flush=True)

    keep = np.isfinite(n_genes_meta) & (n_genes_meta >= args.min_genes)
    keep &= np.isfinite(lib) & (lib > 0)
    print(f"[external] QC keeps {int(keep.sum())}/{len(keep)} cells (min_genes={args.min_genes})", flush=True)

    counts = counts.loc[:, keep]
    meta = meta.iloc[np.where(keep)[0]].copy()
    lib = lib[keep]
    genes = [str(g) for g in counts.index]

    X = np.log1p(counts.to_numpy(dtype=np.float32).T * (1e4 / lib[:, None]).astype(np.float32))
    cell_types = np.asarray(
        [GSE115978_CELL_TYPE_MAP.get(str(c), "Other") for c in meta["cell.types"].astype(str)], dtype=object
    )
    label_method = "legacy" if getattr(args, "legacy_label_ranking", False) else "revised"
    score, label, activation, label_meta = compute_scores(X, genes, cell_types, args.exhaustion_quantile, label_method)

    obs = build_obs_common(meta, cell_types)
    obs["patient_id"] = meta["samples"].astype(str).to_numpy()
    obs["sample_id"] = meta["samples"].astype(str).to_numpy()
    obs["cancer"] = "SKCM"
    obs["tissue"] = "Tumor"
    obs["exhaustion_score"] = score
    obs["exhaustion_label"] = label
    obs["activation_score"] = activation
    obs["treatment_group"] = meta.get("treatment.group", pd.Series(index=meta.index, dtype=str)).astype(str).to_numpy()
    obs["cohort"] = meta.get("Cohort", pd.Series(index=meta.index, dtype=str)).astype(str).to_numpy()
    obs["nUMI"] = lib.astype(np.float32)
    obs["nGene"] = n_genes_meta[keep].astype(np.float32)
    return X, genes, obs, meta.index.to_numpy(dtype=str), label_meta


def _parse_gse253352_patient(sample: str) -> str:
    """'15.CAR_P12_Bx' -> 'P12'."""
    tail = sample.split(".")[-1].replace("_Bx", "")
    if tail.startswith("CAR_"):
        tail = tail[4:]
    return tail


def prep_gse253352(args, train_genes, train_mean, meta: pd.DataFrame, counts: pd.DataFrame):
    cell_order = meta.index.to_numpy(dtype=str)
    counts = counts.reindex(columns=cell_order, fill_value=0)
    meta = meta.loc[counts.columns].copy()

    lib = _meta_numeric(meta, "nCount_RNA")
    n_genes_meta = _meta_numeric(meta, "nFeature_RNA")
    pct_mt = _meta_numeric(meta, "percent.mt")
    if not np.isfinite(lib).all() or (lib <= 0).any():
        lib = counts.to_numpy(dtype=np.float32).sum(axis=0).astype(np.float64)
        print("[external] library size fallback: sum of selected genes", flush=True)

    keep = np.isfinite(n_genes_meta) & (n_genes_meta >= args.min_genes) & np.isfinite(lib) & (lib > 0)
    if np.isfinite(pct_mt).all() and args.max_pct_mt < 100:
        keep &= pct_mt < args.max_pct_mt
    print(f"[external] QC keeps {int(keep.sum())}/{len(keep)} cells (min_genes={args.min_genes}, max_pct_mt={args.max_pct_mt})", flush=True)

    counts = counts.loc[:, keep]
    meta = meta.iloc[np.where(keep)[0]].copy()
    lib = lib[keep]
    genes = [str(g) for g in counts.index]
    X = np.log1p(counts.to_numpy(dtype=np.float32).T * (1e4 / lib[:, None]).astype(np.float32))

    cluster_col = args.cluster_col
    if cluster_col not in meta.columns:
        raise ValueError(f"Cluster column {cluster_col!r} not in metadata: {list(meta.columns)}")
    clusters = meta[cluster_col].astype(str).to_numpy()
    cell_types, cluster_rows = annotate_clusters(X, genes, clusters, GSE253352_PANELS)
    print("[external] cluster annotation:", flush=True)
    for row in cluster_rows:
        print(f"  cluster {row['cluster']:>3s} n={row['n_cells']:5d} -> {row['assigned']:11s} {row['top_means']}", flush=True)

    label_method = "legacy" if getattr(args, "legacy_label_ranking", False) else "revised"
    score, label, activation, label_meta = compute_scores(X, genes, cell_types, args.exhaustion_quantile, label_method)

    sample_ids = meta["orig.ident"].astype(str).to_numpy()
    patient_ids = np.asarray([_parse_gse253352_patient(s) for s in sample_ids], dtype=object)
    obs = build_obs_common(meta, cell_types)
    obs["patient_id"] = patient_ids
    obs["sample_id"] = sample_ids
    obs["cancer"] = "GPC3_CAR_T_solid_tumour"
    obs["tissue"] = "Tumor"
    obs["exhaustion_score"] = score
    obs["exhaustion_label"] = label
    obs["activation_score"] = activation
    obs["CAR_status"] = meta.get("CARExpression", pd.Series(index=meta.index, dtype=str)).astype(str).to_numpy()
    obs["response"] = meta.get("Response", pd.Series(index=meta.index, dtype=str)).astype(str).to_numpy()
    obs["nUMI"] = lib.astype(np.float32)
    obs["nGene"] = n_genes_meta[keep].astype(np.float32)
    obs["percent_mt"] = pct_mt[keep].astype(np.float32)
    return X, genes, obs, meta.index.to_numpy(dtype=str), label_meta


def export_h5ad(out_path: str, X: np.ndarray, genes: list[str], obs: pd.DataFrame,
                train_genes: list[str], train_mean: np.ndarray, dataset: str, summary: dict) -> None:
    import anndata as ad

    g2i = {g: i for i, g in enumerate(genes)}
    missing = [g for g in train_genes if g not in g2i]
    X_out = np.empty((X.shape[0], len(train_genes)), dtype=np.float32)
    for j, g in enumerate(train_genes):
        if g in g2i:
            X_out[:, j] = X[:, g2i[g]]
        else:
            X_out[:, j] = train_mean[j] if X.dtype.kind == "f" else 0.0
    if missing:
        print(f"[external] {len(missing)} training genes absent from panel; filled with training mean", flush=True)

    obs = obs.copy()
    obs.index = [str(i) for i in obs.index]
    for col in obs.columns:
        if obs[col].dtype.kind in "OUS":
            obs[col] = obs[col].astype(str)
    manifest = build_feature_manifest(
        list(train_genes),
        extra={
            "label_genes_present_in_training_panel": sorted(set(CORE_EXHAUSTION_GENES) & set(train_genes)),
        },
    )
    adata = ad.AnnData(
        X=sparse.csr_matrix(X_out),
        obs=obs,
        var=pd.DataFrame(index=list(train_genes)),
    )
    adata.uns["external_source"] = dataset
    adata.uns["missing_genes"] = missing
    adata.uns["feature_manifest_version"] = manifest["manifest_version"]
    adata.uns["feature_sha256"] = manifest["sha256"]
    adata.uns["label_genes_present_in_exported_features"] = manifest["label_genes_present_in_training_panel"]
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    adata.write_h5ad(out)
    summary.update({
        "dataset": dataset,
        "output": str(out),
        "n_cells": int(X_out.shape[0]),
        "n_genes_train": len(train_genes),
        "n_genes_missing": len(missing),
        "missing_genes": missing[:50],
        "missing_genes_truncated": len(missing) > 50,
        "n_missing_genes_total": len(missing),
        "feature_manifest": {
            "manifest_version": manifest["manifest_version"],
            "n_features": manifest["n_features"],
            "sha256": manifest["sha256"],
            "duplicates": manifest["duplicates"],
        },
        "label_genes_present_in_exported_features": manifest["label_genes_present_in_training_panel"],
        "label_gene_exclusion_note": (
            "External H5AD features are restricted to train_genes order; exported panel contains "
            "label genes listed in label_genes_present_in_exported_features (expected empty)."
        ),
    })
    with open(out.with_suffix(".summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    print(f"[external] wrote {out} ({X_out.shape[0]} cells x {X_out.shape[1]} genes)", flush=True)
    print("[external] summary:", json.dumps({k: v for k, v in summary.items() if k != "missing_genes"}, indent=2), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", choices=["gse115978", "gse253352_bx"], required=True)
    parser.add_argument("--counts", required=True, help="Genes x cells raw-count CSV (.gz), first column = gene symbols")
    parser.add_argument("--meta", required=True, help="Cell metadata CSV (.gz)")
    parser.add_argument("--train-stats", required=True, help="JSON with training 'genes', 'mean', 'std'")
    parser.add_argument("--out", required=True, help="Output .h5ad path")
    parser.add_argument("--min-genes", type=int, default=200)
    parser.add_argument("--max-pct-mt", type=float, default=20.0)
    parser.add_argument("--exhaustion-quantile", type=float, default=0.5)
    parser.add_argument("--cluster-col", default="seurat_clusters", help="Cluster column (gse253352_bx only)")
    parser.add_argument("--chunk-size", type=int, default=500)
    parser.add_argument("--legacy-label-ranking", action="store_true",
                        help="Use historical v0.3 double-argsort ranking (tie-unstable; reproduction only)")
    args = parser.parse_args()

    train_genes, train_mean, _ = load_train_stats(args.train_stats)

    if args.dataset == "gse115978":
        meta = pd.read_csv(args.meta, index_col=0)
        meta.index = meta.index.astype(str)
    else:
        meta = pd.read_csv(args.meta, index_col=0)
        meta.index = meta.index.astype(str)

    wanted = set(train_genes) | set(CORE_EXHAUSTION_GENES) | set(ACTIVATION_MARKER_GENES)
    for panel in GSE253352_PANELS.values():
        wanted.update(panel)
    counts = read_gene_panel(args.counts, wanted, chunksize=args.chunk_size)

    if args.dataset == "gse115978":
        X, genes, obs, cell_ids, label_meta = prep_gse115978(args, train_genes, train_mean, meta, counts)
    else:
        X, genes, obs, cell_ids, label_meta = prep_gse253352(args, train_genes, train_mean, meta, counts)

    label = obs["exhaustion_label"].to_numpy()
    summary = {
        "n_cd8": int((obs["cell_type"] == "CD8_T").sum()),
        "exhaustion_high": int((label == 1).sum()),
        "exhaustion_low": int((label == 0).sum()),
        "cell_type_counts": {str(k): int(v) for k, v in obs["cell_type"].value_counts().items()},
        "n_patients": int(obs["patient_id"].nunique()),
        "patients": sorted(obs["patient_id"].unique().tolist())[:50],
        "n_genes_present": int(len(genes)),
        "n_genes_present_in_train_panel": int(sum(1 for g in genes if g in set(train_genes))),
        "n_extra_marker_or_panel_genes": int(sum(1 for g in genes if g not in set(train_genes))),
        "label_method": label_meta["label_method"],
        "label_metadata": label_meta,
    }
    export_h5ad(args.out, X, genes, obs, train_genes, train_mean, args.dataset, summary)


if __name__ == "__main__":
    main()
