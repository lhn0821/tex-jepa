"""Shared data-loading entry point used by training/evaluation scripts."""

from __future__ import annotations

from typing import Any

from .dataset import exclude_label_genes, load_h5ad
from .synthetic import load_demo_npz


def load_data_from_config(cfg: dict[str, Any]) -> dict[str, Any]:
    """Load data according to ``cfg['data']`` (H5AD or synthetic NPZ).

    Centralises the previously duplicated ``load_data`` helpers in
    ``scripts/train.py`` and ``scripts/eval.py``.
    """
    dcfg = cfg["data"]
    if dcfg.get("h5ad_path"):
        return load_h5ad(
            dcfg["h5ad_path"],
            target_cell_type=dcfg.get("target_cell_type", "CD8_T"),
            tme_cell_types=dcfg.get("tme_cell_types"),
            exclude_labels=bool(dcfg.get("exclude_label_genes", True)),
            min_genes=int(dcfg.get("min_genes", 200)),
            max_pct_mt=float(dcfg.get("max_pct_mt", 20.0)),
            hvg_top=int(dcfg.get("hvg_top", 3000)),
            already_lognormalized=bool(dcfg.get("already_lognormalized", False)),
            hvg_fit_on_train=bool(dcfg.get("hvg_fit_on_train", dcfg.get("split_mode", "patient") == "patient")),
            train_frac=float(dcfg.get("train_frac", 0.7)),
            val_frac=float(dcfg.get("val_frac", 0.15)),
            test_frac=float(dcfg.get("test_frac", 0.15)),
            seed=int(cfg.get("seed", 42)),
        )
    data = load_demo_npz(dcfg["npz_path"])
    if dcfg.get("exclude_label_genes", True):
        X, genes, dropped = exclude_label_genes(data["X"], data["gene_names"])
        data["X"], data["gene_names"] = X, genes
        print(f"[texjepa] Excluded {len(dropped)} label-defining genes from demo inputs")
    return data
