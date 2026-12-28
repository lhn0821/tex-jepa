#!/usr/bin/env python3
"""Export training gene order and mean/std from a trained checkpoint (RC2).

Fixes the reproduction-guide cyclic dependency: ``train_gene_stats.json`` must be
created AFTER training produces the checkpoint (the checkpoint stores the
training-split ``gene_mean``/``gene_std`` and optional ``input_contract``), and
BEFORE ``scripts/prep_external.py`` aligns external cohorts to the training panel.

Writes a NEW JSON file (refuses to overwrite an existing file unless
``--overwrite`` is given). Never modifies the checkpoint or training data.

Example
-------
    python scripts/export_train_gene_stats.py \
        --ckpt checkpoints/texjepa_tmeatlas_v6.pt \
        --train-h5ad data/tmeatlas/train.h5ad \
        --out data/tmeatlas/train_gene_stats.json
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
from pathlib import Path

import torch

from texjepa.data.features import sha256_feature_list
from texjepa.input_contract import contract_summary, legacy_or_verified_status


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ckpt", required=True, help="Trained checkpoint (.pt) containing cfg.data.gene_mean/gene_std")
    parser.add_argument("--train-h5ad", default=None,
                        help="Training H5AD; if given, var_names must match the checkpoint feature order")
    parser.add_argument("--out", required=True, help="Output JSON path (new file)")
    parser.add_argument("--overwrite", action="store_true", help="Allow overwriting an existing JSON file")
    args = parser.parse_args()

    ckpt_path = Path(args.ckpt)
    out_path = Path(args.out)
    if not ckpt_path.is_file():
        raise SystemExit(f"Checkpoint not found: {ckpt_path}")
    if out_path.exists() and not args.overwrite:
        raise SystemExit(f"Refusing to overwrite existing {out_path}; pass --overwrite or choose a new --out.")

    state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if not isinstance(state, dict) or "cfg" not in state:
        raise SystemExit("Checkpoint is not a Tex-JEPA training checkpoint (missing 'cfg').")
    dcfg = state.get("cfg", {}).get("data", {})
    mean = dcfg.get("gene_mean")
    std = dcfg.get("gene_std")
    if not mean or not std:
        raise SystemExit(
            "Checkpoint has no cfg.data.gene_mean/gene_std. Train with data.standardize_genes=true on the "
            "training split (split_mode='none' evaluation refuses to fit statistics on evaluation data)."
        )
    if len(mean) != len(std):
        raise SystemExit(f"Checkpoint gene_mean/gene_std length mismatch: {len(mean)} vs {len(std)}")

    contract = state.get("input_contract")
    h5_genes = None
    if args.train_h5ad:
        import anndata as ad

        h5_path = Path(args.train_h5ad)
        if not h5_path.is_file():
            raise SystemExit(f"Training H5AD not found: {h5_path}")
        adata = ad.read_h5ad(h5_path, backed="r")
        try:
            h5_genes = [str(g) for g in adata.var_names]
        finally:
            try:
                adata.file.close()
            except Exception:
                pass

    if contract and contract.get("feature_names"):
        genes = [str(g) for g in contract["feature_names"]]
        if len(genes) != len(mean):
            raise SystemExit(f"Input contract feature count {len(genes)} != checkpoint gene_mean length {len(mean)}")
        if h5_genes is not None and h5_genes != genes:
            raise SystemExit(
                "Training H5AD var_names/order do not match the checkpoint input_contract feature order. "
                "Refusing to export inconsistent training gene statistics."
            )
    elif h5_genes is not None:
        genes = h5_genes
        if len(genes) != len(mean):
            raise SystemExit(f"Training H5AD has {len(genes)} features but checkpoint gene_mean has {len(mean)} entries.")
    else:
        raise SystemExit(
            "Checkpoint has no input_contract.feature_names; pass --train-h5ad so the ordered feature list can be read. "
            "Legacy checkpoints without a contract remain unverified."
        )

    if len(set(genes)) != len(genes):
        raise SystemExit("Feature list contains duplicate gene names; refusing to export ambiguous train_gene_stats.json.")

    payload = {
        "genes": genes,
        "mean": [float(x) for x in mean],
        "std": [float(x) for x in std],
        "n_genes": len(genes),
        "feature_sha256": sha256_feature_list(genes),
        "source_checkpoint": str(ckpt_path),
        "source_train_h5ad": str(args.train_h5ad) if args.train_h5ad else None,
        "input_contract_status": legacy_or_verified_status(contract),
        "input_contract": contract_summary(contract),
        "created_at_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "note": "Training-split gene order and standardization statistics exported after training (RC2 dependency order).",
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in payload.items() if k not in ("genes", "mean", "std")}, indent=2))


if __name__ == "__main__":
    main()
