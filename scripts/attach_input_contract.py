#!/usr/bin/env python3
"""Attach an RC2 input feature contract to a legacy checkpoint (writes a NEW file).

The original checkpoint is never modified. Provide the exact ordered feature list
used to train the model (from a feature manifest JSON, an H5AD var_names list, or
a plain text file with one gene per line). The feature count is verified against
the checkpoint's cell-encoder input dimension before writing.

Usage:
    python scripts/attach_input_contract.py --ckpt old.pt --h5ad data/tmeatlas/train.h5ad --out new.pt
    python scripts/attach_input_contract.py --ckpt old.pt --feature-manifest feature_manifest.json --out new.pt
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from texjepa.input_contract import build_input_contract


def _load_features(args) -> list[str]:
    if args.feature_manifest:
        data = json.loads(Path(args.feature_manifest).read_text(encoding="utf-8"))
        feats = data["features"] if isinstance(data, dict) and "features" in data else data
    elif args.h5ad:
        import anndata as ad

        feats = list(map(str, ad.read_h5ad(args.h5ad, backed="r").var_names))
    elif args.features_txt:
        feats = [line.strip() for line in Path(args.features_txt).read_text(encoding="utf-8").splitlines() if line.strip()]
    else:
        raise SystemExit("Provide one of --feature-manifest / --h5ad / --features-txt")
    return [str(g) for g in feats]


def _model_input_dim(state_dict: dict) -> int | None:
    # MLPEncoder: LayerNorm first, then Linear(in_dim, hidden)
    for k, v in state_dict.items():
        if k.startswith("cell_encoder.net.") and k.endswith(".weight") and v.ndim == 2:
            return int(v.shape[1])
    for k, v in state_dict.items():
        if k.startswith("cell_encoder.net.") and k.endswith(".weight") and v.ndim == 1:
            return int(v.shape[0])
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--feature-manifest", default=None)
    parser.add_argument("--h5ad", default=None)
    parser.add_argument("--features-txt", default=None)
    parser.add_argument("--preprocessing-protocol", default="legacy_user_supplied_manifest")
    args = parser.parse_args()
    src, dst = Path(args.ckpt), Path(args.out)
    if src.resolve() == dst.resolve():
        raise SystemExit("Refusing to overwrite the original checkpoint; choose a different --out path.")
    state = torch.load(src, map_location="cpu", weights_only=False)
    feats = _load_features(args)
    if len(set(feats)) != len(feats):
        raise SystemExit("Feature list contains duplicate gene names; refusing to attach contract.")
    dim = _model_input_dim(state.get("model", {}))
    if dim is None:
        raise SystemExit("Could not infer cell_encoder input dimension from checkpoint state_dict.")
    if dim != len(feats):
        raise SystemExit(f"Feature-count mismatch: checkpoint expects {dim}, provided feature list has {len(feats)}.")
    cfg = state.get("cfg", {})
    from texjepa.config import config_hash

    contract = build_input_contract(
        feats,
        cfg=cfg,
        n_genes=len(feats),
        tme_dim=len(feats),
        data_version={"source": args.h5ad or args.feature_manifest or args.features_txt, "note": "user-supplied feature list for legacy checkpoint"},
        preprocessing_protocol=args.preprocessing_protocol,
        standardize_stats_source="legacy_unknown" if not (cfg.get("data", {}).get("gene_mean")) else "checkpoint_train_stats",
        config_hash=config_hash(cfg) if cfg else "",
    )
    contract["migrated_from_legacy_ckpt"] = str(src)
    state["input_contract"] = contract
    torch.save(state, dst)
    print(f"Wrote {dst} with input contract: {len(feats)} features, sha256={contract['feature_sha256'][:16]}... (original unchanged)")


if __name__ == "__main__":
    main()
