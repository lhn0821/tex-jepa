#!/usr/bin/env python3
"""Train Tex-JEPA on synthetic demo or H5AD data, then run grouped evaluation.

Examples
--------
    python scripts/train.py --config configs/default.json --tag v0
    python scripts/train.py --config configs/tmeatlas_v6.json --tag tmeatlas_v6 --seed 42
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import torch

from texjepa.benchmark import collect_run_metadata
from texjepa.config import config_hash, format_config_summary, load_config, validate_config
from texjepa.data.loading import load_data_from_config
from texjepa.evaluate import evaluate_model
from texjepa.input_contract import build_input_contract, contract_summary, data_version_from_source
from texjepa.models import TexJEPA
from texjepa.train import build_loaders, fit, set_seed
from texjepa.utils.logging import get_logger, setup_logging

logger = get_logger("scripts.train")


def load_data(cfg: dict[str, Any]) -> dict[str, Any]:
    """Backward-compatible alias for :func:`texjepa.data.loading.load_data_from_config`."""
    return load_data_from_config(cfg)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/default.json", help="Path to JSON config")
    parser.add_argument("--tag", default="v0", help="Tag used for checkpoint filename (checkpoints/texjepa_<tag>.pt)")
    parser.add_argument("--seed", type=int, default=None, help="Override cfg['seed']")
    parser.add_argument("--device", default=None, help="Override cfg['train']['device'] (auto/cpu/cuda/mps)")
    parser.add_argument("--overwrite", action="store_true", help="Allow overwriting an existing checkpoint file")
    args = parser.parse_args()

    setup_logging()
    cfg = load_config(args.config)
    if args.seed is not None:
        cfg["seed"] = int(args.seed)
    if args.device is not None:
        cfg["train"]["device"] = args.device
    validate_config(cfg)
    set_seed(int(cfg.get("seed", 42)))
    logger.info("Config: %s", format_config_summary(cfg))
    logger.info("Config hash: %s", config_hash(cfg)[:16])

    ckpt_path = Path(cfg["train"]["ckpt_dir"]) / f"texjepa_{args.tag}.pt"
    if ckpt_path.exists() and not args.overwrite:
        raise SystemExit(
            f"Refusing to overwrite existing checkpoint {ckpt_path}. Use a new --tag/ckpt_dir or pass --overwrite."
        )

    data = load_data(cfg)
    logger.info("Loaded data: X=%s, cells=%d, genes=%d", data["X"].shape, len(data["obs"]), len(data["gene_names"]))
    bundle = build_loaders(data, cfg)
    model = TexJEPA(
        n_genes=data["X"].shape[1],
        tme_dim=bundle["tme_dim"],
        use_tme=(args.tag != "wo_tme"),
        **{k: cfg["model"][k] for k in (
            "hidden_dim", "latent_dim", "cell_layers", "tme_layers",
            "predictor_layers", "dropout", "ema_decay",
        )},
    )
    history = fit(model, bundle, cfg)
    metrics = evaluate_model(model, bundle, cfg)

    dcfg = cfg["data"]
    source_path = dcfg.get("npz_path") if dcfg.get("demo") else dcfg.get("h5ad_path")
    preprocessing = data.get("preprocessing") or {}
    preprocessing_protocol = (
        preprocessing.get("preprocessing_protocol")
        or dcfg.get("preprocessing_protocol")
        or ("demo_synthetic" if dcfg.get("demo") else "unknown")
    )
    input_contract = build_input_contract(
        data["gene_names"],
        cfg=cfg,
        n_genes=data["X"].shape[1],
        tme_dim=bundle["tme_dim"],
        data_version=data_version_from_source(source_path, len(data["obs"]), preprocessing=preprocessing),
        preprocessing_protocol=preprocessing_protocol,
        standardize_stats_source=bundle.get("gene_stats_source", "unknown"),
        config_hash=config_hash(cfg),
    )

    os.makedirs(cfg["train"]["ckpt_dir"], exist_ok=True)
    ckpt = ckpt_path
    split_mode = cfg["data"].get("split_mode", "patient")
    metadata = collect_run_metadata(cfg, extra={
        "script": "scripts/train.py", "tag": args.tag,
        "evaluation_protocol": "training_diagnostics",
        "split_mode": split_mode,
        "split_roles": (
            {"train": "training_diagnostics", "val": "validation_monitoring", "test": "internal_held_out_development_split"}
            if split_mode == "patient"
            else {"all": "in_sample_diagnostic", "note": "split_mode='none': train/val/test metrics refer to the same loaded file (not independent splits)"}
        ),
        "input_contract": contract_summary(input_contract),
    })
    torch.save({
        "model": model.state_dict(),
        "cfg": cfg,
        "history": history,
        "metrics": metrics,
        "metadata": metadata,
        "config_hash": config_hash(cfg),
        "input_contract": input_contract,
    }, ckpt)
    logger.info("Saved checkpoint -> %s", ckpt)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
