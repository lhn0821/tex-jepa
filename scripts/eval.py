#!/usr/bin/env python3
"""Evaluate a saved checkpoint and optionally run baseline comparisons.

Examples
--------
    python scripts/eval.py --config configs/default.json \
        --ckpt checkpoints/texjepa_v0.pt --out outputs/metrics.json --baselines

    # External cohort: always pass --train-h5ad so baselines are fitted on train only
    python scripts/eval.py --config configs/benchmark/selected_jepa_random_tme.json \
        --h5ad data/external/gse115978.h5ad --train-h5ad data/tmeatlas_revised/train.h5ad \
        --ckpt checkpoints_benchmark/texjepa_tmeatlas_v6_s42.pt --baselines --out outputs/external/gse115978.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch

from texjepa.baselines import (
    build_vanilla_jepa,
    pca_logreg_baseline,
    train_autoencoder,
    train_supervised_mlp,
)
from texjepa.benchmark import collect_run_metadata
from texjepa.config import config_hash, load_config, validate_config
from texjepa.data.loading import load_data_from_config
from texjepa.evaluate import evaluate_model, evaluate_split
from texjepa.input_contract import contract_summary, validate_contract_against_input
from texjepa.models import TexJEPA
from texjepa.train import build_loaders, fit, get_device, set_seed
from texjepa.utils.logging import get_logger, setup_logging

logger = get_logger("scripts.eval")


def load_data(cfg: dict[str, Any]) -> dict[str, Any]:
    """Backward-compatible alias for :func:`texjepa.data.loading.load_data_from_config`."""
    return load_data_from_config(cfg)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/default.json")
    parser.add_argument("--ckpt", default="checkpoints/texjepa_v0.pt")
    parser.add_argument("--out", default="outputs/metrics.json")
    parser.add_argument("--h5ad", default=None, help="Override data.h5ad_path (e.g. external test.h5ad)")
    parser.add_argument("--train-h5ad", default=None,
                        help="Training H5AD used to fit baselines without test leakage (required for --baselines on external data)")
    parser.add_argument("--baselines", action="store_true", help="Also evaluate PCA/MLP/AutoEncoder/Vanilla-JEPA baselines")
    parser.add_argument("--allow-in-sample-baselines", action="store_true",
                        help="Explicitly allow fitting baselines on the evaluation H5AD (not recommended; leaks test data)")
    parser.add_argument("--seed", type=int, default=None, help="Override cfg['seed']")
    parser.add_argument("--overwrite", action="store_true", help="Allow overwriting an existing output file")
    parser.add_argument(
        "--protocol", default="auto",
        choices=["auto", "within_cohort_grouped_cv", "held_out_evaluation", "external_cohort_evaluation",
                 "in_sample_diagnostic", "frozen_probe_transfer", "training_diagnostics"],
        help="Evaluation protocol name recorded in output metadata (auto = infer from split_mode/paths)",
    )
    args = parser.parse_args()

    setup_logging()
    cfg = load_config(args.config)
    if args.seed is not None:
        cfg["seed"] = int(args.seed)
    original_h5ad = cfg["data"].get("h5ad_path")
    if args.h5ad:
        cfg["data"]["h5ad_path"] = args.h5ad
    validate_config(cfg)

    out_path = Path(args.out)
    if out_path.exists() and not args.overwrite:
        raise SystemExit(
            f"Refusing to overwrite existing evaluation output {out_path}. Use a new --out or pass --overwrite."
        )
    ckpt_path = Path(args.ckpt)
    if not ckpt_path.exists():
        raise SystemExit(f"Checkpoint not found: {ckpt_path}. Train first with scripts/train.py or pass --ckpt.")
    state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    ckpt_data = state.get("cfg", {}).get("data", {})
    if ckpt_data.get("gene_mean") and ckpt_data.get("gene_std"):
        cfg["data"]["gene_mean"] = ckpt_data["gene_mean"]
        cfg["data"]["gene_std"] = ckpt_data["gene_std"]
    if cfg["data"].get("split_mode", "patient") == "none" and not (
        cfg["data"].get("gene_mean") and cfg["data"].get("gene_std")
    ):
        raise SystemExit(
            "Checkpoint has no training gene_mean/gene_std but split_mode='none' evaluation is requested. "
            "Refusing to fit standardization statistics on evaluation data (would leak evaluation distribution). "
            "Use a checkpoint trained with data.standardize_genes=true and training-split statistics, or "
            "re-train/export training statistics on the training split."
        )

    # Guard against fitting training-type baselines directly on an external evaluation file.
    if args.baselines and args.h5ad and cfg["data"].get("split_mode", "patient") == "none" \
            and not args.train_h5ad and not args.allow_in_sample_baselines:
        raise SystemExit(
            "Refusing to fit baselines in-sample on --h5ad without --train-h5ad. "
            "Pass --train-h5ad data/tmeatlas/train.h5ad (recommended) or explicitly "
            "pass --allow-in-sample-baselines for a diagnostic-only in-sample run."
        )

    set_seed(int(cfg.get("seed", 42)))
    data = load_data(cfg)
    input_contract = state.get("input_contract")
    try:
        contract_status = validate_contract_against_input(
            input_contract, data["gene_names"], cfg=cfg, tme_dim=data["X"].shape[1]
        )
    except ValueError as exc:
        raise SystemExit(f"Input contract validation failed: {exc}")
    if contract_status.get("status") == "legacy_unverified":
        logger.warning("LEGACY CHECKPOINT: %s", contract_status.get("warning"))
    bundle = build_loaders(data, cfg)

    train_bundle = None
    if args.train_h5ad:
        train_cfg = json.loads(json.dumps(cfg))
        train_cfg["data"]["h5ad_path"] = args.train_h5ad
        validate_config(train_cfg)
        train_bundle = build_loaders(load_data(train_cfg), train_cfg)
        logger.info("Loaded separate training bundle for baselines: %s", args.train_h5ad)

    mcfg = cfg["model"]
    model = TexJEPA(
        n_genes=data["X"].shape[1],
        tme_dim=bundle["tme_dim"],
        hidden_dim=mcfg["hidden_dim"],
        latent_dim=mcfg["latent_dim"],
        cell_layers=mcfg["cell_layers"],
        tme_layers=mcfg["tme_layers"],
        predictor_layers=mcfg["predictor_layers"],
        dropout=mcfg["dropout"],
        ema_decay=mcfg["ema_decay"],
    )
    try:
        model.load_state_dict(state["model"])
    except RuntimeError as exc:
        raise SystemExit(f"Checkpoint model is incompatible with the configured architecture: {exc}")
    split_mode = cfg["data"].get("split_mode", "patient")
    if split_mode == "patient":
        results: dict[str, Any] = {"Tex-JEPA": evaluate_model(model, bundle, cfg)}
    else:
        # split_mode='none': single designated evaluation file; do not report
        # duplicated train/val/test keys from the same cells as independent splits.
        device = get_device(cfg["train"]["device"])
        model = model.to(device)
        results = {"Tex-JEPA": {"test": evaluate_split(
            model, bundle["loaders"]["test"], device,
            cfg["eval"]["n_splits"], int(cfg.get("eval", {}).get("n_bootstrap", 0)),
            int(cfg.get("eval", {}).get("bootstrap_seed", cfg.get("seed", 42))),
        )}}

    if args.baselines:
        src = train_bundle or bundle
        test_loader = bundle["loaders"]["test"]
        logger.info("Running baselines (fit source: %s)", "separate train bundle" if train_bundle else "same bundle")
        pca_res = pca_logreg_baseline(bundle, n_splits=cfg["eval"]["n_splits"], fit_bundle=src)
        if split_mode == "none":
            pca_res = {"test": pca_res.get("test", next(iter(pca_res.values())))}
        results["PCA+LogReg"] = pca_res
        results["MLP"] = train_supervised_mlp(
            src, cfg, eval_loader=test_loader,
            legacy_probe=bool(cfg.get("eval", {}).get("mlp_legacy_probe", False)),
        )
        results["AutoEncoder"] = train_autoencoder(src, cfg, eval_loader=test_loader)
        vanilla = build_vanilla_jepa(cfg, data["X"].shape[1], src["tme_dim"])
        set_seed(int(cfg.get("seed", 42)))
        fit(vanilla, src, cfg)
        results["Vanilla-JEPA"] = {
            "test": evaluate_split(vanilla, test_loader, get_device(cfg["train"]["device"]), cfg["eval"]["n_splits"])
        }

    # Resolve protocol name (explicit or inferred)
    eval_source = str(args.h5ad) if args.h5ad else str(original_h5ad)
    if args.protocol != "auto":
        protocol_name = args.protocol
    elif split_mode == "patient":
        protocol_name = "within_cohort_grouped_cv"
    elif args.h5ad is None:
        protocol_name = "in_sample_diagnostic"
    else:
        eval_p = Path(args.h5ad).resolve()
        if args.train_h5ad:
            train_p = Path(args.train_h5ad).resolve()
            if eval_p == train_p:
                protocol_name = "in_sample_diagnostic"
            elif eval_p.parent == train_p.parent:
                protocol_name = "held_out_evaluation"
            else:
                protocol_name = "external_cohort_evaluation"
        else:
            protocol_name = "held_out_evaluation"
    split_roles = (
        {"train": "training_diagnostics", "val": "validation_monitoring", "test": "held_out_evaluation"}
        if split_mode == "patient"
        else {"test": protocol_name}
    )
    model_supervision = {
        "Tex-JEPA": {"uses_target_labels_for_representation": False, "probe_uses_target_labels": True, "input_view": "masked_context"},
        "Vanilla-JEPA": {"uses_target_labels_for_representation": False, "probe_uses_target_labels": True, "input_view": "masked_context"},
        "AutoEncoder": {"uses_target_labels_for_representation": False, "probe_uses_target_labels": True, "input_view": "masked_context"},
        "PCA+LogReg": {"uses_target_labels_for_representation": False, "probe_uses_target_labels": True, "input_view": "full_features"},
        "MLP": {
            "uses_target_labels_for_representation": True,
            "probe_uses_target_labels": bool(cfg.get("eval", {}).get("mlp_legacy_probe", False)),
            "input_view": "masked_context",
        },
    }
    metadata = collect_run_metadata(
        cfg,
        extra={
            "script": "scripts/eval.py",
            "checkpoint": str(ckpt_path),
            "eval_h5ad": str(args.h5ad) if args.h5ad else None,
            "evaluation_data_source": eval_source,
            "train_h5ad_for_baselines": str(args.train_h5ad) if args.train_h5ad else None,
            "config_hash": config_hash(cfg),
            "protocol": protocol_name,
            "evaluation_protocol": protocol_name,
            "split_mode": split_mode,
            "split_roles": split_roles,
            "single_file_evaluation_note": (
                "split_mode='none': the evaluation file is one designated cohort/split; only the 'test' key is reported. "
                "It is not a train/val/test split and must not be described as such."
                if split_mode == "none" else
                "split_mode='patient': test split is an internal held-out split from the loaded dataset; train/val keys are diagnostics."
            ),
            "model_supervision": {k: v for k, v in model_supervision.items() if k == "Tex-JEPA" or args.baselines},
            "target_labels_note": (
                "Linear probes are fitted with target labels inside GroupKFold folds (cross-validated linear probe). "
                "Supervised MLP uses target labels for representation/classifier training."
            ),
            "input_contract": contract_summary(input_contract),
            "input_contract_status": contract_status.get("status"),
            "input_contract_warning": contract_status.get("warning"),
        },
    )
    payload = dict(results)
    payload["_metadata"] = metadata

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    logger.info("Wrote %s", out_path)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
