#!/usr/bin/env python3
"""Zero-shot cross-cohort transfer of a TMEAtlas-trained linear probe.

For the evaluation paper we contrast two protocols:
  * within-cohort probe (GroupKFold inside each external cohort) -- ``eval.py``
  * zero-shot transfer: fit the probe once on TMEAtlas train.h5ad embeddings
    and apply it, without refitting, to test.h5ad / GSE115978 / GSE253352.

Methods compared: Tex-JEPA z (128d), Tex-JEPA z_cell (cell-encoder output; latent_dim=128), PCA(50) of raw
standardized genes. Reported: AUROC, AUPRC, balanced accuracy (threshold 0.5),
Spearman with the continuous exhaustion score.

Usage:
    python scripts/eval_transfer_probe.py --config configs/benchmark/selected_jepa_random_tme.json \
        --ckpt checkpoints_benchmark/texjepa_tmeatlas_v6_s42.pt \
        --out outputs/zero_shot_transfer.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, balanced_accuracy_score, roc_auc_score

from texjepa.benchmark import collect_run_metadata
from texjepa.config import load_config
from texjepa.data.dataset import load_h5ad
from texjepa.evaluate import extract_embeddings
from texjepa.input_contract import validate_contract_against_input
from texjepa.models import TexJEPA
from texjepa.train import build_loaders, get_device, set_seed


def load_bundle(path: str, cfg: dict) -> tuple[dict, dict]:
    cc = json.loads(json.dumps(cfg))
    cc["data"]["h5ad_path"] = path
    d = load_h5ad(
        path,
        target_cell_type=cfg["data"]["target_cell_type"],
        tme_cell_types=cfg["data"]["tme_cell_types"],
        exclude_labels=False,
        min_genes=0,
        max_pct_mt=100,
        hvg_top=0,
        already_lognormalized=bool(cfg["data"].get("already_lognormalized", False)),
    )
    return build_loaders(d, cc), d


@torch.no_grad()
def encode_cell_encoder(model: TexJEPA, X: np.ndarray, device: torch.device, batch_size: int = 2048) -> np.ndarray:
    """L2-normalized cell-encoder output for raw standardized features (batched)."""
    out = []
    for i in range(0, len(X), batch_size):
        xb = torch.from_numpy(np.ascontiguousarray(X[i:i + batch_size])).to(device)
        out.append(torch.nn.functional.normalize(model.cell_encoder(xb), dim=-1).cpu().numpy())
    return np.concatenate(out, axis=0)


def metrics(y: np.ndarray, prob: np.ndarray, score: np.ndarray | None) -> dict[str, float]:
    out = {
        "auroc": float(roc_auc_score(y, prob)),
        "auprc": float(average_precision_score(y, prob)),
        "balanced_accuracy": float(balanced_accuracy_score(y, (prob >= 0.5).astype(int))),
    }
    if score is not None:
        out["spearman_score"] = float(spearmanr(prob, score).statistic)
    out["n_cells"] = int(len(y))
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.json")
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--train-h5ad", default="data/tmeatlas/train.h5ad")
    parser.add_argument("--eval", nargs="+", required=True, help="label=h5ad pairs, e.g. test=data/tmeatlas/test.h5ad")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    cfg = load_config(args.config)
    ckpt_path = Path(args.ckpt)
    if not ckpt_path.exists():
        raise SystemExit(f"Checkpoint not found: {ckpt_path}")
    state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    ck = state.get("cfg", {}).get("data", {})
    if ck.get("gene_mean") and ck.get("gene_std"):
        cfg["data"]["gene_mean"] = ck["gene_mean"]
        cfg["data"]["gene_std"] = ck["gene_std"]
    set_seed(cfg["seed"])
    device = get_device(cfg["train"]["device"])
    mcfg = cfg["model"]

    tr_bundle, tr_data = load_bundle(args.train_h5ad, cfg)
    try:
        tr_contract_status = validate_contract_against_input(
            state.get("input_contract"), tr_data["gene_names"], cfg=cfg, tme_dim=tr_data["X"].shape[1]
        )
    except ValueError as exc:
        raise SystemExit(f"Input contract validation failed for training data: {exc}")
    n_genes = tr_data["X"].shape[1]
    model = TexJEPA(
        n_genes=n_genes,
        tme_dim=tr_bundle["tme_dim"],
        **{k: mcfg[k] for k in ("hidden_dim", "latent_dim", "cell_layers", "tme_layers",
                                "predictor_layers", "dropout", "ema_decay")},
    ).to(device)
    model.load_state_dict(state["model"])

    # Embeddings of the training split (all cells in train.h5ad carry labels only for CD8_T).
    tr_emb = extract_embeddings(model, tr_bundle["loaders"]["test"], device)
    tr_ds = tr_bundle["loaders"]["test"].dataset
    valid_tr = tr_ds.obs["exhaustion_label"] >= 0
    X_tr = tr_ds.X.numpy()[valid_tr]
    y_tr = tr_emb["label"]

    zc_tr = encode_cell_encoder(model, X_tr, device)
    pca = PCA(n_components=50, random_state=0).fit(X_tr)
    pc_tr = pca.transform(X_tr)

    base_probes = {}
    for name, Z in (("Tex-JEPA z", tr_emb["z"]), ("Tex-JEPA z_cell", zc_tr), ("PCA50 raw", pc_tr)):
        clf = LogisticRegression(max_iter=2000, class_weight="balanced")
        clf.fit(Z, y_tr)
        base_probes[name] = clf

    results: dict[str, dict[str, dict[str, float]]] = {"train_fit": {}}
    for name, clf in base_probes.items():
        results["train_fit"][name] = {"in_fit": metrics(y_tr, clf.predict_proba(
            {"Tex-JEPA z": tr_emb["z"], "Tex-JEPA z_cell": zc_tr, "PCA50 raw": pc_tr}[name])[:, 1], tr_emb["score"])}

    for spec in args.eval:
        label, path = spec.split("=", 1)
        eb, ed = load_bundle(path, cfg)
        try:
            validate_contract_against_input(
                state.get("input_contract"), ed["gene_names"], cfg=cfg, tme_dim=ed["X"].shape[1]
            )
        except ValueError as exc:
            raise SystemExit(f"Input contract validation failed for {label}: {exc}")
        emb = extract_embeddings(model, eb["loaders"]["test"], device)
        ds = eb["loaders"]["test"].dataset
        valid = ds.obs["exhaustion_label"] >= 0
        X = ds.X.numpy()[valid]
        pc = pca.transform(X)
        zc = encode_cell_encoder(model, X, device)
        feats = {"Tex-JEPA z": emb["z"], "Tex-JEPA z_cell": zc, "PCA50 raw": pc}
        results[label] = {}
        for name, Z in feats.items():
            prob = base_probes[name].predict_proba(Z)[:, 1]
            results[label][name] = metrics(emb["label"], prob, emb["score"])
            print(f"{label:10s} {name:16s} AUROC={results[label][name]['auroc']:.4f} "
                  f"BA={results[label][name]['balanced_accuracy']:.4f} "
                  f"rho={results[label][name].get('spearman_score', float('nan')):.4f}", flush=True)

    results["_metadata"] = collect_run_metadata(cfg, extra={
        "script": "scripts/eval_transfer_probe.py",
        "protocol": "frozen_probe_transfer",
        "evaluation_protocol": "frozen_probe_transfer",
        "probe_training_data": str(args.train_h5ad),
        "eval_data_sources": {spec.split("=", 1)[0]: spec.split("=", 1)[1] for spec in args.eval},
        "target_labels_used_for_probe": "TMEAtlas train labels only (fit once; no refitting on evaluation cohorts)",
        "target_labels_used_on_eval_cohorts_for_probe_fitting": False,
        "input_contract_status": tr_contract_status.get("status"),
        "note": "train_fit rows are in-sample reference only; fixed-threshold BA at 0.5 is uncalibrated across cohorts.",
    })
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)
    print(f"WROTE {args.out}", flush=True)


if __name__ == "__main__":
    main()
