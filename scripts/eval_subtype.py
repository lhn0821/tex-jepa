#!/usr/bin/env python3
"""Evaluate the fine CD8⁺ T-cell subtype labels (atlas `cellType_fine`) with Tex-JEPA v6.

Targets (test split of the subtype-labelled H5AD export):
  * 3-class: Lym T CD8+/GZMK+ vs GZMB+ vs ISG15+
  * binary:  GZMB+ vs GZMK+

Features compared: Tex-JEPA z (128d, predictor output), Tex-JEPA z_cell
(cell-encoder output; latent_dim=128), PCA(50) of raw standardized genes + LogReg. All probes
use patient-grouped GroupKFold.

Usage:
    python scripts/eval_subtype.py --config configs/benchmark/selected_jepa_random_tme.json \
        --ckpt checkpoints_benchmark/texjepa_tmeatlas_v6_s42.pt \
        --sub-root data/tmeatlas_sub \
        --out outputs/subtype_results.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from texjepa.benchmark import collect_run_metadata
from texjepa.config import load_config
from texjepa.data.dataset import load_h5ad
from texjepa.input_contract import validate_contract_against_input
from texjepa.models import TexJEPA
from texjepa.train import build_loaders, get_device, set_seed

SUBTYPES = ["Lym T CD8+/GZMK+", "Lym T CD8+/GZMB+", "Lym T CD8+/ISG15+"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/benchmark/selected_jepa_random_tme.json")
    parser.add_argument("--ckpt", default="checkpoints_benchmark/texjepa_tmeatlas_v6_s42.pt")
    parser.add_argument("--sub-root", default="data/tmeatlas_sub",
                        help="Directory with subtype-labelled train.h5ad / test.h5ad")
    parser.add_argument("--out", default="outputs/subtype_results.json")
    args = parser.parse_args()

    cfg = load_config(args.config)
    ckpt_path = Path(args.ckpt)
    if not ckpt_path.exists():
        raise SystemExit(f"Checkpoint not found: {ckpt_path}")
    st = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if "gene_mean" not in st["cfg"]["data"] or "gene_std" not in st["cfg"]["data"]:
        raise SystemExit("Checkpoint has no training gene_mean/gene_std; cannot evaluate subtype data")
    cfg["data"]["gene_mean"] = st["cfg"]["data"]["gene_mean"]
    cfg["data"]["gene_std"] = st["cfg"]["data"]["gene_std"]
    set_seed(cfg["seed"])
    device = get_device(cfg["train"]["device"])

    def bundle(path: str):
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

    sub_root = Path(args.sub_root)
    test_b, test_d = bundle(str(sub_root / "test.h5ad"))
    train_b, train_d = bundle(str(sub_root / "train.h5ad"))
    for tag, d in (("test", test_d), ("train", train_d)):
        try:
            validate_contract_against_input(
                st.get("input_contract"), d["gene_names"], cfg=cfg, tme_dim=d["X"].shape[1]
            )
        except ValueError as exc:
            raise SystemExit(f"Input contract validation failed for subtype {tag} data: {exc}")
    ds = test_b["loaders"]["test"].dataset
    valid = np.asarray(ds.obs["exhaustion_label"]) >= 0

    sub = np.asarray([str(x) for x in ds.obs["cell_subtype"]])[valid]
    print("CD8 subtype counts (test):", {k: int((sub == k).sum()) for k in SUBTYPES}, flush=True)

    model = TexJEPA(
        n_genes=test_d["X"].shape[1],
        tme_dim=test_b["tme_dim"],
        **{k: cfg["model"][k] for k in ("hidden_dim", "latent_dim", "cell_layers", "tme_layers",
                                        "predictor_layers", "dropout", "ema_decay")},
    ).to(device)
    model.load_state_dict(st["model"])
    model.eval()

    zs, zc = [], []
    with torch.no_grad():
        for batch in test_b["loaders"]["test"]:
            v = batch["label"] >= 0
            if not v.any():
                continue
            ctx, tme = batch["context"].to(device), batch["tme"].to(device)
            zs.append(model.encode(ctx, tme)[v].cpu().numpy())
            zc.append(torch.nn.functional.normalize(model.cell_encoder(ctx), dim=-1)[v].cpu().numpy())
    z = np.concatenate(zs)
    zc = np.concatenate(zc)
    x_raw = ds.X.numpy()[valid]
    groups = np.asarray([str(p) for p in ds.obs["patient_id"]])[valid]

    tr_ds = train_b["loaders"]["train"].dataset
    pca = PCA(n_components=50, random_state=0).fit(tr_ds.X.numpy())
    pc = pca.transform(x_raw)

    keep = np.isin(sub, SUBTYPES)
    y = np.array([SUBTYPES.index(s) for s in sub[keep]])
    g = groups[keep]
    print("3-class cells:", dict(zip(*np.unique(y, return_counts=True))), "groups:", len(np.unique(g)), flush=True)

    def probe3(Z: np.ndarray, y_: np.ndarray, g_: np.ndarray, n_splits: int = 5):
        oof = np.zeros(len(y_))
        for tr, te in GroupKFold(n_splits=min(n_splits, len(np.unique(g_)))).split(Z, y_, g_):
            clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced"))
            clf.fit(Z[tr], y_[tr])
            oof[te] = clf.predict(Z[te])
        cm = confusion_matrix(y_, oof)
        recall = cm.diagonal() / cm.sum(axis=1)
        return balanced_accuracy_score(y_, oof), f1_score(y_, oof, average="macro"), recall

    results = {
        "class_counts": {SUBTYPES[i]: int((y == i).sum()) for i in range(len(SUBTYPES))},
        "three_class": {},
        "binary_gzmb_vs_gzmk": {},
    }
    for name, Z in [("Tex-JEPA z", z[keep]), ("Tex-JEPA z_cell", zc[keep]), ("PCA50 raw", pc[keep])]:
        ba, f1, rec = probe3(Z, y, g)
        results["three_class"][name] = {"balanced_accuracy": float(ba), "macro_f1": float(f1), "recall": rec.round(4).tolist()}
        print(f"{name:18s} BA={ba:.4f} macroF1={f1:.4f} recall={np.round(rec, 3).tolist()}", flush=True)

    bi = np.isin(sub, SUBTYPES[:2])
    yb = (sub[bi] == SUBTYPES[1]).astype(int)
    gb = groups[bi]
    print("\nbinary GZMB+ vs GZMK+:", np.bincount(yb).tolist(), "cells", flush=True)
    for name, Z in [("Tex-JEPA z", z[bi]), ("Tex-JEPA z_cell", zc[bi]), ("PCA50 raw", pc[bi])]:
        oof = np.zeros(len(yb))
        for tr, te in GroupKFold(n_splits=min(5, len(np.unique(gb)))).split(Z, yb, gb):
            clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced"))
            clf.fit(Z[tr], yb[tr])
            oof[te] = clf.predict_proba(Z[te])[:, 1]
        auroc = float(roc_auc_score(yb, oof))
        results["binary_gzmb_vs_gzmk"][name] = {"auroc": auroc}
        print(f"{name:18s} AUROC={auroc:.4f}", flush=True)

    results["_metadata"] = collect_run_metadata(cfg, extra={
        "script": "scripts/eval_subtype.py",
        "protocol": "within_cohort_grouped_cv",
        "evaluation_protocol": "within_cohort_grouped_cv",
        "data_sources": {"test": str(Path(args.sub_root) / "test.h5ad"), "train_for_pca": str(Path(args.sub_root) / "train.h5ad")},
        "target_labels": "atlas cellType_fine CD8 subtypes (independent of 8-gene exhaustion proxy)",
        "probe_uses_target_labels_in_group_cv_folds": True,
        "representation_training_used_target_labels": False,
        "note": "subtype data export script was not archived in v0.3; this evaluation uses archived subtype H5AD files.",
    })
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)
    print(f"WROTE {out}", flush=True)


if __name__ == "__main__":
    main()
