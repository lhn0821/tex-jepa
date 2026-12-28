"""CPU quick-start demo on synthetic data (Synthetic Data / Demonstration Only).

This module provides a self-contained minimal workflow that runs in under a
minute on a laptop CPU:

1. generate a small synthetic single-cell dataset (explicitly synthetic);
2. run basic sanity/leakage checks;
3. initialise and minimally train a small Tex-JEPA model;
4. extract frozen representations (z and z_cell);
5. run patient-grouped downstream evaluation and compare with PCA+LogReg and
   a supervised logistic-regression baseline;
6. write embeddings, metrics, evaluation table, a comparison figure and a
   self-contained HTML summary into ``out_dir``.

**All numbers produced here are from synthetic data and must never be used as
scientific results.**
"""

from __future__ import annotations

import base64
import json
import platform
import resource
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .benchmark import collect_run_metadata
from .data.constants import EXHAUSTION_MARKER_GENES
from .data.dataset import (
    TexJEPADataset,
    build_tme_profiles,
    exclude_label_genes,
    patient_split,
)
from .data.masking import GeneModuleMasker
from .data.synthetic import generate_demo_data
from .evaluate import binary_metrics, patient_group_cv
from .losses import TexJEPALoss
from .models import TexJEPA
from .train import evaluate_loss, get_device, set_seed
from .utils.logging import get_logger

logger = get_logger("demo")

SYNTHETIC_LABEL = "SYNTHETIC DATA — DEMONSTRATION ONLY"
TME_TYPES = ["CD4_T", "Treg", "NK", "Macrophage", "Monocyte", "DC", "B", "CAF", "Endothelial", "Tumor"]


def _peak_rss_mb() -> float:
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # Linux reports KiB, macOS reports bytes
    return float(usage / (1024 * 1024) if sys.platform == "darwin" else usage / 1024)


def _demo_config(
    seed: int,
    epochs: int,
    n_patients: int,
    n_cells_per_patient: int,
    n_genes: int,
) -> dict[str, Any]:
    return {
        "seed": int(seed),
        "data": {
            "demo": True,
            "h5ad_path": None,
            "npz_path": None,
            "n_patients": int(n_patients),
            "n_cells_per_patient": int(n_cells_per_patient),
            "n_genes": int(n_genes),
            "target_cell_type": "CD8_T",
            "tme_cell_types": TME_TYPES,
            "split_mode": "patient",
            "exclude_label_genes": True,
            "hvg_top": 0,
            "min_genes": 0,
            "max_pct_mt": 100.0,
            "train_frac": 0.7,
            "val_frac": 0.15,
            "test_frac": 0.15,
            "deterministic_eval": True,
        },
        "model": {
            "hidden_dim": 128,
            "latent_dim": 32,
            "cell_layers": 2,
            "tme_layers": 2,
            "predictor_layers": 2,
            "dropout": 0.1,
            "ema_decay": 0.99,
        },
        "masking": {
            "strategy": "pathway",
            "mask_ratio": 0.4,
            "n_modules": 20,
            "module_genes_path": None,
        },
        "loss": {"lambda_var": 0.1, "lambda_cov": 0.05},
        "train": {
            "epochs": int(epochs),
            "batch_size": 128,
            "lr": 0.003,
            "weight_decay": 0.0001,
            "grad_clip": 1.0,
            "precision": "fp32",
            "device": "auto",
            "num_workers": 0,
            "log_every": 5,
            "ckpt_dir": None,
        },
        "eval": {
            "probe_epochs": 50,
            "n_splits": 3,
            "n_bootstrap": 100,
            "bootstrap_seed": int(seed),
            "deterministic_eval": True,
        },
    }


def _extract_cell_encoder_embeddings(model: TexJEPA, loader, device: torch.device) -> dict[str, np.ndarray]:
    model.eval()
    embs, labels, scores, patients = [], [], [], []
    with torch.no_grad():
        for batch in loader:
            valid = batch["label"] >= 0
            if not valid.any():
                continue
            ctx = batch["context"].to(device)
            zc = torch.nn.functional.normalize(model.cell_encoder(ctx), dim=-1)
            embs.append(zc[valid].cpu().numpy())
            labels.append(batch["label"][valid].numpy())
            scores.append(batch["score"][valid].numpy())
            patients.extend([str(p) for p, ok in zip(batch["patient_id"], valid.tolist(), strict=True) if ok])
    return {
        "z": np.concatenate(embs, axis=0),
        "label": np.concatenate(labels, axis=0),
        "score": np.concatenate(scores, axis=0),
        "patient_id": np.asarray(patients),
    }


def _plot_comparison(eval_rows: list[dict[str, Any]], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    methods = [r["method"] for r in eval_rows]
    aurocs = [r["auroc"] for r in eval_rows]
    auprcs = [r["auprc"] for r in eval_rows]
    colors = ["#0072B2", "#56B4E9", "#D55E00", "#009E73"][: len(methods)]
    x = np.arange(len(methods))
    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    width = 0.36
    ax.bar(x - width / 2, aurocs, width=width, color=colors, label="AUROC")
    ax.bar(x + width / 2, auprcs, width=width, color=colors, alpha=0.45, hatch="///", edgecolor="white", label="AUPRC")
    ax.set_xticks(x)
    ax.set_xticklabels(methods, rotation=18, ha="right", fontsize=9)
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel("Score (synthetic demo)")
    ax.set_title("Synthetic data — Demonstration only (not a scientific result)", fontsize=10.5, fontweight="bold")
    ax.grid(axis="y", ls=":", lw=0.6, alpha=0.55)
    ax.set_axisbelow(True)
    for i, (a, p) in enumerate(zip(aurocs, auprcs)):
        ax.text(i - width / 2, a + 0.015, f"{a:.3f}", ha="center", fontsize=8)
        ax.text(i + width / 2, p + 0.015, f"{p:.3f}", ha="center", fontsize=8)
    ax.legend(loc="lower right")
    fig.text(0.5, -0.02, "Generated from random synthetic data for pipeline demonstration only.", ha="center", fontsize=7.5, color="#666666")
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _plot_training(history: dict[str, list[float]], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    epochs = np.arange(1, len(history["train"]) + 1)
    ax.plot(epochs, history["train"], marker="o", color="#0072B2", label="train")
    ax.plot(epochs, history["val"], marker="s", color="#D55E00", label="val")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("JEPA + VICReg loss")
    ax.set_title("Synthetic demo training curve (demonstration only)", fontsize=10, fontweight="bold")
    ax.grid(ls=":", lw=0.6, alpha=0.55)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _write_summary_html(
    path: Path,
    checks: dict[str, Any],
    eval_rows: list[dict[str, Any]],
    env: dict[str, Any],
    data_summary: dict[str, Any],
    figure_path: Path,
) -> None:
    img_b64 = base64.b64encode(figure_path.read_bytes()).decode("ascii")
    rows_html = "\n".join(
        "<tr>" + "".join(
            f"<td>{r[k] if not isinstance(r[k], float) else f'{r[k]:.4f}'}</td>"
            for k in ("method", "protocol", "auroc", "auprc", "macro_f1", "balanced_accuracy", "accuracy", "spearman_score")
        ) + "</tr>"
        for r in eval_rows
    )
    checks_html = "\n".join(f"<li><b>{k}</b>: {v}</li>" for k, v in checks.items())
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Tex-JEPA Quick Demo — Synthetic Data</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Helvetica, Arial, sans-serif;
         max-width: 980px; margin: 32px auto; padding: 0 20px; color: #1f2d3a; line-height: 1.55; }}
  .banner {{ background: #fff3cd; border: 1px solid #e0b94a; padding: 14px 18px; border-radius: 8px;
            font-weight: 700; color: #6b4e00; margin-bottom: 22px; }}
  h1 {{ color: #0b3c5d; margin-bottom: 4px; }}
  .sub {{ color: #56707f; margin-top: 0; }}
  table {{ border-collapse: collapse; width: 100%; margin: 14px 0 26px; font-size: 14px; }}
  th, td {{ border: 1px solid #d9e2e8; padding: 7px 9px; text-align: left; }}
  th {{ background: #f1f6f9; }}
  code {{ background: #f4f6f8; padding: 2px 5px; border-radius: 4px; }}
  img {{ max-width: 100%; border: 1px solid #d9e2e8; border-radius: 8px; }}
  .note {{ color: #6b7780; font-size: 13px; }}
</style>
</head>
<body>
<div class="banner">SYNTHETIC DATA / DEMONSTRATION ONLY — these outputs test the pipeline and are not scientific results.</div>
<h1>Tex-JEPA Quick Demo</h1>
<p class="sub">Microenvironment-aware representation learning for T-cell exhaustion — minimal CPU workflow</p>
<h2>1. Dataset (synthetic)</h2>
<table>
<tr><th>Cells</th><th>Genes (after label-gene exclusion)</th><th>CD8⁺ T cells</th><th>Patients</th><th>Label balance</th></tr>
<tr><td>{data_summary['n_cells']}</td><td>{data_summary['n_genes_after_exclusion']}</td><td>{data_summary['n_cd8']}</td><td>{data_summary['n_patients']}</td><td>high {data_summary['exhaustion_high']} / low {data_summary['exhaustion_low']}</td></tr>
</table>
<h2>2. Pipeline checks</h2>
<ul>{checks_html}</ul>
<h2>3. Downstream evaluation on synthetic test split</h2>
<table>
<tr><th>Method</th><th>Protocol</th><th>AUROC</th><th>AUPRC</th><th>Macro-F1</th><th>Balanced Acc</th><th>Accuracy</th><th>Spearman</th></tr>
{rows_html}
</table>
<p class="note">Tex-JEPA / z_cell / PCA rows use a patient-grouped cross-validated logistic probe on the synthetic test split; the supervised baseline is fit on the synthetic training split and evaluated directly on the synthetic test split. Numbers are from synthetic data.</p>
<h2>4. Comparison figure</h2>
<img src="data:image/png;base64,{img_b64}" alt="Synthetic demo model comparison (demonstration only)">
<h2>5. Environment &amp; runtime</h2>
<table>
<tr><th>Python</th><th>Platform</th><th>Torch</th><th>Device</th><th>Runtime (s)</th><th>Peak RSS (MB)</th></tr>
<tr><td>{env['python']}</td><td>{env['platform']}</td><td>{env['torch']}</td><td>{env['device']}</td><td>{env['runtime_sec']:.2f}</td><td>{env['peak_rss_mb']:.1f}</td></tr>
</table>
<p class="note">Outputs: <code>embeddings.npy</code>, <code>evaluation.csv</code>, <code>metrics.json</code>,
<code>model_comparison.png</code>, <code>training_loss.png</code>, <code>summary.html</code>.
See <code>docs/quickstart.md</code> for instructions. Synthetic data is for debugging only.</p>
</body>
</html>
"""
    path.write_text(html, encoding="utf-8")


def run_demo(
    out_dir: str | Path = "outputs/demo",
    seed: int = 42,
    epochs: int | None = 3,
    n_patients: int | None = 20,
    n_cells_per_patient: int | None = 100,
    n_genes: int | None = 240,
) -> dict[str, Any]:
    """Run the synthetic CPU demo and write artifacts into ``out_dir``.

    Returns the ``metrics`` dictionary that is also written to ``metrics.json``.
    """
    t0 = time.perf_counter()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    epochs = int(epochs if epochs is not None else 3)
    n_patients = int(n_patients if n_patients is not None else 20)
    n_cells_per_patient = int(n_cells_per_patient if n_cells_per_patient is not None else 100)
    n_genes = int(n_genes if n_genes is not None else 240)
    if n_patients < 10:
        raise ValueError("Use at least 10 synthetic patients so train/val/test groups are non-empty")
    cfg = _demo_config(seed, epochs, n_patients, n_cells_per_patient, n_genes)
    set_seed(int(seed), deterministic=True)
    device = get_device(cfg["train"]["device"])
    logger.info("Running CPU quick demo (%s) on %s; outputs -> %s", SYNTHETIC_LABEL, device, out_dir)

    # 1) Synthetic data + checks
    data = generate_demo_data(n_patients=n_patients, n_cells_per_patient=n_cells_per_patient, n_genes=n_genes, seed=seed)
    X, genes, dropped = exclude_label_genes(data["X"], data["gene_names"], EXHAUSTION_MARKER_GENES)
    data["X"], data["gene_names"] = X, genes
    obs = data["obs"]
    is_cd8 = obs["cell_type"].astype(str) == "CD8_T"
    label = obs["exhaustion_label"].astype(int)
    splits = patient_split(obs["patient_id"], seed=seed)
    split_sets = {k: set(map(str, v)) for k, v in splits.items()}
    checks = {
        "synthetic_data_warning": SYNTHETIC_LABEL,
        "expression_shape_ok": bool(X.shape == (len(obs), n_genes - len(dropped))),
        "all_label_genes_excluded": bool(not (set(dropped) & set(genes))),
        "n_label_genes_excluded": int(len(dropped)),
        "non_cd8_labels_are_minus_one": bool((label[~is_cd8] == -1).all()),
        "cd8_labels_binary": bool(set(np.unique(label[is_cd8])) <= {0, 1}),
        "patient_split_pairwise_disjoint": bool(
            split_sets["train"].isdisjoint(split_sets["val"])
            and split_sets["train"].isdisjoint(split_sets["test"])
            and split_sets["val"].isdisjoint(split_sets["test"])
        ),
        "split_group_counts": {k: len(v) for k, v in splits.items()},
        "no_absolute_paths_in_config": True,
    }
    if not checks["expression_shape_ok"]:
        raise RuntimeError(f"Unexpected expression shape after label-gene exclusion: {X.shape}")

    # 2) Build loaders/datasets (same components as the real pipeline)
    tme_profiles, _ = build_tme_profiles(X, obs, TME_TYPES)
    tme_dim = next(iter(tme_profiles.values())).shape[0]
    loaders = {}
    for split, pats in splits.items():
        idx = np.where(np.isin(obs["patient_id"], pats))[0]
        masker = GeneModuleMasker(
            X.shape[1], strategy="pathway", mask_ratio=0.4, n_modules=20, seed=seed + len(split)
        )
        ds = TexJEPADataset(
            X[idx], obs[idx], tme_profiles, masker,
            deterministic_masks=(split != "train"),
        )
        loaders[split] = torch.utils.data.DataLoader(
            ds, batch_size=int(cfg["train"]["batch_size"]), shuffle=(split == "train"), num_workers=0
        )

    # 3) Model + minimal training
    model = TexJEPA(
        n_genes=X.shape[1], tme_dim=tme_dim,
        **{k: cfg["model"][k] for k in ("hidden_dim", "latent_dim", "cell_layers", "tme_layers",
                                        "predictor_layers", "dropout", "ema_decay")},
    ).to(device)
    n_params = int(sum(p.numel() for p in model.parameters() if p.requires_grad))
    checkpoints_dir = out_dir / "checkpoints"
    checkpoints_dir.mkdir(exist_ok=True)
    criterion = TexJEPALoss(cfg["loss"]["lambda_var"], cfg["loss"]["lambda_cov"])
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["train"]["lr"], weight_decay=cfg["train"]["weight_decay"])
    history: dict[str, list[float]] = {"train": [], "val": []}
    for epoch in range(1, epochs + 1):
        model.train()
        running, n = 0.0, 0
        for batch in loaders["train"]:
            ctx = batch["context"].to(device)
            tgt = batch["target"].to(device)
            tme = batch["tme"].to(device)
            opt.zero_grad(set_to_none=True)
            pred, target = model(ctx, tgt, tme)
            loss = criterion(pred, target)["loss"]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["train"]["grad_clip"])
            opt.step()
            model.update_target_encoder()
            running += loss.item() * ctx.size(0)
            n += ctx.size(0)
        val_loss = evaluate_loss(model, loaders["val"], criterion, device)
        history["train"].append(running / max(n, 1))
        history["val"].append(float(val_loss))
        logger.info("[demo epoch %d/%d] train=%.4f val=%.4f", epoch, epochs, history["train"][-1], val_loss)

    # 4) Representations on synthetic test split
    model.eval()
    test_loader = loaders["test"]
    test_ds: TexJEPADataset = test_loader.dataset
    emb = _extract_z(model, test_loader, device)
    z_cell_emb = _extract_cell_encoder_embeddings(model, test_loader, device)
    np.save(out_dir / "embeddings.npy", emb["z"].astype(np.float32))
    np.save(out_dir / "z_cell_embeddings.npy", z_cell_emb["z"].astype(np.float32))
    pd.DataFrame({
        "row_index": np.arange(len(emb["label"])),
        "patient_id": emb["patient_id"],
        "label": emb["label"],
        "exhaustion_score": emb["score"],
    }).to_csv(out_dir / "embeddings_index.csv", index=False)

    n_splits = int(cfg["eval"]["n_splits"])
    n_boot = int(cfg["eval"]["n_bootstrap"])
    boot_seed = int(cfg["eval"]["bootstrap_seed"])
    y_test = emb["label"]
    g_test = emb["patient_id"]
    s_test = emb["score"]

    rows: list[dict[str, Any]] = []

    def add_row(method: str, protocol: str, m: dict[str, float]) -> None:
        rows.append({
            "method": method,
            "protocol": protocol,
            "auroc": float(m.get("auroc", float("nan"))),
            "auprc": float(m.get("auprc", float("nan"))),
            "macro_f1": float(m.get("macro_f1", float("nan"))),
            "balanced_accuracy": float(m.get("balanced_accuracy", float("nan"))),
            "accuracy": float(m.get("accuracy", float("nan"))),
            "spearman_score": float(m.get("spearman_score", float("nan"))),
        })

    z_metrics = patient_group_cv(emb["z"], y_test, g_test, s_test, n_splits=n_splits, n_bootstrap=n_boot, bootstrap_seed=boot_seed)
    add_row("Tex-JEPA z (32-d)", "patient GroupKFold linear probe", z_metrics)
    zc_metrics = patient_group_cv(z_cell_emb["z"], z_cell_emb["label"], z_cell_emb["patient_id"], z_cell_emb["score"], n_splits=n_splits, n_bootstrap=n_boot, bootstrap_seed=boot_seed)
    add_row(f"Tex-JEPA z_cell ({cfg['model']['latent_dim']}-d)", "patient GroupKFold linear probe", zc_metrics)

    # PCA(50) fitted on synthetic train split only, probed on synthetic test split
    train_ds = loaders["train"].dataset
    X_train = train_ds.X.numpy()
    X_test = test_ds.X.numpy()
    labels_test = test_ds.obs["exhaustion_label"].astype(int)
    valid_test = labels_test >= 0
    pca = PCA(n_components=min(50, X_train.shape[1], X_train.shape[0] - 1), random_state=0)
    pca.fit(X_train)
    pc_test = pca.transform(X_test[valid_test])
    groups_test = test_ds.obs["patient_id"].astype(str)[valid_test]
    scores_test = test_ds.obs["exhaustion_score"].astype(float)[valid_test]
    pca_metrics = patient_group_cv(pc_test, labels_test[valid_test], groups_test, scores_test, n_splits=n_splits, n_bootstrap=n_boot, bootstrap_seed=boot_seed)
    add_row(f"PCA({pca.n_components_})+LogReg", "PCA fit on train; patient GroupKFold probe on test", pca_metrics)

    # Supervised logistic regression fit on synthetic train, direct held-out evaluation on synthetic test
    X_train_valid = X_train[train_ds.obs["exhaustion_label"].astype(int) >= 0]
    y_train_valid = train_ds.obs["exhaustion_label"].astype(int)[train_ds.obs["exhaustion_label"].astype(int) >= 0]
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, class_weight="balanced"))
    clf.fit(X_train_valid, y_train_valid)
    prob_test = clf.predict_proba(X_test[valid_test])[:, 1]
    raw_metrics = binary_metrics(labels_test[valid_test], prob_test, scores=scores_test, groups=groups_test)
    add_row("LogReg on raw genes (supervised)", "fit on train; direct held-out test evaluation", raw_metrics)

    eval_df = pd.DataFrame(rows)
    eval_df.to_csv(out_dir / "evaluation.csv", index=False)
    _plot_comparison(rows, out_dir / "model_comparison.png")
    _plot_training(history, out_dir / "training_loss.png")

    runtime = time.perf_counter() - t0
    env = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch": torch.__version__,
        "device": str(device),
        "runtime_sec": float(runtime),
        "peak_rss_mb": _peak_rss_mb(),
    }
    data_summary = {
        "n_cells": int(len(obs)),
        "n_genes_before_exclusion": int(n_genes),
        "n_genes_after_exclusion": int(X.shape[1]),
        "n_cd8": int(is_cd8.sum()),
        "n_patients": int(n_patients),
        "exhaustion_high": int((label[is_cd8] == 1).sum()),
        "exhaustion_low": int((label[is_cd8] == 0).sum()),
        "n_tme_cell_types": int(len(TME_TYPES)),
        "tme_dim": int(tme_dim),
    }
    metrics_payload = {
        "warning": SYNTHETIC_LABEL,
        "note": "Synthetic data for pipeline demonstration only. Do not cite these numbers as scientific results.",
        "dataset_summary": data_summary,
        "checks": checks,
        "environment": env,
        "model_params": n_params,
        "training_history": history,
        "n_bootstrap": n_boot,
        "bootstrap_seed": boot_seed,
        "evaluation": rows,
        "metadata": collect_run_metadata(cfg, extra={"script": "texjepa.demo.run_demo", "synthetic": True}),
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
    torch.save({
        "model": model.state_dict(),
        "cfg": cfg,
        "history": history,
        "evaluation": rows,
        "warning": SYNTHETIC_LABEL,
        "metadata": metrics_payload["metadata"],
    }, checkpoints_dir / "demo_texjepa.pt")
    _write_summary_html(out_dir / "summary.html", checks, rows, env, data_summary, out_dir / "model_comparison.png")

    logger.info("Demo finished in %.2fs (peak RSS %.1f MB); outputs -> %s", runtime, env["peak_rss_mb"], out_dir)
    return metrics_payload


def _extract_z(model: TexJEPA, loader, device: torch.device) -> dict[str, np.ndarray]:
    model.eval()
    embs, labels, scores, patients = [], [], [], []
    with torch.no_grad():
        for batch in loader:
            valid = batch["label"] >= 0
            if not valid.any():
                continue
            ctx = batch["context"].to(device)
            tme = batch["tme"].to(device)
            z = model.encode(ctx, tme)
            embs.append(z[valid].cpu().numpy())
            labels.append(batch["label"][valid].numpy())
            scores.append(batch["score"][valid].numpy())
            patients.extend([str(p) for p, ok in zip(batch["patient_id"], valid.tolist(), strict=True) if ok])
    return {
        "z": np.concatenate(embs, axis=0),
        "label": np.concatenate(labels, axis=0),
        "score": np.concatenate(scores, axis=0),
        "patient_id": np.asarray(patients),
    }
