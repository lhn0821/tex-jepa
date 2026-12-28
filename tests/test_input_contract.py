"""Input-contract tests: checkpoint manifest, shuffled-input rejection, legacy warning, stats guard."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import anndata as ad
import pandas as pd
import pytest
import torch

from texjepa.data.constants import EXHAUSTION_MARKER_GENES
from texjepa.data.dataset import exclude_label_genes
from texjepa.data.features import sha256_feature_list
from texjepa.data.synthetic import generate_demo_data
from texjepa.input_contract import CONTRACT_VERSION, validate_contract_against_input

ROOT = Path(__file__).resolve().parent.parent


def _cfg(tmp_path: Path, npz_path: Path, ckpt_dir: Path, standardize: bool = True) -> dict:
    return {
        "seed": 42,
        "data": {
            "demo": True, "h5ad_path": None, "npz_path": str(npz_path),
            "n_patients": 14, "n_cells_per_patient": 25, "n_genes": 100,
            "target_cell_type": "CD8_T",
            "tme_cell_types": ["CD4_T", "Treg", "NK", "Macrophage", "Monocyte", "DC", "B", "CAF", "Endothelial", "Tumor"],
            "split_mode": "patient", "exclude_label_genes": True,
            "hvg_top": 0, "min_genes": 0, "max_pct_mt": 100.0,
            "train_frac": 0.7, "val_frac": 0.15, "test_frac": 0.15,
            "standardize_genes": standardize, "deterministic_eval": True,
        },
        "model": {"hidden_dim": 24, "latent_dim": 8, "cell_layers": 1, "tme_layers": 1,
                  "predictor_layers": 1, "dropout": 0.0, "ema_decay": 0.99},
        "masking": {"strategy": "pathway", "mask_ratio": 0.4, "n_modules": 8, "module_genes_path": None},
        "loss": {"lambda_var": 0.05, "lambda_cov": 0.01},
        "train": {"epochs": 1, "batch_size": 64, "lr": 0.005, "weight_decay": 1e-4, "grad_clip": 1.0,
                  "precision": "fp32", "device": "cpu", "num_workers": 0, "log_every": 100,
                  "ckpt_dir": str(ckpt_dir)},
        "eval": {"probe_epochs": 10, "n_splits": 2, "n_bootstrap": 10, "bootstrap_seed": 42,
                 "deterministic_eval": True},
    }


def _train_checkpoint(tmp_path: Path, standardize: bool = True):
    cfg = _cfg(tmp_path, tmp_path / "demo.npz", tmp_path / "ckpts", standardize=standardize)
    cfg_path = tmp_path / "cfg.json"
    cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    r = subprocess.run([sys.executable, "scripts/make_demo_data.py", "--config", str(cfg_path), "--out", str(tmp_path / "demo.npz")],
                       cwd=str(ROOT), capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr[-1500:]
    r = subprocess.run([sys.executable, "scripts/train.py", "--config", str(cfg_path), "--tag", "ct", "--seed", "42"],
                       cwd=str(ROOT), capture_output=True, text=True, timeout=180)
    assert r.returncode == 0, r.stderr[-2000:]
    return cfg, cfg_path, tmp_path / "ckpts" / "texjepa_ct.pt"


def _make_eval_cfg(tmp_path: Path, cfg: dict, h5ad_path: Path, out_cfg_path: Path, **model_overrides) -> Path:
    ecfg = json.loads(json.dumps(cfg))
    ecfg["data"].update({
        "demo": False, "h5ad_path": str(h5ad_path), "split_mode": "none",
        "exclude_label_genes": False, "min_genes": 0, "max_pct_mt": 100.0, "hvg_top": 0,
        "standardize_genes": True,
    })
    ecfg["model"].update(model_overrides)
    out_cfg_path.write_text(json.dumps(ecfg, indent=2), encoding="utf-8")
    return out_cfg_path


def _write_h5ad_from_demo(tmp_path: Path, name: str, order: list[str] | None = None, drop_gene: str | None = None):
    demo = generate_demo_data(n_patients=14, n_cells_per_patient=25, n_genes=100, seed=42)
    X, genes, _ = exclude_label_genes(demo["X"], demo["gene_names"], EXHAUSTION_MARKER_GENES)
    obs = demo["obs"]
    df = pd.DataFrame(X, columns=genes)
    if drop_gene is not None:
        df = df.drop(columns=[drop_gene])
    if order is not None:
        df = df[order]
    adata = ad.AnnData(
        X=df.to_numpy(),
        obs=pd.DataFrame({
            "patient_id": obs["patient_id"].astype(str),
            "sample_id": obs["sample_id"].astype(str),
            "cell_type": obs["cell_type"].astype(str),
            "exhaustion_score": obs["exhaustion_score"].astype(float),
            "exhaustion_label": obs["exhaustion_label"].astype(int),
        }),
        var=pd.DataFrame(index=list(df.columns)),
    )
    path = tmp_path / name
    adata.write_h5ad(path)
    return path, genes


def test_checkpoint_contains_input_contract(tmp_path):
    cfg, cfg_path, ckpt = _train_checkpoint(tmp_path)
    state = torch.load(ckpt, map_location="cpu", weights_only=False)
    c = state["input_contract"]
    for k in ("contract_version", "feature_count", "feature_names", "feature_sha256", "preprocessing_protocol",
              "model_version", "model_signature", "standardize_stats_source", "config_hash", "code_version", "data_version"):
        assert k in c, k
    assert c["contract_version"] == CONTRACT_VERSION
    assert c["feature_count"] == 84 and len(c["feature_names"]) == 84
    assert c["feature_sha256"] == sha256_feature_list(c["feature_names"])
    assert c["standardize_stats_source"] == "train_split"
    assert c["preprocessing_protocol"] == "demo_synthetic"
    assert c["code_version"] and c["config_hash"]
    assert c["data_version"]["n_cells"] == 14 * 25
    assert c["model_signature"]["hidden_dim"] == 24 and c["model_signature"]["n_genes"] == 84
    assert state["metadata"]["input_contract"]["feature_sha256"] == c["feature_sha256"]


def test_eval_accepts_matching_input_and_rejects_shuffled_count_duplicate_arch(tmp_path):
    cfg, _, ckpt = _train_checkpoint(tmp_path)
    h5ad, genes = _write_h5ad_from_demo(tmp_path, "ok.h5ad")
    ecfg = _make_eval_cfg(tmp_path, cfg, h5ad, tmp_path / "eval_ok.json")
    out = tmp_path / "out_ok.json"
    r = subprocess.run([sys.executable, "scripts/eval.py", "--config", str(ecfg), "--ckpt", str(ckpt), "--out", str(out)],
                       cwd=str(ROOT), capture_output=True, text=True, timeout=180)
    assert r.returncode == 0, r.stderr[-2000:]
    payload = json.loads(out.read_text())
    assert payload["_metadata"]["input_contract_status"] == "verified"
    # shuffled same-dimension columns must be rejected
    shuffled = list(genes)
    shuffled[0], shuffled[1] = shuffled[1], shuffled[0]
    h_shuf, _ = _write_h5ad_from_demo(tmp_path, "shuf.h5ad", order=shuffled)
    ecfg_s = _make_eval_cfg(tmp_path, cfg, h_shuf, tmp_path / "eval_shuf.json")
    r2 = subprocess.run([sys.executable, "scripts/eval.py", "--config", str(ecfg_s), "--ckpt", str(ckpt), "--out", str(tmp_path / "out_shuf.json")],
                        cwd=str(ROOT), capture_output=True, text=True, timeout=120)
    assert r2.returncode != 0 and "Feature-order mismatch" in (r2.stderr + r2.stdout)
    assert not (tmp_path / "out_shuf.json").exists()
    # count mismatch rejected
    h_drop, _ = _write_h5ad_from_demo(tmp_path, "drop.h5ad", drop_gene=genes[0])
    ecfg_d = _make_eval_cfg(tmp_path, cfg, h_drop, tmp_path / "eval_drop.json")
    r3 = subprocess.run([sys.executable, "scripts/eval.py", "--config", str(ecfg_d), "--ckpt", str(ckpt), "--out", str(tmp_path / "out_drop.json")],
                        cwd=str(ROOT), capture_output=True, text=True, timeout=120)
    assert r3.returncode != 0 and "Feature-count mismatch" in (r3.stderr + r3.stdout)
    # duplicate feature name rejected
    a = ad.read_h5ad(h5ad)
    names = list(map(str, a.var_names))
    names[1] = names[0]
    a.var_names = names
    h_dup = tmp_path / "dup.h5ad"
    a.write_h5ad(h_dup)
    ecfg_dup = _make_eval_cfg(tmp_path, cfg, h_dup, tmp_path / "eval_dup.json")
    r4 = subprocess.run([sys.executable, "scripts/eval.py", "--config", str(ecfg_dup), "--ckpt", str(ckpt), "--out", str(tmp_path / "out_dup.json")],
                        cwd=str(ROOT), capture_output=True, text=True, timeout=120)
    assert r4.returncode != 0 and "duplicate" in (r4.stderr + r4.stdout).lower()
    # config architecture mismatch rejected
    ecfg_arch = _make_eval_cfg(tmp_path, cfg, h5ad, tmp_path / "eval_arch.json", hidden_dim=32)
    r5 = subprocess.run([sys.executable, "scripts/eval.py", "--config", str(ecfg_arch), "--ckpt", str(ckpt), "--out", str(tmp_path / "out_arch.json")],
                        cwd=str(ROOT), capture_output=True, text=True, timeout=120)
    assert r5.returncode != 0 and "Model architecture mismatch" in (r5.stderr + r5.stdout)


def test_legacy_checkpoint_warns_and_marks_unverified(tmp_path):
    cfg, _, ckpt = _train_checkpoint(tmp_path)
    state = torch.load(ckpt, map_location="cpu", weights_only=False)
    state.pop("input_contract", None)
    legacy = tmp_path / "legacy.pt"
    torch.save(state, legacy)
    h5ad, _ = _write_h5ad_from_demo(tmp_path, "ok.h5ad")
    ecfg = _make_eval_cfg(tmp_path, cfg, h5ad, tmp_path / "eval_legacy.json")
    out = tmp_path / "out_legacy.json"
    r = subprocess.run([sys.executable, "scripts/eval.py", "--config", str(ecfg), "--ckpt", str(legacy), "--out", str(out)],
                       cwd=str(ROOT), capture_output=True, text=True, timeout=180)
    assert r.returncode == 0, r.stderr[-2000:]
    text = r.stdout + r.stderr
    assert "LEGACY CHECKPOINT" in text and "feature names/order cannot be verified" in text
    payload = json.loads(out.read_text())
    assert payload["_metadata"]["input_contract_status"] == "legacy_unverified"


def test_eval_refuses_missing_training_stats_for_split_none(tmp_path):
    cfg, _, ckpt = _train_checkpoint(tmp_path, standardize=False)
    h5ad, _ = _write_h5ad_from_demo(tmp_path, "ok.h5ad")
    ecfg = _make_eval_cfg(tmp_path, cfg, h5ad, tmp_path / "eval_nostats.json")
    r = subprocess.run([sys.executable, "scripts/eval.py", "--config", str(ecfg), "--ckpt", str(ckpt), "--out", str(tmp_path / "out_nostats.json")],
                       cwd=str(ROOT), capture_output=True, text=True, timeout=120)
    assert r.returncode != 0 and "no training gene_mean/gene_std" in (r.stderr + r.stdout)


def test_validate_contract_unit_errors():
    from texjepa.data.features import build_feature_manifest

    feats = ["A", "B", "C"]
    m = build_feature_manifest(feats)
    contract = {
        "contract_version": CONTRACT_VERSION, "feature_count": 3, "feature_names": feats,
        "feature_sha256": m["sha256"], "feature_duplicates": [],
        "preprocessing_protocol": "x", "model_version": "x", "model_signature": {},
        "standardize_stats_source": "train_split", "config_hash": "x", "code_version": "x", "data_version": {},
    }
    assert validate_contract_against_input(contract, feats)["status"] == "verified"
    with pytest.warns(UserWarning, match="legacy checkpoint"):
        assert validate_contract_against_input(None, feats)["status"] == "legacy_unverified"
    with pytest.raises(ValueError, match="legacy checkpoint"):
        validate_contract_against_input(None, feats, allow_legacy_unverified=False)
    bad = dict(contract)
    bad.pop("feature_sha256")
    with pytest.raises(ValueError, match="Malformed input contract"):
        validate_contract_against_input(bad, feats)
    with pytest.raises(ValueError, match="Feature-order mismatch"):
        validate_contract_against_input(contract, ["A", "C", "B"])
