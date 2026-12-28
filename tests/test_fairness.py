"""Controlled-evaluation options, masking fairness and public benchmark invariants."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from texjepa.data.constants import EXHAUSTION_MARKER_GENES
from texjepa.data.dataset import exclude_label_genes
from texjepa.data.synthetic import generate_demo_data
from texjepa.evaluate import extract_embeddings
from texjepa.models import TexJEPA
from texjepa.train import build_loaders

ROOT = Path(__file__).resolve().parent.parent


def _mini_cfg(module_path: str | None = None):
    return {
        "seed": 42,
        "data": {
            "demo": True, "h5ad_path": None, "npz_path": None,
            "n_patients": 12, "n_cells_per_patient": 20, "n_genes": 100,
            "target_cell_type": "CD8_T",
            "tme_cell_types": ["CD4_T", "Treg", "NK", "Macrophage", "Monocyte", "DC", "B", "CAF", "Endothelial", "Tumor"],
            "split_mode": "patient", "exclude_label_genes": True, "hvg_top": 0,
            "min_genes": 0, "max_pct_mt": 100.0, "train_frac": 0.7, "val_frac": 0.15,
            "test_frac": 0.15, "deterministic_eval": True,
        },
        "model": {"hidden_dim": 24, "latent_dim": 8, "cell_layers": 1, "tme_layers": 1,
                  "predictor_layers": 1, "dropout": 0.0, "ema_decay": 0.99},
        "masking": {"strategy": "functional_module" if module_path else "pathway", "mask_ratio": 0.5,
                    "n_modules": 8, "module_genes_path": module_path},
        "loss": {"lambda_var": 0.05, "lambda_cov": 0.01},
        "train": {"epochs": 1, "batch_size": 64, "lr": 0.003, "weight_decay": 1e-4, "grad_clip": 1.0,
                  "precision": "fp32", "device": "cpu", "num_workers": 0, "log_every": 100, "ckpt_dir": None},
        "eval": {"n_splits": 2, "n_bootstrap": 0, "bootstrap_seed": 42, "deterministic_eval": True},
    }


def test_eval_input_mode_full_uses_unmasked_x_and_rejects_unknown(tmp_path):
    raw = generate_demo_data(n_patients=12, n_cells_per_patient=20, n_genes=100, seed=42)
    X, genes, _ = exclude_label_genes(raw["X"], raw["gene_names"], EXHAUSTION_MARKER_GENES)
    data = {"X": X, "obs": raw["obs"], "gene_names": genes}
    cfg = _mini_cfg()
    bundle = build_loaders(data, cfg)
    torch.manual_seed(0)
    model = TexJEPA(n_genes=X.shape[1], tme_dim=bundle["tme_dim"], hidden_dim=24, latent_dim=8,
                    cell_layers=1, tme_layers=1, predictor_layers=1, dropout=0.0)
    loader = bundle["loaders"]["test"]
    emb_full = extract_embeddings(model, loader, torch.device("cpu"), eval_input_mode="full")
    ds = loader.dataset
    # manually compute expected embeddings from full x (same order, valid labels only)
    Xtest = ds.X.numpy()
    labels = ds.obs["exhaustion_label"].astype(int)
    valid = labels >= 0
    # tme cache in ds order
    tme = ds._tme_cache.numpy()
    with torch.no_grad():
        z_manual = model.encode(torch.from_numpy(Xtest[valid]).float(), torch.from_numpy(tme[valid]).float()).numpy()
    assert emb_full["z"].shape == z_manual.shape
    assert np.allclose(emb_full["z"], z_manual, atol=1e-5)
    # masked dataset mode differs from full input (context is 50% masked)
    emb_masked = extract_embeddings(model, loader, torch.device("cpu"), eval_input_mode="dataset")
    assert emb_masked["z"].shape == emb_full["z"].shape
    assert not np.allclose(emb_masked["z"], emb_full["z"])
    with pytest.raises(ValueError, match="eval_input_mode"):
        extract_embeddings(model, loader, torch.device("cpu"), eval_input_mode="bogus")


def test_eval_masking_strategy_override_for_non_train_splits(tmp_path):
    raw = generate_demo_data(n_patients=12, n_cells_per_patient=20, n_genes=100, seed=42)
    X, genes, _ = exclude_label_genes(raw["X"], raw["gene_names"], EXHAUSTION_MARKER_GENES)
    mod_path = tmp_path / "modules.json"
    n = X.shape[1]
    mod_path.write_text(json.dumps([list(range(i, min(i + 10, n))) for i in range(0, n, 10)]), encoding="utf-8")
    cfg = _mini_cfg(str(mod_path))
    cfg["eval"]["eval_masking_strategy"] = "random"
    cfg["eval"]["eval_mask_seed"] = 777
    bundle = build_loaders({"X": X, "obs": raw["obs"], "gene_names": genes}, cfg)
    assert bundle["loaders"]["train"].dataset.masker.strategy == "functional_module"
    assert bundle["loaders"]["test"].dataset.masker.strategy == "random"
    # deterministic per-cell mask with explicit seed base 777 + len('test') = 781
    assert bundle["loaders"]["test"].dataset.masker.seed == 777 + len("test")
    assert bundle["loaders"]["test"].dataset.deterministic_masks is True


def test_public_fair_benchmark_invariants():
    comp = pd.read_csv(ROOT / "benchmarks" / "results" / "model_comparison.csv")
    required = {"method_key", "method", "protocol", "rc4_auroc_mean", "auprc_mean", "n_seeds",
                "delta_vs_fair_pca", "ci_low", "ci_high", "evidence_level", "cohort_status"}
    assert required <= set(comp.columns)
    fair = comp[comp["method_key"] == "pca_fair"].iloc[0]
    selected = comp[comp["method_key"] == "selected_jepa"].iloc[0]
    assert fair["rc4_auroc_mean"] == pytest.approx(0.830948, abs=1e-6)
    assert fair["n_seeds"] == 1
    assert selected["n_seeds"] == 5
    assert selected["rc4_auroc_mean"] == pytest.approx(0.810851, abs=1e-6)
    assert selected["rc4_auroc_sd"] == pytest.approx(0.003745, abs=1e-6)
    assert selected["delta_vs_fair_pca"] == pytest.approx(-0.020097, abs=1e-6)
    assert selected["ci_high"] < 0, "primary negative finding must not be hidden"
    assert "L0" in str(selected["evidence_level"])
    assert comp["cohort_status"].str.contains("previously inspected").all()
    ev = pd.read_csv(ROOT / "benchmarks" / "results" / "evidence_levels.csv")
    primary = ev[ev["comparison_id"] == "selected_JEPA_vs_fair_PCA_full_input_frozen_train_fit_probe_mean5"].iloc[0]
    assert primary["positive_seeds"] == 0
    assert primary["max_achievable_level"] == 3
    assert str(primary["independent_confirmatory"]).lower() == "false"
