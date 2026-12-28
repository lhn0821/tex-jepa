"""Config validation, CLI, and seed-reproducible CPU training tests."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from texjepa.cli import main as cli_main
from texjepa.config import ConfigError, config_hash, load_config, validate_config
from texjepa.data.constants import EXHAUSTION_MARKER_GENES
from texjepa.data.dataset import exclude_label_genes
from texjepa.data.synthetic import generate_demo_data
from texjepa.evaluate import evaluate_model
from texjepa.models import TexJEPA
from texjepa.train import build_loaders, fit, set_seed

ROOT = Path(__file__).resolve().parent.parent


def _tiny_cfg():
    return {
        "seed": 42,
        "data": {
            "demo": True, "h5ad_path": None, "npz_path": None,
            "n_patients": 14, "n_cells_per_patient": 20, "n_genes": 100,
            "target_cell_type": "CD8_T",
            "tme_cell_types": ["CD4_T", "Treg", "NK", "Macrophage", "Monocyte", "DC", "B", "CAF", "Endothelial", "Tumor"],
            "split_mode": "patient", "exclude_label_genes": True,
            "hvg_top": 0, "min_genes": 0, "max_pct_mt": 100.0,
            "train_frac": 0.7, "val_frac": 0.15, "test_frac": 0.15,
            "standardize_genes": True, "deterministic_eval": True,
        },
        "model": {"hidden_dim": 24, "latent_dim": 8, "cell_layers": 1, "tme_layers": 1,
                  "predictor_layers": 1, "dropout": 0.0, "ema_decay": 0.99},
        "masking": {"strategy": "pathway", "mask_ratio": 0.4, "n_modules": 8, "module_genes_path": None},
        "loss": {"lambda_var": 0.05, "lambda_cov": 0.01},
        "train": {"epochs": 1, "batch_size": 64, "lr": 0.005, "weight_decay": 1e-4, "grad_clip": 1.0,
                  "precision": "fp32", "device": "cpu", "num_workers": 0, "log_every": 100, "ckpt_dir": None},
        "eval": {"probe_epochs": 10, "n_splits": 2, "n_bootstrap": 10, "bootstrap_seed": 42, "deterministic_eval": True},
    }


def _run_once(seed: int):
    cfg = _tiny_cfg()
    cfg["seed"] = seed
    validate_config(cfg)
    set_seed(seed, deterministic=True)
    data = generate_demo_data(n_patients=14, n_cells_per_patient=20, n_genes=100, seed=42)
    X, genes, _ = exclude_label_genes(data["X"], data["gene_names"], EXHAUSTION_MARKER_GENES)
    data["X"], data["gene_names"] = X, genes
    bundle = build_loaders(data, cfg)
    model = TexJEPA(
        n_genes=X.shape[1], tme_dim=bundle["tme_dim"],
        hidden_dim=cfg["model"]["hidden_dim"], latent_dim=cfg["model"]["latent_dim"],
        cell_layers=1, tme_layers=1, predictor_layers=1, dropout=0.0, ema_decay=0.99,
    )
    history = fit(model, bundle, cfg)
    metrics = evaluate_model(model, bundle, cfg)
    return cfg, model, history, metrics


def test_configs_load_and_hash():
    for rel in (
        "configs/default.json",
        "configs/demo.json",
        "configs/benchmark/tmeatlas_v6_revised.json",
        "configs/benchmark/selected_jepa_random_tme.json",
        "configs/legacy/tmeatlas_v6_reference.json",
    ):
        cfg = load_config(ROOT / rel)
        h = config_hash(cfg)
        assert isinstance(h, str) and len(h) == 64
        assert config_hash(cfg) == h
        cfg2 = json.loads(json.dumps(cfg))
        cfg2["seed"] = 123
        assert config_hash(cfg2) != h


def test_selected_jepa_public_recipe_matches_controlled_study():
    cfg = load_config(ROOT / "configs/benchmark/selected_jepa_random_tme.json")
    assert cfg["model"] == {
        "hidden_dim": 512, "latent_dim": 128, "cell_layers": 3, "tme_layers": 2,
        "predictor_layers": 3, "dropout": 0.2, "ema_decay": 0.99,
    }
    assert cfg["masking"]["strategy"] == "random"
    assert cfg["masking"]["mask_ratio"] == 0.5
    assert cfg["masking"]["module_genes_path"] is None
    assert cfg["loss"] == {"lambda_var": 0.0, "lambda_cov": 0.01}
    assert cfg["train"]["epochs"] == 20 and cfg["train"]["batch_size"] == 512
    assert cfg["train"]["lr"] == pytest.approx(0.0005)
    assert cfg["data"]["preprocessing_protocol"] == "revised"
    assert cfg["data"]["deterministic_eval"] is True
    assert cfg["eval"]["n_bootstrap"] == 1000
    proto = json.loads((ROOT / "configs/benchmark/public_protocol.json").read_text(encoding="utf-8"))
    assert proto["seeds"] == [42, 1, 2, 3, 4]
    assert proto["public_release_candidate"] == "1.0.0rc1"
    assert proto["bootstrap"]["n_boot"] == 1000


def test_config_validation_errors():
    cfg = _tiny_cfg()
    validate_config(cfg)
    bad = json.loads(json.dumps(cfg))
    bad["data"]["train_frac"] = 0.9
    with pytest.raises(ConfigError):
        validate_config(bad)
    bad = json.loads(json.dumps(cfg))
    del bad["model"]
    with pytest.raises(ConfigError):
        validate_config(bad)
    bad = json.loads(json.dumps(cfg))
    bad["masking"]["strategy"] = "unknown"
    with pytest.raises(ConfigError):
        validate_config(bad)
    bad = json.loads(json.dumps(cfg))
    bad["masking"]["strategy"] = "functional_module"
    bad["masking"]["module_genes_path"] = None
    with pytest.raises(ConfigError):
        validate_config(bad)
    bad = json.loads(json.dumps(cfg))
    bad["data"]["h5ad_path"] = None
    bad["data"]["demo"] = False
    with pytest.raises(ConfigError):
        validate_config(bad)


def test_cli_version_info_validate(capsys):
    assert cli_main(["version"]) == 0
    assert "tex-jepa" in capsys.readouterr().out
    assert cli_main(["info"]) == 0
    out = capsys.readouterr().out
    assert "python" in out and "torch" in out
    assert cli_main(["validate-config", str(ROOT / "configs/demo.json"), str(ROOT / "configs/benchmark/tmeatlas_v6_revised.json")]) == 0
    assert "OK" in capsys.readouterr().out
    assert cli_main(["validate-config", "/nonexistent/nope.json"]) == 1


def test_seed_reproducibility_training_and_evaluation():
    cfg1, model1, hist1, met1 = _run_once(42)
    cfg2, model2, hist2, met2 = _run_once(42)
    assert hist1 == hist2
    assert met1["test"] == met2["test"]
    for k in model1.state_dict():
        assert torch.equal(model1.state_dict()[k], model2.state_dict()[k]), k
    # gene stats fitted on train split only and stored
    assert "gene_mean" in cfg1["data"] and len(cfg1["data"]["gene_mean"]) == 84
    # different seed changes initial weights
    cfg3, model3, hist3, met3 = _run_once(7)
    assert any(not torch.equal(model1.state_dict()[k], model3.state_dict()[k]) for k in model1.state_dict())
    assert cfg3["seed"] == 7


def test_multi_seed_summary_interface():
    from texjepa.evaluation.statistics import summarize_seeds

    per_seed = [{"auroc": 0.70, "auprc": 0.60}, {"auroc": 0.74, "auprc": 0.63}]
    s = summarize_seeds(per_seed)
    assert s["auroc"]["mean"] == pytest.approx(0.72)
    assert s["auroc"]["std"] == pytest.approx(np.std([0.70, 0.74], ddof=1))
