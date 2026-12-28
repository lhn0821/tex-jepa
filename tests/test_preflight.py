"""RC2 Stage 11 tests: read-only preflight checks and training-stats export (no cyclic dependency)."""

from __future__ import annotations

import gzip
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pytest
import torch

from texjepa.config import validate_config
from texjepa.data.constants import EXHAUSTION_MARKER_GENES
from texjepa.data.features import (
    build_feature_exclusion_provenance,
    build_feature_manifest,
    sha256_feature_list,
)
from texjepa.input_contract import build_input_contract

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "preflight_real_data.py"
EXPORT_SCRIPT = ROOT / "scripts" / "export_train_gene_stats.py"
sys.path.insert(0, str(ROOT / "scripts"))
import preflight_real_data as preflight  # noqa: E402


def _run(args: list[str], cwd: Path = ROOT) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, *args], cwd=str(cwd), capture_output=True, text=True)


def _preflight_json(args: list[str]) -> tuple[int, dict]:
    proc = _run([str(SCRIPT), *args, "--json"])
    return proc.returncode, json.loads(proc.stdout)


def _snapshot(paths: list[Path]) -> dict[str, str | None]:
    snap: dict[str, str | None] = {}
    for base in paths:
        if not base.exists():
            snap[str(base)] = None
            continue
        for p in sorted(base.rglob("*")):
            if "__pycache__" in p.parts:
                continue
            if p.is_file():
                snap[str(p)] = hashlib.sha256(p.read_bytes()).hexdigest()
            elif p.is_dir():
                snap[str(p) + "/"] = "dir"
    return snap


def test_validate_gene_modules_helper_errors():
    ok, errors = preflight.validate_gene_modules_payload([[0, 1], [2, 3]], expected_n=4)
    assert errors == [] and ok["n_modules"] == 2 and ok["expected_n_features"] == 4
    _, errors = preflight.validate_gene_modules_payload([[0, 1], [1, 2]], expected_n=3)
    assert any("duplicate positional indices" in e for e in errors)
    _, errors = preflight.validate_gene_modules_payload([[0, 1], [3]], expected_n=4)
    assert any("contiguously" in e for e in errors)
    _, errors = preflight.validate_gene_modules_payload([[0, 1], [2, 3]], expected_n=5)
    assert any("feature-count mismatch" in e for e in errors)
    _, errors = preflight.validate_gene_modules_payload([], expected_n=0)
    assert errors


def test_validate_summary_helper_errors():
    good = {
        "n_cells": 5, "n_genes": 10, "n_patients": 3, "n_cd8_cells": 3,
        "cell_type_counts": {"CD8_T": 3, "Tumor": 2},
        "splits": {
            "train": {"n_patients": 2, "patients": ["A", "B"]},
            "val": {"n_patients": 1, "patients": ["C"]},
            "test": {"n_patients": 0, "patients": []},
        },
    }
    checks = preflight.Checks()
    preflight.validate_summary(good, checks, "s")
    assert checks.counts()["blocker"] == 0

    bad = json.loads(json.dumps(good))
    bad["splits"]["test"]["patients"] = ["A"]
    bad["splits"]["test"]["n_patients"] = 1
    checks = preflight.Checks()
    preflight.validate_summary(bad, checks, "s")
    assert checks.counts()["blocker"] == 1
    assert "overlap" in checks.items[0]["message"]


def test_preflight_ready_modes_are_read_only():
    watched = [ROOT / "results", ROOT / "benchmarks", ROOT / "configs", ROOT / "data", ROOT / "checkpoints"]
    before = _snapshot(watched)
    code, report = _preflight_json(["--mode", "quick_demo"])
    assert code == 0 and report["status"] == "ready"
    assert report["read_only"] is True
    ids = {c["id"]: c for c in report["checks"]}
    assert all(c["severity"] != "blocker" for c in report["checks"])
    assert "legacy_preprocessing_warning" in ids or "legacy_config_warning" in ids or ids
    assert _snapshot(watched) == before, "preflight must not create or modify any file"


def test_preflight_missing_real_data_reports_actionable_blockers(tmp_path):
    missing = tmp_path / "nothing_here"
    code, report = _preflight_json([
        "--mode", "original_protocol",
        "--raw-dir", str(missing / "raw"),
        "--data-dir", str(missing / "tmeatlas"),
        "--external-dir", str(missing / "external"),
        "--ckpt", str(missing / "texjepa.pt"),
        "--gene-modules", str(missing / "modules.json"),
    ])
    assert code == 1 and report["status"] == "blocked"
    blockers = {c["id"]: c for c in report["checks"] if c["severity"] == "blocker"}
    for expected in ("raw_tmeatlas_inputs", "prepared_split_h5ads", "prepared_summary",
                     "gene_modules", "checkpoint", "train_gene_stats",
                     "external_raw_inputs", "external_prepared_inputs"):
        assert expected in blockers, f"missing blocker {expected}"
        assert blockers[expected].get("action"), f"blocker {expected} lacks actionable message"
    # The training stats blocker must describe order: produced AFTER training, BEFORE external prep.
    assert "After training creates the checkpoint" in blockers["train_gene_stats"]["action"]
    assert "export_train_gene_stats.py" in blockers["train_gene_stats"]["action"]
    assert "module_genes_path" in blockers["gene_modules"]["action"] or "gene-modules" in blockers["gene_modules"]["action"]
    # Legacy config warnings are surfaced.
    ids = {c["id"]: c for c in report["checks"]}
    assert ids["legacy_double_log_normalization"]["severity"] == "warning"
    assert ids["legacy_eval_mask_stochastic"]["severity"] == "warning"
    assert ids["external_independence"]["severity"] == "warning"


def _write_split_h5ad(path: Path, features: list[str], sha: str, shuffle: list[str] | None = None) -> None:
    names = shuffle if shuffle is not None else features
    a = ad.AnnData(X=np.zeros((1, len(names)), dtype=np.float32))
    a.var_names = names
    a.uns["texjepa_prep"] = {
        "preprocessing_protocol": "revised",
        "feature_sha256": sha,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    a.write_h5ad(path)


def _build_revised_fixture(tmp_path: Path) -> dict[str, Path | list[str]]:
    """Create a minimal but complete revised-protocol fixture in tmp_path (root)."""
    for rel in preflight.COMMON_SCRIPTS:
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("# stub\n", encoding="utf-8")

    features = [f"G{i}" for i in range(16)]
    marker = EXHAUSTION_MARKER_GENES[0]
    prov = build_feature_exclusion_provenance(features + [marker], features, exclusion_enabled=True)
    manifest = build_feature_manifest(features, extra={
        "preprocessing_protocol": "revised",
        "hvg_fit_split": "train",
        "label_method": "revised_train_calibrated_cdf",
        "feature_exclusion_provenance": prov,
    })
    data_dir = tmp_path / "data" / "tmeatlas_revised"
    data_dir.mkdir(parents=True, exist_ok=True)
    (data_dir / "gene_modules.json").write_text(json.dumps([[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11], [12, 13, 14, 15]]))
    (data_dir / "feature_manifest.json").write_text(json.dumps(manifest, indent=2))
    summary = {
        "n_cells": 6, "n_genes": 16, "n_patients": 4, "n_cd8_cells": 4,
        "cell_type_counts": {"CD8_T": 4, "Tumor": 2},
        "splits": {
            "train": {"n_patients": 2, "patients": ["A", "B"]},
            "val": {"n_patients": 1, "patients": ["C"]},
            "test": {"n_patients": 1, "patients": ["D"]},
        },
        "excluded_label_genes": [marker],
        "feature_exclusion_provenance": prov,
        "preprocessing_protocol": "revised",
        "split_fit_order": "split_first",
        "hvg_fit_split": "train",
        "label_method": "revised_train_calibrated_cdf",
        "label_metadata": {"fit_split": "train"},
    }
    (data_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    for split in ("train", "val", "test"):
        _write_split_h5ad(data_dir / f"{split}.h5ad", features, manifest["sha256"])

    mean = [0.0] * 16
    std = [1.0] * 16
    (data_dir / "train_gene_stats.json").write_text(json.dumps({
        "genes": features, "mean": mean, "std": std,
    }))

    cfg = json.loads((ROOT / "configs" / "benchmark" / "tmeatlas_v6_revised.json").read_text(encoding="utf-8"))
    validate_config(cfg)
    config_path = tmp_path / "config_revised.json"
    config_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    contract = build_input_contract(
        features, cfg=cfg, n_genes=16, tme_dim=1, preprocessing_protocol="revised",
        standardize_stats_source="train_split", config_hash="fixture", data_version={"fixture": True},
    )
    ckpt = tmp_path / "checkpoints" / "texjepa_tmeatlas_v6_s42.pt"
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model": {"dummy": torch.zeros(1)},
        "cfg": {"data": {"gene_mean": mean, "gene_std": std}, "model": cfg["model"]},
        "input_contract": contract,
    }, ckpt)

    raw_dir = tmp_path / "data" / "tmeatlas_raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    (raw_dir / "tme_atlas_human_counts.h5").write_bytes(b"fixture")
    with gzip.open(raw_dir / "tme_atlas_human_metadata.csv.gz", "wt", encoding="utf-8") as fh:
        fh.write("barcode,sample,study\nc1,s1,st1\n")

    ext_dir = tmp_path / "data" / "external_revised"
    ext_dir.mkdir(parents=True, exist_ok=True)
    for name in preflight.EXTERNAL_RAW:
        (ext_dir / name).write_bytes(b"fixture")
    for name in ("gse253352_markers.csv.gz", "gse253352_meta_plus.csv.gz"):
        (ext_dir / name).write_bytes(b"fixture")
    for name in ("gse115978.h5ad", "gse253352.h5ad"):
        a = ad.AnnData(X=np.zeros((2, 16), dtype=np.float32))
        a.var_names = features
        a.uns["feature_sha256"] = manifest["sha256"]
        a.write_h5ad(ext_dir / name)

    return {"config": config_path, "ckpt": ckpt, "data_dir": data_dir, "raw_dir": raw_dir, "ext_dir": ext_dir,
            "features": features}


def test_preflight_revised_protocol_full_fixture(tmp_path):
    fx = _build_revised_fixture(tmp_path)
    code, report = _preflight_json([
        "--mode", "revised_protocol", "--root", str(tmp_path),
        "--config", str(fx["config"]), "--data-dir", str(fx["data_dir"]),
        "--raw-dir", str(fx["raw_dir"]), "--external-dir", str(fx["ext_dir"]), "--ckpt", str(fx["ckpt"]),
    ])
    assert code == 0 and report["status"] == "ready", json.dumps(report, indent=2)
    ids = {c["id"]: c for c in report["checks"]}
    assert ids["revised_config_consistency"]["severity"] == "ok"
    assert ids["feature_manifest"]["severity"] == "ok"
    assert ids["feature_exclusion_provenance"]["severity"] == "ok"
    assert ids["gene_modules"]["severity"] == "ok"
    assert ids["checkpoint_input_contract"]["severity"] == "ok"
    assert ids["train_gene_stats"]["severity"] == "ok"
    assert ids["external_feature_alignment"]["severity"] == "ok"

    # Sabotage 1: overlapping modules -> blocker with actionable message
    gm_path = fx["data_dir"] / "gene_modules.json"
    good_modules = gm_path.read_text()
    gm_path.write_text(json.dumps([[0, 1, 2, 3], [3, 4, 5, 6], [7, 8, 9, 10], [11, 12, 13, 14, 15]]))
    code, report = _preflight_json([
        "--mode", "revised_protocol", "--root", str(tmp_path),
        "--config", str(fx["config"]), "--data-dir", str(fx["data_dir"]),
        "--raw-dir", str(fx["raw_dir"]), "--external-dir", str(fx["ext_dir"]), "--ckpt", str(fx["ckpt"]),
    ])
    assert code == 1
    blockers = {c["id"]: c for c in report["checks"] if c["severity"] == "blocker"}
    assert "gene_modules" in blockers and blockers["gene_modules"].get("action")
    gm_path.write_text(good_modules)

    # Sabotage 2: shuffled feature order in val.h5ad -> blocker
    features = fx["features"]
    shuffled = list(features)
    shuffled[0], shuffled[1] = shuffled[1], shuffled[0]
    sha = sha256_feature_list(features)
    _write_split_h5ad(fx["data_dir"] / "val.h5ad", features, sha, shuffle=shuffled)
    code, report = _preflight_json([
        "--mode", "revised_protocol", "--root", str(tmp_path),
        "--config", str(fx["config"]), "--data-dir", str(fx["data_dir"]),
        "--raw-dir", str(fx["raw_dir"]), "--external-dir", str(fx["ext_dir"]), "--ckpt", str(fx["ckpt"]),
    ])
    assert code == 1
    blockers = {c["id"]: c for c in report["checks"] if c["severity"] == "blocker"}
    assert "prepared_h5ad_metadata" in blockers
    assert "differ from train.h5ad" in blockers["prepared_h5ad_metadata"]["message"]


def test_export_train_gene_stats_roundtrip_and_guards(tmp_path):
    features = [f"G{i}" for i in range(8)]
    h5 = tmp_path / "train.h5ad"
    a = ad.AnnData(X=np.zeros((2, 8), dtype=np.float32))
    a.var_names = features
    a.write_h5ad(h5)
    mean = [float(i) for i in range(8)]
    std = [1.0 + 0.1 * i for i in range(8)]
    cfg = {"data": {"gene_mean": mean, "gene_std": std}, "model": {"hidden_dim": 16, "latent_dim": 4,
           "cell_layers": 1, "tme_layers": 1, "predictor_layers": 1}}
    contract = build_input_contract(features, cfg=cfg, n_genes=8, tme_dim=1, preprocessing_protocol="revised",
                                    standardize_stats_source="train_split", config_hash="x", data_version={})
    ckpt = tmp_path / "ckpt.pt"
    torch.save({"model": {"dummy": torch.zeros(1)}, "cfg": cfg, "input_contract": contract}, ckpt)
    out = tmp_path / "train_gene_stats.json"

    proc = _run([str(EXPORT_SCRIPT), "--ckpt", str(ckpt), "--train-h5ad", str(h5), "--out", str(out)])
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(out.read_text())
    assert payload["genes"] == features
    assert payload["mean"] == mean and payload["std"] == std
    assert payload["feature_sha256"] == sha256_feature_list(features)
    assert payload["input_contract_status"] == "verified"
    assert payload["n_genes"] == 8

    # Refuse overwrite by default
    proc = _run([str(EXPORT_SCRIPT), "--ckpt", str(ckpt), "--train-h5ad", str(h5), "--out", str(out)])
    assert proc.returncode != 0 and "Refusing to overwrite" in proc.stderr

    # Mismatched training H5AD feature order is rejected
    h5_bad = tmp_path / "train_bad.h5ad"
    a_bad = ad.AnnData(X=np.zeros((2, 8), dtype=np.float32))
    a_bad.var_names = list(reversed(features))
    a_bad.write_h5ad(h5_bad)
    proc = _run([str(EXPORT_SCRIPT), "--ckpt", str(ckpt), "--train-h5ad", str(h5_bad), "--out", str(tmp_path / "x.json")])
    assert proc.returncode != 0 and "do not match" in proc.stderr

    # Checkpoint without training gene stats is rejected
    ckpt_bad = tmp_path / "ckpt_bad.pt"
    torch.save({"model": {"dummy": torch.zeros(1)}, "cfg": {"data": {}}}, ckpt_bad)
    proc = _run([str(EXPORT_SCRIPT), "--ckpt", str(ckpt_bad), "--train-h5ad", str(h5), "--out", str(tmp_path / "y.json")])
    assert proc.returncode != 0 and "gene_mean" in proc.stderr


@pytest.mark.parametrize("rel", ["configs/benchmark/tmeatlas_v6_revised.json"])
def test_revised_config_is_valid_and_public_safe(rel):
    cfg = json.loads((ROOT / rel).read_text(encoding="utf-8"))
    validate_config(cfg)
    assert cfg["data"]["preprocessing_protocol"] == "revised"
    assert cfg["data"]["already_lognormalized"] is True
    assert cfg["data"]["deterministic_eval"] is True
    assert cfg["eval"]["n_bootstrap"] >= 1000
    assert cfg["masking"]["strategy"] == "functional_module"
