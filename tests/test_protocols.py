"""Evaluation protocol naming, single-file output and metadata tests."""

from __future__ import annotations

import csv
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd

from tests.test_input_contract import _make_eval_cfg, _train_checkpoint, _write_h5ad_from_demo

ROOT = Path(__file__).resolve().parent.parent


def _run_eval(cfg_path: Path, ckpt: Path, out: Path, *extra: str):
    return subprocess.run(
        [sys.executable, "scripts/eval.py", "--config", str(cfg_path), "--ckpt", str(ckpt), "--out", str(out), *extra],
        cwd=str(ROOT), capture_output=True, text=True, timeout=180,
    )


def test_train_checkpoint_protocol_metadata(tmp_path):
    _, _, ckpt = _train_checkpoint(tmp_path)
    import torch

    state = torch.load(ckpt, map_location="cpu", weights_only=False)
    md = state["metadata"]
    assert md["evaluation_protocol"] == "training_diagnostics"
    assert md["split_roles"]["train"] == "training_diagnostics"
    assert md["split_roles"]["val"] == "validation_monitoring"
    assert md["split_roles"]["test"] == "internal_held_out_development_split"


def test_eval_single_file_protocols_and_single_test_key(tmp_path):
    cfg, _, ckpt = _train_checkpoint(tmp_path)
    ok_h5ad, _ = _write_h5ad_from_demo(tmp_path, "ok.h5ad")
    # 1) auto -> held_out_evaluation (h5ad given, no train_h5ad)
    ecfg = _make_eval_cfg(tmp_path, cfg, ok_h5ad, tmp_path / "cfg_ok.json")
    out1 = tmp_path / "out1.json"
    r1 = _run_eval(ecfg, ckpt, out1, "--h5ad", str(ok_h5ad))
    assert r1.returncode == 0, r1.stderr[-2000:]
    p1 = json.loads(out1.read_text())
    assert list(p1["Tex-JEPA"].keys()) == ["test"], "split_mode=none must not report duplicated train/val/test keys"
    md1 = p1["_metadata"]
    assert md1["protocol"] == md1["evaluation_protocol"] == "held_out_evaluation"
    assert md1["split_mode"] == "none"
    assert md1["split_roles"] == {"test": "held_out_evaluation"}
    assert md1["model_supervision"]["Tex-JEPA"]["uses_target_labels_for_representation"] is False
    assert md1["model_supervision"]["Tex-JEPA"]["probe_uses_target_labels"] is True
    assert md1["model_supervision"]["Tex-JEPA"]["input_view"] == "masked_context"
    assert md1["input_contract_status"] == "verified"
    # 2) external dir + --train-h5ad -> external_cohort_evaluation
    ext_dir = tmp_path / "external"
    ext_dir.mkdir()
    ext_h5ad = ext_dir / "cohort.h5ad"
    shutil.copy(ok_h5ad, ext_h5ad)
    ecfg2 = _make_eval_cfg(tmp_path, cfg, ext_h5ad, tmp_path / "cfg_ext.json")
    out2 = tmp_path / "out2.json"
    r2 = _run_eval(ecfg2, ckpt, out2, "--h5ad", str(ext_h5ad), "--train-h5ad", str(ok_h5ad))
    assert r2.returncode == 0, r2.stderr[-2000:]
    md2 = json.loads(out2.read_text())["_metadata"]
    assert md2["evaluation_protocol"] == "external_cohort_evaluation"
    # 3) same file as train_h5ad -> in_sample_diagnostic
    ecfg3 = _make_eval_cfg(tmp_path, cfg, ok_h5ad, tmp_path / "cfg_insample.json")
    out3 = tmp_path / "out3.json"
    r3 = _run_eval(ecfg3, ckpt, out3, "--h5ad", str(ok_h5ad), "--train-h5ad", str(ok_h5ad))
    assert r3.returncode == 0, r3.stderr[-2000:]
    md3 = json.loads(out3.read_text())["_metadata"]
    assert md3["evaluation_protocol"] == "in_sample_diagnostic"
    # 4) explicit protocol override
    ecfg4 = _make_eval_cfg(tmp_path, cfg, ok_h5ad, tmp_path / "cfg_exp.json")
    out4 = tmp_path / "out4.json"
    r4 = _run_eval(ecfg4, ckpt, out4, "--h5ad", str(ok_h5ad), "--protocol", "frozen_probe_transfer")
    assert r4.returncode == 0, r4.stderr[-2000:]
    md4 = json.loads(out4.read_text())["_metadata"]
    assert md4["evaluation_protocol"] == "frozen_probe_transfer"


def test_public_protocol_matrix_and_evidence_taxonomy():
    path = ROOT / "benchmarks" / "protocols" / "protocol_matrix.csv"
    assert path.exists()
    with open(path, encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert rows
    names = {r["protocol_name"] for r in rows}
    required = {
        "training_diagnostics", "within_cohort_grouped_cv", "held_out_evaluation",
        "external_cohort_evaluation", "frozen_probe_transfer", "in_sample_diagnostic",
    }
    assert required <= names
    for r in rows:
        assert r["allowed_claims"] and r["forbidden_claims"]
    evidence = pd.read_csv(ROOT / "benchmarks" / "results" / "evidence_levels.csv")
    assert {"comparison_id", "evidence_level", "max_achievable_level", "independent_confirmatory"} <= set(evidence.columns)
    assert int(evidence["max_achievable_level"].max()) == 3
    assert evidence["independent_confirmatory"].astype(str).str.lower().eq("false").all()
    assert set(evidence["evidence_level"].astype(int)) >= {0}
