"""End-to-end CPU synthetic quick-start test (no network, no real data, no GPU)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_quickstart_cli_runs_on_cpu_and_labels_synthetic_outputs(tmp_path):
    out_dir = tmp_path / "demo"
    proc = subprocess.run(
        [sys.executable, "examples/quickstart.py", "--out-dir", str(out_dir),
         "--patients", "12", "--cells-per-patient", "40", "--genes", "120", "--epochs", "1", "--seed", "7"],
        cwd=str(ROOT), capture_output=True, text=True, timeout=180,
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
    assert "Synthetic data only" in proc.stdout or "SYNTHETIC" in proc.stdout.upper()
    expected = [
        "metrics.json", "evaluation.csv", "embeddings.npy", "z_cell_embeddings.npy",
        "training_loss.png", "model_comparison.png", "summary.html", "embeddings_index.csv",
        "checkpoints/demo_texjepa.pt",
    ]
    for rel in expected:
        p = out_dir / rel
        assert p.is_file() and p.stat().st_size > 0, f"missing demo output: {rel}"
    metrics = json.loads((out_dir / "metrics.json").read_text(encoding="utf-8"))
    assert "SYNTHETIC" in metrics["warning"].upper()
    assert metrics["environment"]["device"] == "cpu"
    assert metrics["dataset_summary"]["n_cells"] == 12 * 40
    assert metrics["dataset_summary"]["n_genes_after_exclusion"] == 120 - 16
    assert metrics["environment"]["runtime_sec"] > 0
    assert len(metrics["evaluation"]) >= 4
    for row in metrics["evaluation"]:
        assert 0.0 <= row["auroc"] <= 1.0
        assert 0.0 <= row["auprc"] <= 1.0
    html = (out_dir / "summary.html").read_text(encoding="utf-8")
    assert "synthetic" in html.lower()
    # Outputs must not embed absolute build-machine paths in text artifacts.
    for rel in ("metrics.json", "evaluation.csv", "summary.html"):
        text = (out_dir / rel).read_text(encoding="utf-8", errors="ignore")
        assert "/Users/" not in text, f"absolute user path embedded in demo output {rel}"
