#!/usr/bin/env python3
"""Read the public aggregate benchmark tables and print/verify key comparisons.

This script reads only files under ``benchmarks/results/`` in this repository.
It is a lightweight traceability check for the public research preview and does
not require the real human single-cell data or model checkpoints.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def find_repo_root(start: Path) -> Path:
    for p in [start, *start.parents]:
        if (p / "benchmarks" / "results" / "model_comparison.csv").is_file() and (p / "pyproject.toml").is_file():
            return p
    raise SystemExit("Could not locate repository root containing benchmarks/results/model_comparison.csv")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results-dir", default=None, help="Directory with public benchmark result CSVs")
    parser.add_argument("--out", default=None, help="Optional JSON summary output path")
    args = parser.parse_args()
    root = find_repo_root(Path(__file__).resolve())
    results = Path(args.results_dir) if args.results_dir else root / "benchmarks" / "results"

    comp = pd.read_csv(results / "model_comparison.csv")
    print("Public aggregate model comparison (revised test; previously inspected cohort):")
    cols = ["method", "rc4_auroc_mean", "rc4_auroc_sd", "auprc_mean", "delta_vs_fair_pca", "ci_low", "ci_high", "evidence_level"]
    cols = [c for c in cols if c in comp.columns]
    print(comp[cols].to_string(index=False))

    def row(method_key: str) -> dict:
        hit = comp[comp["method_key"] == method_key]
        if hit.empty:
            raise SystemExit(f"Missing method key in public comparison table: {method_key}")
        return hit.iloc[0].to_dict()

    fair = row("pca_fair")
    selected = row("selected_jepa")
    fixed = row("pca_hist")
    ae = row("autoencoder")
    summary = {
        "fair_pca_auroc": float(fair["rc4_auroc_mean"]),
        "selected_jepa_auroc_mean": float(selected["rc4_auroc_mean"]),
        "selected_jepa_auroc_sd": float(selected["rc4_auroc_sd"]),
        "fixed_pca50_auroc": float(fixed["rc4_auroc_mean"]),
        "autoencoder_auroc": float(ae["rc4_auroc_mean"]),
        "primary_delta_jepa_minus_fair_pca": float(selected["delta_vs_fair_pca"]),
        "primary_ci_low": float(selected["ci_low"]),
        "primary_ci_high": float(selected["ci_high"]),
        "primary_evidence_level": str(selected["evidence_level"]),
        "note": "All values are from the public aggregate RC4-derived tables; revised test cohort was previously inspected; no independent confirmatory cohort is available.",
    }
    text = json.dumps(summary, indent=2)
    print(text)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
