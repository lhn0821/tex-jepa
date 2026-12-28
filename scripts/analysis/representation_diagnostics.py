#!/usr/bin/env python3
"""Compute representation-quality diagnostics for 2-D embedding matrices.

Example
-------
    python scripts/analysis/representation_diagnostics.py --out-dir outputs/diag

By default the script illustrates the metrics on **synthetic** matrices clearly
labelled as demonstration data. Pass ``--input-npz path.npz`` (containing one or
more 2-D arrays of shape ``n_cells x dim``) to analyse user-provided public or
synthetic embeddings. The script never requires private data or server paths.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from texjepa.evaluation.representation import summarize_representation


def _synthetic_matrices(seed: int = 42) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    n = 800
    # Dense isotropic-like baseline (high effective rank relative to dim)
    dense = rng.normal(size=(n, 64)) * np.linspace(1.0, 0.35, 64)
    # Anisotropic, low-rank cone-like demonstration matrix
    latent = rng.normal(size=(n, 6)) @ rng.normal(size=(6, 64))
    latent = latent / np.maximum(np.linalg.norm(latent, axis=1, keepdims=True), 1e-12) + 0.12 * rng.normal(size=(n, 64))
    return {"synthetic_dense": dense, "synthetic_anisotropic": latent}


def _plot_spectrum(metrics_rows: list[dict[str, Any]], out_png: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels, eranks, dims = [], [], []
    for r in metrics_rows:
        labels.append(r["name"])
        eranks.append(float(r["effective_rank"]))
        dims.append(int(r["dim"]))
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    colors = ["#0072B2", "#D55E00", "#009E73", "#CC79A7"]
    x = np.arange(len(labels))
    ax.bar(x, [e / d for e, d in zip(eranks, dims)], color=[colors[i % len(colors)] for i in range(len(labels))])
    for i, (e, d) in enumerate(zip(eranks, dims)):
        ax.text(i, e / d + 0.01, f"{e:.2f}/{d}", ha="center", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=15, ha="right", fontsize=8)
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel("Effective rank / dimension")
    ax.set_title("Representation geometry diagnostic (demonstration / user input)", fontsize=10, fontweight="bold")
    ax.grid(axis="y", ls=":", lw=0.6, alpha=0.5)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(out_png, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input-npz", default=None, help="Optional .npz with 2-D arrays (n_cells x dim)")
    parser.add_argument("--out-dir", default="outputs/representation_diagnostics", help="Output directory")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    synthetic = args.input_npz is None
    if synthetic:
        arrays = _synthetic_matrices(args.seed)
        source_note = "SYNTHETIC DEMONSTRATION MATRICES — NOT BIOLOGICAL OR MODEL PERFORMANCE EVIDENCE"
    else:
        z = np.load(args.input_npz, allow_pickle=False)
        arrays = {}
        for k in z.files:
            arr = np.asarray(z[k])
            if arr.ndim == 2 and arr.shape[0] > 2 and arr.shape[1] > 0:
                arrays[k] = arr.astype(np.float64)
        if not arrays:
            raise SystemExit(f"No 2-D arrays found in {args.input_npz}")
        source_note = f"User-provided arrays from {Path(args.input_npz).name}"

    rows: list[dict[str, Any]] = []
    for name, Z in arrays.items():
        metrics = summarize_representation(Z, cosine_seed=args.seed)
        metrics["name"] = name
        rows.append(metrics)
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "representation_metrics.csv", index=False)
    payload = {
        "note": source_note,
        "synthetic": synthetic,
        "n_matrices": len(rows),
        "metrics": rows,
        "caveat": "Effective rank is a continuous geometric summary, not a count of genes or literal dimensions; it does not prove complete representation collapse or a causal mechanism.",
    }
    (out_dir / "representation_metrics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    if not args.no_plot:
        _plot_spectrum(rows, out_dir / "effective_rank.png")
    print(df[["name", "dim", "effective_rank", "effective_rank_normalized", "top10_energy_ratio", "pairwise_cosine_mean", "mean_abs_offdiag_corr"]].to_string(index=False))
    print(f"Wrote {out_dir / 'representation_metrics.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
