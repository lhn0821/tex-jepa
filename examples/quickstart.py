#!/usr/bin/env python3
"""Run the Tex-JEPA CPU synthetic quick-start demo.

This example uses synthetic data only (clearly labelled) and needs no GPU,
network access, API keys or real single-cell data. Outputs are written to
``--out-dir`` (default: ``outputs/demo``).

Example
-------
    python examples/quickstart.py --out-dir outputs/demo
    python examples/quickstart.py --out-dir outputs/demo --patients 12 --cells-per-patient 40 --genes 120 --epochs 1 --seed 7
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out-dir", default="outputs/demo", help="Directory for demo outputs")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--epochs", type=int, default=3, help="Training epochs")
    parser.add_argument("--patients", "--n-patients", dest="n_patients", type=int, default=20, help="Synthetic patients")
    parser.add_argument("--cells-per-patient", type=int, default=100, help="Synthetic cells per patient")
    parser.add_argument("--genes", type=int, default=240, help="Synthetic genes before marker exclusion")
    args = parser.parse_args()

    # Allow running directly from a source checkout without installing the package.
    src_dir = Path(__file__).resolve().parents[1] / "src"
    if (src_dir / "texjepa").is_dir() and str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))

    from texjepa.demo import run_demo

    metrics = run_demo(
        out_dir=Path(args.out_dir),
        seed=args.seed,
        epochs=args.epochs,
        n_patients=args.n_patients,
        n_cells_per_patient=args.cells_per_patient,
        n_genes=args.genes,
    )
    env = metrics["environment"]
    print(f"Synthetic demo complete: {args.out_dir}")
    print(f"  runtime_sec={env['runtime_sec']:.2f} peak_rss_mb={env['peak_rss_mb']:.1f} device={env['device']}")
    print("  Synthetic data only — not a scientific result. See metrics.json and summary.html.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
