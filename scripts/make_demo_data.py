#!/usr/bin/env python3
"""Generate a synthetic demo dataset (numpy only, no real patient data)."""

import argparse
import json
import os

from texjepa.data.synthetic import generate_demo_data, save_demo_npz


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.json")
    parser.add_argument("--out", default="data/demo.npz")
    args = parser.parse_args()
    with open(args.config, encoding="utf-8") as fh:
        cfg = json.load(fh)
    d = cfg["data"]
    data = generate_demo_data(
        n_patients=d["n_patients"],
        n_cells_per_patient=d["n_cells_per_patient"],
        n_genes=d["n_genes"],
        seed=cfg["seed"],
    )
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    save_demo_npz(data, args.out)
    print(f"[texjepa] Wrote {args.out}: X={data['X'].shape}, cells={len(data['obs'])}, genes={len(data['gene_names'])}")


if __name__ == "__main__":
    main()
