#!/usr/bin/env python3
"""Compare frozen train-fit and within-cohort refit linear probe protocols.

By default this script uses synthetic representations clearly marked as a
demonstration. Pass ``--input-npz path.npz`` with keys ``Z_train, y_train,
Z_val, y_val, Z_test, y_test, groups_test`` to evaluate user-provided public or
synthetic representations. Test labels are never used for C selection or fitting
of the frozen probe; the refit probe is explicitly within-cohort GroupKFold OOF.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from texjepa.evaluation.probes import evaluate_frozen_probe, evaluate_refit_probe


def _synthetic_problem(seed: int = 42) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    n_train, n_val, n_test = 360, 120, 240
    dim = 24
    X = rng.normal(size=(n_train + n_val + n_test, dim))
    w = rng.normal(size=dim)
    score = X @ w + 0.4 * rng.normal(size=len(X))
    y = (score > np.median(score)).astype(int)
    # simulate a signal concentrated in first dimensions, plus condition-like noise
    Z = X.copy()
    Z[:, 6:] += 0.8 * rng.normal(size=(len(Z), dim - 6))
    groups = np.array([f"g{i % 30}" for i in range(len(Z))])
    return {
        "Z_train": Z[:n_train], "y_train": y[:n_train],
        "Z_val": Z[n_train:n_train + n_val], "y_val": y[n_train:n_train + n_val],
        "Z_test": Z[n_train + n_val:], "y_test": y[n_train + n_val:], "groups_test": groups[n_train + n_val:],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input-npz", default=None, help="NPZ with Z_train,y_train,Z_val,y_val,Z_test,y_test,groups_test")
    parser.add_argument("--out-dir", default="outputs/probe_protocols", help="Output directory")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-splits", type=int, default=5)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    synthetic = args.input_npz is None
    if synthetic:
        data = _synthetic_problem(args.seed)
        note = "SYNTHETIC DEMONSTRATION DATA — NOT A SCIENTIFIC RESULT"
    else:
        z = np.load(args.input_npz, allow_pickle=False)
        required = ["Z_train", "y_train", "Z_val", "y_val", "Z_test", "y_test", "groups_test"]
        missing = [k for k in required if k not in z.files]
        if missing:
            raise SystemExit(f"Missing keys in {args.input_npz}: {missing}")
        data = {k: z[k] for k in required}
        note = f"User-provided arrays from {Path(args.input_npz).name}"

    frozen = evaluate_frozen_probe(
        data["Z_train"], data["y_train"], data["Z_val"], data["y_val"],
        data["Z_test"], data["y_test"], groups_test=data["groups_test"],
    )
    refit = evaluate_refit_probe(
        data["Z_test"], data["y_test"], data["groups_test"],
        C=1.0, n_splits=args.n_splits,
    )
    rows = [
        {"protocol": "frozen_train_fit_probe", "selected_C": frozen["selected_C"], **frozen["metrics"]},
        {"protocol": "refit_group_oof_probe", "selected_C": refit["selected_C"], **refit["metrics"]},
    ]
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "probe_protocol_comparison.csv", index=False)
    payload = {
        "note": note, "synthetic": synthetic,
        "warning": "The refit protocol is transductive within the evaluated cohort and can adapt to condition-specific feature changes; it is not a substitute for a frozen probe.",
        "rows": rows,
    }
    (out_dir / "probe_protocol_comparison.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(df[["protocol", "selected_C", "auroc", "auprc", "balanced_accuracy", "n_cells", "n_groups"]].to_string(index=False))
    print(f"Wrote {out_dir / 'probe_protocol_comparison.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
