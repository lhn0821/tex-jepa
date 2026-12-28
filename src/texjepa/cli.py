"""Unified command-line interface for Tex-JEPA.

Usage:
    texjepa --help
    texjepa version
    texjepa info
    texjepa validate-config configs/default.json configs/tmeatlas_v6.json
    texjepa demo --out-dir outputs/demo
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
from pathlib import Path

from . import __version__
from .config import ConfigError, config_hash, format_config_summary, load_config


def _cmd_version(_args: argparse.Namespace) -> int:
    print(f"tex-jepa {__version__}")
    return 0


def _cmd_info(_args: argparse.Namespace) -> int:
    info = {
        "package": "tex-jepa",
        "version": __version__,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
    }
    try:
        import torch

        info["torch"] = torch.__version__
        info["cuda_available"] = bool(torch.cuda.is_available())
        info["device"] = "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        info["torch"] = None
    try:
        import numpy as np

        info["numpy"] = np.__version__
    except ImportError:
        info["numpy"] = None
    print(json.dumps(info, indent=2))
    return 0


def _cmd_validate_config(args: argparse.Namespace) -> int:
    failed = 0
    for path in args.paths:
        try:
            cfg = load_config(path)
            print(f"OK   {path}  hash={config_hash(cfg)[:12]}  {format_config_summary(cfg)}")
        except ConfigError as exc:
            failed += 1
            print(f"FAIL {path}: {exc}", file=sys.stderr)
    return 1 if failed else 0


def _cmd_demo(args: argparse.Namespace) -> int:
    try:
        from .demo import run_demo
    except ImportError as exc:  # pragma: no cover
        print(f"Demo module unavailable: {exc}", file=sys.stderr)
        return 1
    run_demo(
        out_dir=Path(args.out_dir), seed=args.seed, epochs=args.epochs,
        n_patients=args.n_patients, n_cells_per_patient=args.cells_per_patient, n_genes=args.genes,
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="texjepa", description="Tex-JEPA: microenvironment-aware single-cell representation training and benchmarking")
    sub = parser.add_subparsers(dest="command", required=True)

    p_version = sub.add_parser("version", help="Print package version")
    p_version.set_defaults(func=_cmd_version)

    p_info = sub.add_parser("info", help="Print runtime environment information")
    p_info.set_defaults(func=_cmd_info)

    p_val = sub.add_parser("validate-config", help="Validate one or more JSON config files")
    p_val.add_argument("paths", nargs="+")
    p_val.set_defaults(func=_cmd_validate_config)

    p_demo = sub.add_parser("demo", help="Run the CPU synthetic quick-start demo (Synthetic Data / Demonstration Only)")
    p_demo.add_argument("--out-dir", default="outputs/demo")
    p_demo.add_argument("--seed", type=int, default=42)
    p_demo.add_argument("--epochs", type=int, default=None)
    p_demo.add_argument("--patients", "--n-patients", dest="n_patients", type=int, default=None)
    p_demo.add_argument("--cells-per-patient", type=int, default=None)
    p_demo.add_argument("--genes", type=int, default=None)
    p_demo.set_defaults(func=_cmd_demo)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args) or 0)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
