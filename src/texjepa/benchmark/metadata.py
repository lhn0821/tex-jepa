"""Run metadata and result-schema validation for reproducible benchmarks.

v0.3 result files lacked code-version, seed, config hash and timestamps,
which made provenance audits difficult. New runs write this metadata alongside
metrics; archived v0.3 files remain untouched.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any, Mapping

from ..config import config_hash


def package_version() -> str:
    try:
        from .. import __version__

        return str(__version__)
    except Exception:  # pragma: no cover
        return "unknown"


def git_commit(cwd: str | Path | None = None) -> str:
    """Return current git commit hash, or ``'unknown'`` outside a git repo."""
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(cwd) if cwd else None,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or "unknown"
    except Exception:
        return "unknown"


def collect_run_metadata(
    cfg: Mapping[str, Any] | None = None,
    *,
    extra: Mapping[str, Any] | None = None,
    seed: int | None = None,
    cwd: str | Path | None = None,
) -> dict[str, Any]:
    """Collect provenance metadata for a result/checkpoint payload."""
    meta: dict[str, Any] = {
        "package_version": package_version(),
        "git_commit": git_commit(cwd),
        "timestamp_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
    }
    if cfg is not None:
        meta["seed"] = int(seed if seed is not None else cfg.get("seed", 42))
        meta["config_hash"] = config_hash(cfg)
        meta["config_summary"] = {
            "data_mode": "demo" if cfg.get("data", {}).get("demo") else cfg.get("data", {}).get("h5ad_path"),
            "split_mode": cfg.get("data", {}).get("split_mode", "patient"),
            "masking": cfg.get("masking", {}).get("strategy"),
            "mask_ratio": cfg.get("masking", {}).get("mask_ratio"),
            "epochs": cfg.get("train", {}).get("epochs"),
            "batch_size": cfg.get("train", {}).get("batch_size"),
        }
    if extra:
        meta.update(dict(extra))
    return meta


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def validate_result_payload(payload: Mapping[str, Any]) -> list[str]:
    """Validate a metrics JSON payload; return a list of human-readable issues.

    Accepts either the v0.3 archive shape (model -> split -> metric) or the
    new shape (``_metadata`` + ``results``). Empty list means valid.
    """
    issues: list[str] = []
    if not isinstance(payload, Mapping) or not payload:
        return ["result payload must be a non-empty JSON object"]
    body = payload.get("results", payload)
    if not isinstance(body, Mapping) or not body:
        return ["result payload has no model entries"]
    saw_metric = False
    for model, splits in body.items():
        if str(model).startswith("_"):
            continue
        if not isinstance(splits, Mapping):
            issues.append(f"{model}: value is not a mapping of splits")
            continue
        if "auroc" in splits and isinstance(splits["auroc"], (int, float)):
            saw_metric = True
            continue
        for split, metrics in splits.items():
            if not isinstance(metrics, Mapping):
                continue
            for key, val in metrics.items():
                if key == "auroc":
                    if not isinstance(val, (int, float)) or not (0.0 <= float(val) <= 1.0):
                        issues.append(f"{model}/{split}: auroc out of [0, 1] or not numeric ({val!r})")
                    saw_metric = True
    if not saw_metric:
        issues.append("no numeric 'auroc' metric found in payload")
    return issues


def load_result_json(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))
