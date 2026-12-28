"""Configuration loading, validation and hashing utilities.

Tex-JEPA uses JSON configuration files (``configs/*.json``) to avoid an extra
runtime dependency. This module centralises loading/merging and validates the
required fields with clear error messages.

Example
-------
>>> from texjepa.config import load_config, validate_config, config_hash
>>> cfg = load_config("configs/default.json")
>>> validate_config(cfg)
>>> digest = config_hash(cfg)
"""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

REQUIRED_SECTIONS = ("data", "model", "masking", "loss", "train", "eval")
ALLOWED_MASKING = {"random", "pathway", "functional_module"}


class ConfigError(ValueError):
    """Raised when a Tex-JEPA configuration is invalid."""


def deep_update(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    """Recursively merge ``override`` into a deep copy of ``base``."""
    out = copy.deepcopy(dict(base))
    for key, value in override.items():
        if isinstance(value, Mapping) and isinstance(out.get(key), Mapping):
            out[key] = deep_update(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def load_config(path: str | Path, overrides: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Load a JSON config file and optionally apply nested overrides."""
    p = Path(path)
    if not p.exists():
        raise ConfigError(f"Config file not found: {p}")
    try:
        cfg = json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:  # pragma: no cover - message formatting
        raise ConfigError(f"Invalid JSON in config {p}: {exc}") from exc
    if not isinstance(cfg, dict):
        raise ConfigError(f"Config {p} must be a JSON object")
    if overrides:
        cfg = deep_update(cfg, overrides)
    validate_config(cfg)
    return cfg


def validate_config(cfg: Mapping[str, Any]) -> None:
    """Validate required fields and value ranges; raise :class:`ConfigError`."""
    if not isinstance(cfg, Mapping):
        raise ConfigError("Configuration must be a mapping")
    missing = [s for s in REQUIRED_SECTIONS if s not in cfg]
    if missing:
        raise ConfigError(f"Config is missing required sections: {missing}")
    if not isinstance(cfg.get("seed", 42), int):
        raise ConfigError("seed must be an integer")

    data = cfg["data"]
    if not isinstance(data, Mapping):
        raise ConfigError("data section must be an object")
    if not data.get("demo", False) and not data.get("h5ad_path"):
        raise ConfigError("data.demo is false but data.h5ad_path is empty; provide an H5AD path or enable demo mode")

    train_frac = float(data.get("train_frac", 0.7))
    val_frac = float(data.get("val_frac", 0.15))
    test_frac = float(data.get("test_frac", 0.15))
    if train_frac <= 0 or val_frac < 0 or test_frac < 0:
        raise ConfigError("train/val/test fractions must be non-negative and train_frac > 0")
    if abs(train_frac + val_frac + test_frac - 1.0) > 1e-6:
        raise ConfigError("data.train_frac + val_frac + test_frac must equal 1.0")
    if data.get("split_mode", "patient") not in {"patient", "none"}:
        raise ConfigError("data.split_mode must be 'patient' or 'none'")

    model = cfg["model"]
    for key in ("hidden_dim", "latent_dim", "cell_layers", "tme_layers", "predictor_layers"):
        if key not in model:
            raise ConfigError(f"model.{key} is required")
        if not isinstance(model[key], int) or model[key] <= 0:
            raise ConfigError(f"model.{key} must be a positive integer")
    if not 0.0 <= float(model.get("dropout", 0.0)) < 1.0:
        raise ConfigError("model.dropout must be in [0, 1)")
    if not 0.0 <= float(model.get("ema_decay", 0.99)) < 1.0:
        raise ConfigError("model.ema_decay must be in [0, 1)")

    masking = cfg["masking"]
    strategy = masking.get("strategy", "pathway")
    if strategy not in ALLOWED_MASKING:
        raise ConfigError(f"masking.strategy must be one of {sorted(ALLOWED_MASKING)}, got {strategy!r}")
    ratio = float(masking.get("mask_ratio", 0.4))
    if not 0.0 < ratio < 1.0:
        raise ConfigError("masking.mask_ratio must be in (0, 1)")
    if strategy == "functional_module" and not masking.get("module_genes_path"):
        raise ConfigError("masking.strategy='functional_module' requires masking.module_genes_path")

    loss = cfg["loss"]
    for key in ("lambda_var", "lambda_cov"):
        if float(loss.get(key, 0.0)) < 0:
            raise ConfigError(f"loss.{key} must be >= 0")

    train = cfg["train"]
    if int(train.get("epochs", 1)) <= 0:
        raise ConfigError("train.epochs must be > 0")
    if int(train.get("batch_size", 1)) <= 0:
        raise ConfigError("train.batch_size must be > 0")
    if float(train.get("lr", 0.0)) <= 0:
        raise ConfigError("train.lr must be > 0")
    if train.get("precision", "bf16") not in {"bf16", "fp32", "fp16"}:
        raise ConfigError("train.precision must be one of bf16/fp32/fp16")

    ev = cfg["eval"]
    if int(ev.get("n_splits", 5)) < 2:
        raise ConfigError("eval.n_splits must be >= 2")


def config_hash(cfg: Mapping[str, Any]) -> str:
    """Stable SHA-256 hash of a configuration (ignores list rounding)."""
    payload = json.dumps(cfg, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def format_config_summary(cfg: Mapping[str, Any]) -> str:
    """Human-readable one-paragraph summary of the main settings."""
    d, m, mk, t = cfg["data"], cfg["model"], cfg["masking"], cfg["train"]
    return (
        f"data={'demo' if d.get('demo') else d.get('h5ad_path')} split={d.get('split_mode', 'patient')} "
        f"model=hidden{m['hidden_dim']}/latent{m['latent_dim']} masking={mk['strategy']}:{mk['mask_ratio']} "
        f"loss=var{cfg['loss']['lambda_var']}/cov{cfg['loss']['lambda_cov']} "
        f"train=epochs{t['epochs']}/bs{t['batch_size']}/lr{t['lr']} seed={cfg.get('seed', 42)}"
    )
