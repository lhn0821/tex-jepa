"""Model-input contract: ordered feature manifest and compatibility checks (RC2)."""

from __future__ import annotations

import datetime as _dt
from pathlib import Path
from typing import Any, Mapping, Sequence

from .benchmark.metadata import file_sha256, git_commit, package_version
from .data.features import build_feature_manifest, validate_feature_manifest

CONTRACT_VERSION = "1.0.0rc1"
REQUIRED_CONTRACT_FIELDS = (
    "contract_version",
    "feature_count",
    "feature_names",
    "feature_sha256",
    "preprocessing_protocol",
    "model_version",
    "model_signature",
    "standardize_stats_source",
    "config_hash",
    "code_version",
    "data_version",
)


def model_signature(n_genes: int, tme_dim: int, cfg: Mapping[str, Any]) -> dict[str, Any]:
    m = cfg.get("model", {})
    return {
        "n_genes": int(n_genes),
        "tme_dim": int(tme_dim),
        "hidden_dim": int(m.get("hidden_dim", 0)),
        "latent_dim": int(m.get("latent_dim", 0)),
        "cell_layers": int(m.get("cell_layers", 0)),
        "tme_layers": int(m.get("tme_layers", 0)),
        "predictor_layers": int(m.get("predictor_layers", 0)),
    }


def data_version_from_source(source: str | None, n_cells: int, preprocessing: Mapping[str, Any] | None = None) -> dict[str, Any]:
    info: dict[str, Any] = {
        "source": str(source) if source else None,
        "n_cells": int(n_cells),
        "file_sha256": None,
    }
    if source:
        p = Path(str(source))
        if p.exists() and p.is_file():
            try:
                info["file_sha256"] = file_sha256(p)
            except Exception:
                info["file_sha256"] = None
    if preprocessing:
        info["preprocessing"] = dict(preprocessing)
    return info


def build_input_contract(
    feature_names: Sequence[str],
    *,
    cfg: Mapping[str, Any],
    n_genes: int,
    tme_dim: int,
    data_version: Mapping[str, Any] | None = None,
    preprocessing_protocol: str | None = None,
    standardize_stats_source: str | None = None,
    config_hash: str | None = None,
) -> dict[str, Any]:
    manifest = build_feature_manifest(list(feature_names), extra={"contract_version": CONTRACT_VERSION})
    contract = {
        "contract_version": CONTRACT_VERSION,
        "created_at_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "feature_count": manifest["n_features"],
        "feature_names": manifest["features"],
        "feature_sha256": manifest["sha256"],
        "feature_duplicates": manifest["duplicates"],
        "preprocessing_protocol": preprocessing_protocol or cfg.get("data", {}).get("preprocessing_protocol", "unknown"),
        "model_version": package_version(),
        "model_signature": model_signature(n_genes, tme_dim, cfg),
        "standardize_stats_source": standardize_stats_source or cfg.get("data", {}).get("gene_stats_source", "unknown"),
        "config_hash": config_hash or "",
        "code_version": git_commit(),
        "data_version": dict(data_version or {}),
    }
    return contract


def contract_summary(contract: Mapping[str, Any] | None) -> dict[str, Any]:
    if not contract:
        return {"status": "missing"}
    return {
        "contract_version": contract.get("contract_version"),
        "feature_count": contract.get("feature_count"),
        "feature_sha256": contract.get("feature_sha256"),
        "preprocessing_protocol": contract.get("preprocessing_protocol"),
        "model_version": contract.get("model_version"),
        "standardize_stats_source": contract.get("standardize_stats_source"),
        "code_version": contract.get("code_version"),
    }


def validate_contract_against_input(
    contract: Mapping[str, Any] | None,
    actual_features: Sequence[str],
    *,
    cfg: Mapping[str, Any] | None = None,
    tme_dim: int | None = None,
    allow_legacy_unverified: bool = True,
) -> dict[str, Any]:
    """Validate input features (and optionally model structure) against a checkpoint contract.

    Legacy checkpoints without a contract produce an explicit warning/status
    (never silently assumed correct). New checkpoints with a contract raise
    ``ValueError`` on count/name/order/duplicate/hash/model mismatch.
    """
    import warnings

    if not contract:
        msg = (
            "Checkpoint has no input feature contract (legacy checkpoint): feature names/order cannot be "
            "verified. Compatibility is UNVERIFIED; results are labelled legacy_unverified."
        )
        if not allow_legacy_unverified:
            raise ValueError(msg)
        warnings.warn(msg, UserWarning, stacklevel=2)
        return {"status": "legacy_unverified", "warning": msg}
    missing = [k for k in REQUIRED_CONTRACT_FIELDS if k not in contract]
    if missing:
        raise ValueError(f"Malformed input contract: missing fields {missing}")
    expected = contract["feature_names"]
    if len(expected) != int(contract["feature_count"]):
        raise ValueError("Malformed input contract: feature_count does not match feature_names length")
    if contract.get("feature_duplicates"):
        raise ValueError(f"Malformed input contract: duplicate features recorded {contract['feature_duplicates'][:5]}")
    # count check first for a clear message, then names/order/hash via helper
    if len(actual_features) != len(expected):
        raise ValueError(
            f"Feature-count mismatch: checkpoint expects {len(expected)} features, input has {len(actual_features)}."
        )
    res = validate_feature_manifest(expected, actual_features, contract.get("feature_sha256"), strict_order=True)
    if cfg is not None and tme_dim is not None:
        expected_sig = contract.get("model_signature", {})
        actual_sig = model_signature(len(actual_features), tme_dim, cfg)
        # n_genes/tme_dim are already validated via features/layout; compare architecture fields
        for key in ("hidden_dim", "latent_dim", "cell_layers", "tme_layers", "predictor_layers"):
            if expected_sig.get(key) != actual_sig.get(key):
                raise ValueError(
                    f"Model architecture mismatch for {key}: checkpoint={expected_sig.get(key)!r}, config={actual_sig.get(key)!r}."
                )
    return {**res, "status": "verified"}


def legacy_or_verified_status(contract: Mapping[str, Any] | None) -> str:
    return "verified" if contract else "legacy_unverified"
