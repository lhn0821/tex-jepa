"""Feature-manifest, hashing, and label-gene exclusion provenance utilities (RC2)."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from typing import Any, Sequence

from .constants import EXHAUSTION_MARKER_GENES

FEATURE_MANIFEST_VERSION = "1.0.0rc1"


def sha256_feature_list(features: Sequence[str]) -> str:
    """Deterministic SHA-256 of an ordered feature list (JSON array, UTF-8)."""
    payload = json.dumps([str(g) for g in features], ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def build_feature_manifest(
    features: Sequence[str],
    *,
    version: str = FEATURE_MANIFEST_VERSION,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build an ordered feature manifest with counts, duplicates and hash."""
    feats = [str(g) for g in features]
    counts = Counter(feats)
    duplicates = sorted([g for g, c in counts.items() if c > 1])
    manifest: dict[str, Any] = {
        "manifest_version": version,
        "n_features": len(feats),
        "n_unique_features": len(counts),
        "duplicates": duplicates,
        "sha256": sha256_feature_list(feats),
        "features": feats,
    }
    if extra:
        manifest.update(extra)
    return manifest


def validate_feature_manifest(
    expected_features: Sequence[str],
    actual_features: Sequence[str],
    expected_sha256: str | None = None,
    *,
    strict_order: bool = True,
) -> dict[str, Any]:
    """Validate model-input features against a stored manifest.

    Raises ``ValueError`` with a clear reason for count mismatch, duplicates,
    unknown/missing names, hash mismatch, or (when strict) order mismatch.
    """
    exp = [str(g) for g in expected_features]
    act = [str(g) for g in actual_features]
    if expected_sha256 is not None and sha256_feature_list(exp) != expected_sha256:
        raise ValueError("Feature manifest SHA-256 does not match its feature list")
    counts = Counter(act)
    dups = sorted([g for g, c in counts.items() if c > 1])
    if dups:
        raise ValueError(f"Input features contain duplicate gene names: {dups[:10]}")
    if len(act) != len(exp):
        raise ValueError(
            f"Feature-count mismatch: model expects {len(exp)} features, input has {len(act)}."
        )
    if set(act) != set(exp):
        missing = sorted(set(exp) - set(act))
        extra = sorted(set(act) - set(exp))
        raise ValueError(
            f"Feature-name mismatch: missing={missing[:10]} (n={len(missing)}), extra={extra[:10]} (n={len(extra)})."
        )
    if strict_order and act != exp:
        first = next(i for i, (a, b) in enumerate(zip(exp, act)) if a != b)
        raise ValueError(
            f"Feature-order mismatch at index {first}: expected {exp[first]!r}, got {act[first]!r}. "
            "Re-order input columns to the checkpoint feature manifest."
        )
    return {"n_features": len(act), "sha256": sha256_feature_list(act), "status": "ok"}


def build_feature_exclusion_provenance(
    input_genes: Sequence[str],
    output_genes: Sequence[str],
    *,
    exclusion_enabled: bool = True,
    marker_genes: Sequence[str] = EXHAUSTION_MARKER_GENES,
) -> dict[str, Any]:
    """Record candidate/matched/removed/absent/remaining label genes and feature hashes."""
    inp = [str(g) for g in input_genes]
    out = [str(g) for g in output_genes]
    candidates = list(map(str, marker_genes))
    matched = sorted(set(candidates) & set(inp))
    originally_absent = sorted(set(candidates) - set(inp))
    removed = sorted(set(inp) - set(out)) if exclusion_enabled else []
    remaining = sorted(set(candidates) & set(out))
    removed_marker = sorted(set(removed) & set(candidates))
    if exclusion_enabled:
        status = "enabled_removed_all_matched" if (not remaining and set(removed_marker) == set(matched)) else (
            "enabled_but_remaining_present" if remaining else "enabled_partial_removal"
        )
    else:
        status = "disabled_not_removed"
    return {
        "exclusion_enabled": bool(exclusion_enabled),
        "candidate_exclusion_genes": candidates,
        "matched_genes_present_in_input": matched,
        "originally_absent_genes": originally_absent,
        "removed_genes": removed_marker if exclusion_enabled else [],
        "remaining_matched_genes_in_output": remaining,
        "n_candidate": len(candidates),
        "n_matched": len(matched),
        "n_originally_absent": len(originally_absent),
        "n_removed": len(removed_marker) if exclusion_enabled else 0,
        "n_remaining_matched": len(remaining),
        "feature_count_before": len(inp),
        "feature_count_after": len(out),
        "feature_sha256_before": sha256_feature_list(inp),
        "feature_sha256_after": sha256_feature_list(out),
        "status": status,
        "provenance_version": FEATURE_MANIFEST_VERSION,
    }
