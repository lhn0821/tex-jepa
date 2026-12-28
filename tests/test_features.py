"""Feature manifest, exclusion provenance and input-contract helper tests."""

from __future__ import annotations

import json
from pathlib import Path

import anndata as ad
import pytest

from tests.test_data_isolation import _make_prep_fixtures, _run_prep
from texjepa.data.constants import EXHAUSTION_MARKER_GENES
from texjepa.data.features import (
    build_feature_exclusion_provenance,
    build_feature_manifest,
    sha256_feature_list,
    validate_feature_manifest,
)

ROOT = Path(__file__).resolve().parent.parent


def test_exclusion_provenance_enabled_vs_disabled():
    inp = list(EXHAUSTION_MARKER_GENES) + [f"G{i}" for i in range(20)]
    out_enabled = [g for g in inp if g not in EXHAUSTION_MARKER_GENES]
    p_en = build_feature_exclusion_provenance(inp, out_enabled, exclusion_enabled=True)
    assert p_en["exclusion_enabled"] is True
    assert p_en["status"] == "enabled_removed_all_matched"
    assert p_en["n_matched"] == 16 and p_en["n_removed"] == 16 and p_en["n_remaining_matched"] == 0
    assert p_en["removed_genes"] == sorted(EXHAUSTION_MARKER_GENES)
    assert p_en["feature_count_before"] == 36 and p_en["feature_count_after"] == 20
    assert p_en["feature_sha256_before"] != p_en["feature_sha256_after"]
    # disabled: nothing removed, all matched markers remain in output
    p_dis = build_feature_exclusion_provenance(inp, inp, exclusion_enabled=False)
    assert p_dis["status"] == "disabled_not_removed"
    assert p_dis["n_removed"] == 0 and p_dis["removed_genes"] == []
    assert p_dis["n_remaining_matched"] == 16
    # markers partially absent from input
    p_abs = build_feature_exclusion_provenance(["PDCD1", "G1", "G2"], ["G1", "G2"], exclusion_enabled=True)
    assert p_abs["n_matched"] == 1 and p_abs["n_originally_absent"] == 15
    assert p_abs["removed_genes"] == ["PDCD1"]


def test_manifest_builder_and_validator_errors():
    feats = ["A", "B", "C", "D"]
    m = build_feature_manifest(feats)
    assert m["n_features"] == 4 and m["sha256"] == sha256_feature_list(feats)
    assert validate_feature_manifest(feats, feats, m["sha256"])["status"] == "ok"
    with pytest.raises(ValueError, match="Feature-order mismatch"):
        validate_feature_manifest(feats, ["A", "C", "B", "D"], m["sha256"])
    with pytest.raises(ValueError, match="Feature-count mismatch"):
        validate_feature_manifest(feats, ["A", "B", "C"])
    with pytest.raises(ValueError, match="duplicate"):
        validate_feature_manifest(feats, ["A", "A", "B", "C"])
    with pytest.raises(ValueError, match="Feature-name mismatch"):
        validate_feature_manifest(feats, ["A", "B", "C", "Z"])
    with pytest.raises(ValueError, match="SHA-256"):
        validate_feature_manifest(feats, feats, "deadbeef")


def test_prep_provenance_enabled_and_disabled(tmp_path):
    h5ad_path, _, meta_path = _make_prep_fixtures(tmp_path)
    r = _run_prep(tmp_path, h5ad_path, meta_path, "out_rev", [])
    assert r.returncode == 0, r.stderr[-2000:]
    out = tmp_path / "out_rev"
    s = json.loads((out / "summary.json").read_text())
    prov = s["feature_exclusion_provenance"]
    assert prov["status"] == "enabled_removed_all_matched"
    assert prov["exclusion_enabled"] is True and prov["n_removed"] == 16 and prov["n_remaining_matched"] == 0
    assert s["excluded_label_genes"] == prov["removed_genes"]
    manifest_file = out / "feature_manifest.json"
    assert manifest_file.exists()
    manifest = json.loads(manifest_file.read_text())
    train = ad.read_h5ad(out / "train.h5ad", backed="r")
    assert manifest["features"] == list(map(str, train.var_names))
    assert manifest["sha256"] == sha256_feature_list(manifest["features"])
    assert s["feature_manifest"]["sha256"] == manifest["sha256"]
    assert train.uns["texjepa_prep"]["feature_sha256"] == manifest["sha256"]
    # disabled exclusion must NOT report genes as removed
    r2 = _run_prep(tmp_path, h5ad_path, meta_path, "out_noex", ["--no-exclude-label-genes"])
    assert r2.returncode == 0, r2.stderr[-2000:]
    s2 = json.loads((tmp_path / "out_noex" / "summary.json").read_text())
    prov2 = s2["feature_exclusion_provenance"]
    assert prov2["exclusion_enabled"] is False
    assert prov2["status"] == "disabled_not_removed"
    assert prov2["n_removed"] == 0 and prov2["removed_genes"] == []
    assert prov2["n_remaining_matched"] == 16
    assert s2["excluded_label_genes"] == [], "no-exclude run must not record candidate markers as excluded"
