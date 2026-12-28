#!/usr/bin/env python3
"""Read-only preflight checks for the public benchmark pipeline.

This script **never writes or modifies any file, dataset, checkpoint or result**.
It inspects the current machine and reports missing files, broken configuration
paths, feature-order / input-contract mismatches, and protocol settings with
actionable messages. Exit code is 0 when no blocking issue is found and 1 when
at least one blocker exists (warnings do not fail).

Modes
-----
* ``quick_demo``          synthetic CPU demo prerequisites
* ``original_protocol``   legacy reference protocol (authorized raw data + checkpoint)
* ``revised_protocol``    split-first / train-only / input-contract protocol

Examples
--------
    python scripts/preflight_real_data.py --mode quick_demo
    python scripts/preflight_real_data.py --mode revised_protocol --json
    python scripts/preflight_real_data.py --mode original_protocol --raw-dir data/tmeatlas_raw
    python scripts/preflight_real_data.py --mode revised_protocol \
        --config configs/benchmark/tmeatlas_v6_revised.json --data-dir data/tmeatlas_revised
"""

from __future__ import annotations

import argparse
import gzip
import importlib.metadata
import importlib.util
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

PREFLIGHT_VERSION = "1.0.0rc1"
CORE_PACKAGES = [
    ("numpy", "numpy"),
    ("scipy", "scipy"),
    ("sklearn", "scikit-learn"),
    ("torch", "torch"),
    ("pandas", "pandas"),
    ("anndata", "anndata"),
    ("h5py", "h5py"),
]
DEMO_PACKAGES = CORE_PACKAGES + [("matplotlib", "matplotlib")]

COMMON_SCRIPTS = [
    "scripts/prep_tmeatlas.py",
    "scripts/prep_external.py",
    "scripts/train.py",
    "scripts/eval.py",
    "scripts/eval_transfer_probe.py",
    "scripts/eval_subtype.py",
    "scripts/export_train_gene_stats.py",
    "scripts/preflight_real_data.py",
    "scripts/verify_release.py",
]
EXTERNAL_RAW = [
    "GSE115978_counts.csv.gz",
    "GSE115978_cell.annotations.csv.gz",
    "GSE253352_Bx_integrated.rawcounts.csv.gz",
    "GSE253352_Bx_integrated.metadata.csv.gz",
]
EXTERNAL_PREPARED = [
    "gse115978.h5ad",
    "gse253352.h5ad",
    "gse253352_markers.csv.gz",
    "gse253352_meta_plus.csv.gz",
]


class Checks:
    """Collect structured check results."""

    def __init__(self) -> None:
        self.items: list[dict[str, Any]] = []

    def add(self, check_id: str, severity: str, message: str, action: str | None = None,
            details: dict[str, Any] | None = None) -> None:
        assert severity in {"ok", "warning", "blocker", "skipped"}
        entry: dict[str, Any] = {"id": check_id, "severity": severity, "message": message}
        if action:
            entry["action"] = action
        if details:
            entry["details"] = details
        self.items.append(entry)

    def has_blocker(self) -> bool:
        return any(i["severity"] == "blocker" for i in self.items)

    def counts(self) -> dict[str, int]:
        counts = {"ok": 0, "warning": 0, "blocker": 0, "skipped": 0}
        for item in self.items:
            counts[item["severity"]] += 1
        return counts


def _resolve(path: str | Path | None, root: Path) -> Path | None:
    if path is None or str(path) == "":
        return None
    p = Path(path)
    return p if p.is_absolute() else root / p


def _package_status(module: str) -> dict[str, Any]:
    spec = importlib.util.find_spec(module)
    if spec is None:
        return {"module": module, "available": False, "version": None}
    dist = {"sklearn": "scikit-learn", "h5py": "h5py"}.get(module, module)
    try:
        version = importlib.metadata.version(dist)
    except importlib.metadata.PackageNotFoundError:
        version = "unknown"
    return {"module": module, "available": True, "version": version}


def check_environment(checks: Checks, packages: list[tuple[str, str]], mode: str) -> None:
    results = [_package_status(mod) for mod, _ in packages]
    missing = [r for r in results if not r["available"]]
    if missing:
        names = ", ".join(r["module"] for r in missing)
        checks.add(
            "python_packages", "blocker",
            f"Missing Python packages: {names}",
            action='Create a local venv and run: pip install -e ".[dev]" (or ".[full]" for reports/figures)',
            details={"packages": results},
        )
    else:
        checks.add("python_packages", "ok", "All required Python packages are importable", details={"packages": results})
    try:
        import texjepa
        checks.add("texjepa_import", "ok", f"texjepa importable (version {getattr(texjepa, '__version__', 'unknown')})")
    except Exception as exc:  # pragma: no cover - environment specific
        checks.add(
            "texjepa_import", "blocker", f"Cannot import texjepa: {exc}",
            action='Install the local package from the repository root: pip install -e ".[dev]"',
        )
    if mode == "quick_demo" and not missing:
        checks.add("demo_resources", "ok", "Quick demo requires CPU only; no raw data, checkpoint or GPU needed")
    elif mode != "quick_demo":
        checks.add("compute_note", "warning",
                   "Full real-data reproduction requires GPU/high-memory compute (see docs/reproducibility.md). "
                   "Preflight only inspects files; it does not verify GPU availability.",
                   action="Check GPU memory and disk space on the intended compute machine before training.")


def check_common_files(checks: Checks, root: Path, mode: str) -> None:
    if mode == "quick_demo":
        needed = [
            "examples/quickstart.py", "configs/default.json", "configs/demo.json",
            "scripts/make_demo_data.py", "scripts/analysis/public_benchmark_summary.py",
            "scripts/analysis/representation_diagnostics.py", "scripts/visualization/generate_assets.py",
        ]
    else:
        needed = COMMON_SCRIPTS
    missing = [rel for rel in needed if not (root / rel).is_file()]
    if missing:
        checks.add("repo_entrypoints", "blocker", f"Missing required repository files: {missing}",
                   action="Run preflight from a complete git checkout of the repository.")
    else:
        checks.add("repo_entrypoints", "ok", f"All {len(needed)} required repository files are present")
    if mode != "quick_demo":
        for rel in ("docs/reproducibility.md", "docs/datasets.md"):
            if not (root / rel).is_file():
                checks.add("reproduction_docs", "warning", f"Documentation file missing: {rel}")


def validate_summary(summary: Any, checks: Checks, check_id: str, require_revised: bool = False) -> None:
    if not isinstance(summary, dict):
        checks.add(check_id, "blocker", "summary.json is not a JSON object")
        return
    required = ["n_cells", "n_genes", "n_patients", "n_cd8_cells", "cell_type_counts", "splits"]
    missing = [k for k in required if k not in summary]
    if missing:
        checks.add(check_id, "blocker", f"summary.json missing required fields: {missing}")
        return
    errors = []
    ctc = summary["cell_type_counts"]
    if not isinstance(ctc, dict) or sum(int(v) for v in ctc.values()) != int(summary["n_cells"]):
        errors.append("sum(cell_type_counts) != n_cells")
    splits = summary["splits"]
    if not isinstance(splits, dict) or not all(k in splits for k in ("train", "val", "test")):
        errors.append("splits must contain train/val/test")
    else:
        sets = {}
        for k in ("train", "val", "test"):
            sp = splits[k]
            pats = sp.get("patients") if isinstance(sp, dict) else None
            if pats is None:
                errors.append(f"splits.{k}.patients missing")
                continue
            sets[k] = set(map(str, pats))
            if isinstance(sp, dict) and "n_patients" in sp and int(sp["n_patients"]) != len(sets[k]):
                errors.append(f"splits.{k}.n_patients != len(patients)")
        if len(sets) == 3:
            if not (sets["train"].isdisjoint(sets["val"]) and sets["train"].isdisjoint(sets["test"])
                    and sets["val"].isdisjoint(sets["test"])):
                errors.append("train/val/test group sets overlap")
            union = sets["train"] | sets["val"] | sets["test"]
            if len(union) != int(summary["n_patients"]):
                errors.append(f"split union size {len(union)} != n_patients {summary['n_patients']}")
        details_splits = {k: len(v) for k, v in sets.items()}
    if errors:
        checks.add(check_id, "blocker", f"summary.json consistency errors: {'; '.join(errors)}",
                   action="Re-run preprocessing into a new output directory and inspect summary.json.")
        return
    details = {
        "n_cells": summary["n_cells"], "n_genes": summary["n_genes"], "n_patients": summary["n_patients"],
        "n_cd8_cells": summary["n_cd8_cells"], "split_groups": details_splits,
        "preprocessing_protocol": summary.get("preprocessing_protocol"),
        "label_method": summary.get("label_method"),
    }
    checks.add(check_id, "ok", f"summary.json consistent (cells={summary['n_cells']}, genes={summary['n_genes']}, "
               f"groups={summary['n_patients']}, split groups={details_splits})", details=details)
    if require_revised:
        problems = []
        if summary.get("preprocessing_protocol") != "revised":
            problems.append(f"preprocessing_protocol={summary.get('preprocessing_protocol')!r} (expected 'revised')")
        if summary.get("split_fit_order") != "split_first":
            problems.append(f"split_fit_order={summary.get('split_fit_order')!r} (expected 'split_first')")
        if summary.get("hvg_fit_split") != "train":
            problems.append(f"hvg_fit_split={summary.get('hvg_fit_split')!r} (expected 'train')")
        label_method = str(summary.get("label_method", ""))
        if not label_method.startswith("revised"):
            problems.append(f"label_method={label_method!r} (expected revised*)")
        label_meta = summary.get("label_metadata") or {}
        if label_meta.get("fit_split") != "train":
            problems.append(f"label_metadata.fit_split={label_meta.get('fit_split')!r} (expected 'train')")
        if problems:
            checks.add("revised_summary_protocol", "blocker",
                       "Prepared data were not produced with the revised protocol: " + "; ".join(problems),
                       action="Run scripts/prep_tmeatlas.py without --legacy-preprocessing into a NEW output dir.")
    else:
        if summary.get("preprocessing_protocol") in (None, "legacy"):
            checks.add("legacy_preprocessing_warning", "warning",
                       "Legacy/unknown preprocessing protocol: HVG selection and label ranking were fitted before "
                       "the group split in the legacy reference protocol (transductive). Results are legacy-benchmark only.",
                       action="Use revised_protocol mode (prep_tmeatlas.py default) for new experiments.")
        if summary.get("excluded_label_genes") == [] and not summary.get("feature_exclusion_provenance"):
            checks.add("historical_feature_exclusion", "warning",
                       "Feature exclusion provenance is missing: summary records excluded_label_genes=[] and no "
                       "feature-exclusion provenance or manifest (see docs/reproducibility.md).")


def validate_gene_modules_payload(payload: Any, expected_n: int | None = None) -> tuple[dict[str, Any], list[str]]:
    """Validate gene-module JSON (list of lists of positional integer indices)."""
    errors: list[str] = []
    if not isinstance(payload, list) or not payload:
        return {}, ["gene_modules.json must be a non-empty list of module index lists"]
    flat: list[int] = []
    sizes: list[int] = []
    for i, mod in enumerate(payload):
        if not isinstance(mod, list) or not mod:
            errors.append(f"module {i} is not a non-empty list")
            continue
        if any(not isinstance(x, int) or isinstance(x, bool) or x < 0 for x in mod):
            errors.append(f"module {i} contains non-integer/negative indices")
            continue
        flat.extend(mod)
        sizes.append(len(mod))
    counts = Counter(flat)
    duplicates = sorted(k for k, v in counts.items() if v > 1)
    if duplicates:
        errors.append(f"duplicate positional indices across/within modules: {duplicates[:10]} (n={len(duplicates)})")
    unique = set(flat)
    n_expected = (max(flat) + 1) if flat else 0
    if unique != set(range(n_expected)):
        missing = sorted(set(range(n_expected)) - unique)
        errors.append(f"indices do not cover 0..{n_expected - 1} contiguously (missing={missing[:10]}, n={len(missing)})")
    if expected_n is not None and n_expected != int(expected_n):
        errors.append(f"feature-count mismatch: gene modules cover {n_expected} features but data/features have {expected_n}")
    info = {
        "n_modules": len(payload),
        "n_indices_total": len(flat),
        "n_unique_indices": len(unique),
        "expected_n_features": n_expected,
        "module_size_min": min(sizes) if sizes else None,
        "module_size_max": max(sizes) if sizes else None,
        "duplicates": duplicates[:10],
        "no_gene_names": True,
    }
    return info, errors


def validate_feature_manifest_payload(payload: Any, actual_features: list[str] | None) -> tuple[dict[str, Any], list[str]]:
    errors: list[str] = []
    if not isinstance(payload, dict):
        return {}, ["feature_manifest.json is not a JSON object"]
    features = payload.get("features")
    if not isinstance(features, list) or not features:
        return {}, ["feature_manifest.json missing ordered 'features' list"]
    features = [str(g) for g in features]
    try:
        from texjepa.data.features import sha256_feature_list, validate_feature_manifest
    except Exception as exc:  # pragma: no cover
        return {}, [f"cannot import texjepa.data.features: {exc}"]
    computed = sha256_feature_list(features)
    if payload.get("n_features") != len(features):
        errors.append(f"manifest n_features={payload.get('n_features')} != len(features)={len(features)}")
    if payload.get("duplicates"):
        errors.append(f"manifest records duplicate features: {payload['duplicates'][:5]}")
    if payload.get("sha256") and payload["sha256"] != computed:
        errors.append("manifest sha256 does not match its ordered feature list")
    if actual_features is not None:
        try:
            validate_feature_manifest(features, actual_features, payload.get("sha256"), strict_order=True)
        except ValueError as exc:
            errors.append(f"H5AD features do not match feature manifest: {exc}")
    info = {
        "n_features": len(features),
        "sha256": computed,
        "manifest_sha256": payload.get("sha256"),
        "preprocessing_protocol": payload.get("preprocessing_protocol"),
        "hvg_fit_split": payload.get("hvg_fit_split"),
        "label_method": payload.get("label_method"),
    }
    return info, errors


def _read_h5ad_meta(path: Path) -> tuple[list[str] | None, int | None, dict[str, Any], str | None]:
    """Read H5AD var_names (and small metadata) in backed read-only mode."""
    try:
        import anndata as ad
    except Exception as exc:  # pragma: no cover
        return None, None, {}, f"anndata import failed: {exc}"
    try:
        adata = ad.read_h5ad(path, backed="r")
    except Exception as exc:
        return None, None, {}, f"cannot open H5AD {path}: {exc}"
    try:
        names = [str(g) for g in adata.var_names]
        n_obs = int(adata.n_obs)
        uns: dict[str, Any] = {}
        try:
            for key in ("texjepa_prep", "feature_sha256", "feature_manifest_version",
                        "label_genes_present_in_exported_features", "external_source"):
                if key in adata.uns:
                    val = adata.uns[key]
                    if key == "texjepa_prep":
                        try:
                            val = json.loads(str(val)) if isinstance(val, (str, bytes)) else dict(val)
                        except Exception:
                            val = {"unparsed": True}
                    uns[key] = val
        except Exception:
            pass
        return names, n_obs, uns, None
    finally:
        try:
            adata.file.close()
        except Exception:
            pass


def check_gene_modules_file(path: Path, checks: Checks, check_id: str, expected_n: int | None,
                            root: Path, config_path_value: str | None = None) -> None:
    if not path.is_file():
        hint = "Provide masking.module_genes_path or pass --gene-modules."
        if config_path_value:
            hint = (f"Place the positional-index gene-module JSON at the configured path or pass --gene-modules "
                    f"(config currently references: {config_path_value}).")
        checks.add(check_id, "blocker", f"Gene modules file not found: {path}", action=hint)
        return
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        checks.add(check_id, "blocker", f"Cannot parse gene modules JSON {path}: {exc}")
        return
    info, errors = validate_gene_modules_payload(payload, expected_n=expected_n)
    if errors:
        checks.add(
            check_id, "blocker", f"Gene modules validation failed: {'; '.join(errors)}",
            action="Regenerate/validate gene_modules.json; modules must be non-overlapping positional indices "
                   "covering 0..n_features-1 exactly. Never guess the mapping.",
            details=info,
        )
        return
    msg = (f"Gene modules valid: {info['n_modules']} modules, {info['n_unique_indices']} unique indices "
           f"covering 0..{info['expected_n_features'] - 1}, sizes "
           f"{info['module_size_min']}–{info['module_size_max']} (positional indices only, no gene names)")
    checks.add(check_id, "ok", msg, details={**info, "path": str(path)})


# --------------------------------------------------------------------------- #
# Real-data protocol checks (original and revised)
# --------------------------------------------------------------------------- #
def check_config(checks: Checks, config_path: Path, mode: str) -> tuple[dict[str, Any] | None, str | None]:
    if not config_path.is_file():
        checks.add("config_file", "blocker", f"Config not found: {config_path}",
                   action="Use configs/benchmark/tmeatlas_v6_revised.json or pass --config with a local config path.")
        return None, None
    try:
        cfg = json.loads(config_path.read_text(encoding="utf-8"))
        from texjepa.config import ConfigError, validate_config
        try:
            validate_config(cfg)
        except ConfigError as exc:
            checks.add("config_file", "blocker", f"Config validation failed ({config_path}): {exc}")
            return cfg, None
    except Exception as exc:
        checks.add("config_file", "blocker", f"Cannot read/validate config {config_path}: {exc}")
        return None, None
    data = cfg.get("data", {})
    masking = cfg.get("masking", {})
    eval_cfg = cfg.get("eval", {})
    checks.add("config_file", "ok", f"Config loaded and validated: {config_path}", details={
        "split_mode": data.get("split_mode"), "already_lognormalized": data.get("already_lognormalized", False),
        "deterministic_eval": data.get("deterministic_eval", eval_cfg.get("deterministic_eval", False)),
        "preprocessing_protocol": data.get("preprocessing_protocol"),
        "module_genes_path": masking.get("module_genes_path"),
        "n_bootstrap": eval_cfg.get("n_bootstrap", 0),
    })
    if mode == "revised_protocol":
        problems = []
        if data.get("split_mode") != "none":
            problems.append(f"data.split_mode={data.get('split_mode')!r} (expected 'none': train/val/test are pre-split files)")
        if data.get("exclude_label_genes", True) is not False:
            problems.append("data.exclude_label_genes must be false (label genes were already excluded during revised preprocessing)")
        if int(data.get("hvg_top", 3000)) != 0:
            problems.append("data.hvg_top must be 0 (no HVG re-selection at load time)")
        if data.get("already_lognormalized", False) is not True:
            problems.append("data.already_lognormalized must be true (preprocessed H5AD is already log1p CP10K)")
        if data.get("preprocessing_protocol") != "revised":
            problems.append(f"data.preprocessing_protocol={data.get('preprocessing_protocol')!r} (expected 'revised')")
        if problems:
            checks.add("revised_config_consistency", "blocker",
                       "Config does not satisfy revised protocol: " + "; ".join(problems),
                       action="Use configs/benchmark/tmeatlas_v6_revised.json or align the data section with revised preprocessing.")
        else:
            checks.add("revised_config_consistency", "ok", "Config satisfies revised protocol data settings")
        if not bool(data.get("deterministic_eval", eval_cfg.get("deterministic_eval", False))):
            checks.add("revised_eval_determinism", "warning",
                       "deterministic_eval is disabled; evaluation masks are sampled randomly per cell.",
                       action="Set data.deterministic_eval=true and eval.deterministic_eval=true for reproducible embeddings.")
        if int(eval_cfg.get("n_bootstrap", 0)) < 200:
            checks.add("revised_bootstrap", "warning",
                       f"eval.n_bootstrap={eval_cfg.get('n_bootstrap', 0)} (<200); group-level uncertainty will be weak/absent.",
                       action="Set eval.n_bootstrap >= 1000 and record bootstrap_seed.")
    else:
        if data.get("already_lognormalized", False) is False:
            checks.add("legacy_double_log_normalization", "warning",
                       "already_lognormalized=false reproduces legacy v0.3 double log1p(CP10K) normalization; "
                       "this is intentional only for Original Protocol reproduction.",
                       action="For new experiments use already_lognormalized=true (or revised config).")
        if not bool(data.get("deterministic_eval", eval_cfg.get("deterministic_eval", False))):
            checks.add("legacy_eval_mask_stochastic", "warning",
                       "deterministic_eval=false: evaluation masks are random (legacy v0.3 behaviour).",
                       action="Set deterministic_eval=true for new experiments; keep false only to reproduce legacy.")
        if int(eval_cfg.get("n_bootstrap", 0)) == 0:
            checks.add("legacy_no_bootstrap_ci", "warning",
                       "eval.n_bootstrap not set: legacy protocol reports point estimates without group bootstrap CI.",
                       action="Set eval.n_bootstrap >= 1000 for new/revised experiments.")
    return cfg, masking.get("module_genes_path")


def check_raw_tmeatlas(checks: Checks, root: Path, raw_dir: Path, counts: Path | None, meta: Path | None) -> None:
    counts_p = counts or (raw_dir / "tme_atlas_human_counts.h5")
    meta_p = meta or (raw_dir / "tme_atlas_human_metadata.csv.gz")
    missing = []
    for label, p in (("counts", counts_p), ("metadata", meta_p)):
        if not p.is_file() or p.stat().st_size == 0:
            missing.append(f"{label}: {p}")
    if missing:
        checks.add(
            "raw_tmeatlas_inputs", "blocker", f"Missing TMEAtlas raw inputs: {'; '.join(missing)}",
            action="Download TMEAtlas files per docs/datasets.md into a local raw directory (not in git) and pass "
                   "--raw-dir/--counts/--meta. Then run: python scripts/prep_tmeatlas.py --input-dir <raw> --inspect",
            details={"counts": str(counts_p), "metadata": str(meta_p), "raw_dir": str(raw_dir)},
        )
    else:
        checks.add("raw_tmeatlas_inputs", "ok", "TMEAtlas raw counts and metadata files are present", details={
            "counts": str(counts_p), "metadata": str(meta_p),
            "counts_bytes": counts_p.stat().st_size, "metadata_bytes": meta_p.stat().st_size,
        })
        # Lightweight metadata header check (first line only, read-only)
        try:
            with gzip.open(meta_p, "rt", encoding="utf-8", errors="replace") as fh:
                header = fh.readline().strip().split(",")
            checks.add("raw_metadata_header", "ok", f"Metadata header readable ({len(header)} columns)",
                       details={"columns": header[:20]})
        except Exception as exc:
            checks.add("raw_metadata_header", "warning", f"Could not read gzipped metadata header: {exc}")


def check_prepared_data(checks: Checks, root: Path, data_dir: Path, mode: str) -> tuple[list[str] | None, int | None]:
    """Validate split H5ADs and feature manifest; return actual feature names if readable."""
    files = {split: data_dir / f"{split}.h5ad" for split in ("train", "val", "test")}
    missing = [f"{split}: {p}" for split, p in files.items() if not p.is_file() or p.stat().st_size == 0]
    if missing:
        checks.add(
            "prepared_split_h5ads", "blocker", f"Missing prepared split H5AD files: {'; '.join(missing)}",
            action="Run scripts/prep_tmeatlas.py into a NEW output directory (data-dir) and verify summary.json; "
                   "write to a new output directory and do not overwrite existing prepared data. "
                   "Use --legacy-preprocessing only for the original protocol.",
        )
    else:
        checks.add("prepared_split_h5ads", "ok", f"train/val/test H5AD files present in {data_dir}")

    summary_path = data_dir / "summary.json"
    summary = None
    expected_n = None
    if not summary_path.is_file():
        checks.add("prepared_summary", "blocker", f"Missing preprocessing summary: {summary_path}",
                   action="Re-run scripts/prep_tmeatlas.py; summary.json is required to verify counts/splits.")
    else:
        try:
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            validate_summary(summary, checks, "prepared_summary", require_revised=(mode == "revised_protocol"))
            expected_n = int(summary.get("n_genes")) if "n_genes" in summary else None
        except Exception as exc:
            checks.add("prepared_summary", "blocker", f"Cannot parse {summary_path}: {exc}")

    actual_features: list[str] | None = None
    meta_errors = []
    per_split_meta: dict[str, dict[str, Any]] = {}
    if not missing:
        for split, p in files.items():
            names, n_obs, uns, err = _read_h5ad_meta(p)
            if err:
                meta_errors.append(f"{split}: {err}")
                continue
            per_split_meta[split] = {"n_obs": n_obs, "n_genes": len(names) if names else None,
                                     "has_texjepa_prep_uns": "texjepa_prep" in uns}
            if split == "train":
                actual_features = names
            elif actual_features is not None and names != actual_features:
                meta_errors.append(f"{split}.h5ad var_names/order differ from train.h5ad")
            prep = uns.get("texjepa_prep") if isinstance(uns.get("texjepa_prep"), dict) else {}
            if isinstance(prep, dict) and prep.get("preprocessing_protocol") and prep["preprocessing_protocol"] != (
                    "revised" if mode == "revised_protocol" else prep["preprocessing_protocol"]):
                if mode == "revised_protocol":
                    meta_errors.append(f"{split}.uns.texjepa_prep.preprocessing_protocol={prep.get('preprocessing_protocol')!r}")
        if meta_errors:
            checks.add("prepared_h5ad_metadata", "blocker",
                       f"Prepared H5AD validation failed: {'; '.join(meta_errors)}",
                       action="Ensure train/val/test were exported together from the same preprocessing run.")
        else:
            checks.add("prepared_h5ad_metadata", "ok",
                       f"train/val/test H5AD feature names/order are identical ({len(actual_features or [])} features)",
                       details={"splits": per_split_meta})

    if actual_features is not None and expected_n is not None and len(actual_features) != expected_n:
        checks.add("feature_count_consistency", "blocker",
                   f"H5AD feature count {len(actual_features)} != summary n_genes {expected_n}")
    n_for_modules = len(actual_features) if actual_features is not None else expected_n

    manifest_path = data_dir / "feature_manifest.json"
    manifest_sha = None
    if manifest_path.is_file():
        try:
            payload = json.loads(manifest_path.read_text(encoding="utf-8"))
            info, errors = validate_feature_manifest_payload(payload, actual_features)
            if errors:
                checks.add("feature_manifest", "blocker", f"Feature manifest validation failed: {'; '.join(errors)}",
                           action="Regenerate data with the current split-first preprocessing; do not reuse mismatched feature order.",
                           details=info)
            else:
                manifest_sha = info["sha256"]
                checks.add("feature_manifest", "ok",
                           f"feature_manifest.json valid (n_features={info['n_features']}, sha256={info['sha256'][:16]}…)",
                           details={**info, "path": str(manifest_path)})
                if mode == "revised_protocol":
                    prov = payload.get("feature_exclusion_provenance") or {}
                    if not payload.get("preprocessing_protocol") or payload.get("preprocessing_protocol") != "revised":
                        checks.add("feature_manifest_protocol", "blocker",
                                   "feature_manifest.preprocessing_protocol is not 'revised'",
                                   action="Re-run revised preprocessing into a new data directory.")
                    if not prov or "removed_genes" not in prov or "status" not in prov:
                        checks.add("feature_exclusion_provenance", "blocker",
                                   "feature_manifest is missing label-gene exclusion provenance",
                                   action="Re-run scripts/prep_tmeatlas.py so feature_exclusion_provenance is written.")
                    elif prov.get("n_matched", 0) > 0 and (prov.get("remaining_matched_genes_in_output")
                                                           or prov.get("status") != "enabled_removed_all_matched"):
                        checks.add("feature_exclusion_provenance", "blocker",
                                   f"Label-gene exclusion incomplete: status={prov.get('status')!r}, "
                                   f"remaining={prov.get('remaining_matched_genes_in_output')}",
                                   action="Re-run preprocessing without --no-exclude-label-genes.")
                    else:
                        checks.add("feature_exclusion_provenance", "ok",
                                   f"Label-gene exclusion provenance present (status={prov.get('status')}, "
                                   f"matched={prov.get('n_matched')}, removed={prov.get('n_removed')})", details=prov)
        except Exception as exc:
            checks.add("feature_manifest", "blocker", f"Cannot parse {manifest_path}: {exc}")
    else:
        if mode == "revised_protocol":
            checks.add("feature_manifest", "blocker", f"Missing feature manifest: {manifest_path}",
                       action="Run scripts/prep_tmeatlas.py; revised protocol requires feature_manifest.json.")
        else:
            checks.add("feature_manifest", "warning",
                       f"No feature_manifest.json at {manifest_path}: legacy data do not record ordered feature names; "
                       "input order can only be checked against a checkpoint contract (if present).")
    if mode == "revised_protocol":
        for split, p in files.items():
            if not p.is_file():
                continue
            _, _, uns, err = _read_h5ad_meta(p)
            if err:
                continue
            sha = uns.get("feature_sha256")
            if manifest_sha and sha and sha != manifest_sha:
                checks.add("h5ad_uns_feature_hash", "blocker",
                           f"{split}.h5ad uns feature_sha256 does not match feature_manifest.json")
    return actual_features, n_for_modules


def check_train_stats(checks: Checks, data_dir: Path, actual_features: list[str] | None,
                      ckpt_path: Path, ckpt_state: dict[str, Any] | None) -> None:
    stats_path = data_dir / "train_gene_stats.json"
    if not stats_path.is_file():
        action = (
            f"After training creates the checkpoint, run: python scripts/export_train_gene_stats.py "
            f"--ckpt {ckpt_path} --train-h5ad {data_dir / 'train.h5ad'} --out {stats_path}"
        )
        checks.add("train_gene_stats", "blocker",
                   f"Missing training gene statistics file: {stats_path} "
                   "(required by scripts/prep_external.py; produced AFTER training in dependency order)",
                   action=action)
        return
    try:
        stats = json.loads(stats_path.read_text(encoding="utf-8"))
        genes = [str(g) for g in stats["genes"]]
        mean = stats["mean"]
        std = stats["std"]
        errors = []
        if not (len(genes) == len(mean) == len(std)):
            errors.append(f"length mismatch genes={len(genes)}, mean={len(mean)}, std={len(std)}")
        if len(set(genes)) != len(genes):
            errors.append("duplicate gene names in train_gene_stats.json")
        if actual_features is not None and genes != actual_features:
            errors.append("genes/order in train_gene_stats.json do not match train.h5ad var_names")
        if errors:
            checks.add("train_gene_stats", "blocker",
                       f"train_gene_stats.json is invalid: {'; '.join(errors)}",
                       action="Re-export with scripts/export_train_gene_stats.py from the matching checkpoint and train.h5ad.")
            return
        details = {"n_genes": len(genes), "path": str(stats_path)}
        if ckpt_state is not None:
            dcfg = (ckpt_state.get("cfg") or {}).get("data", {})
            gm, gs = dcfg.get("gene_mean"), dcfg.get("gene_std")
            if gm is not None and gs is not None:
                try:
                    import numpy as np
                    diff = float(np.max(np.abs(np.asarray(mean, dtype=np.float64) - np.asarray(gm, dtype=np.float64))))
                    diff_std = float(np.max(np.abs(np.asarray(std, dtype=np.float64) - np.asarray(gs, dtype=np.float64))))
                    if len(gm) != len(genes) or diff > 1e-5 or diff_std > 1e-5:
                        checks.add("train_gene_stats", "blocker",
                                   "train_gene_stats.json mean/std differ from checkpoint cfg.data.gene_mean/gene_std "
                                   f"(max_abs_diff mean={diff:.3g}, std={diff_std:.3g})",
                                   action="Re-export from the exact checkpoint used for evaluation.")
                        return
                    details.update({"max_abs_diff_mean": diff, "max_abs_diff_std": diff_std})
                except Exception as exc:
                    details["compare_error"] = str(exc)
        checks.add("train_gene_stats", "ok",
                   f"train_gene_stats.json valid ({details['n_genes']} genes; matches train feature order"
                   + (" and checkpoint gene_mean/gene_std" if ckpt_state is not None else "") + ")",
                   details=details)
    except Exception as exc:
        checks.add("train_gene_stats", "blocker", f"Cannot read {stats_path}: {exc}")


def _inspect_checkpoint(ckpt_path: Path) -> tuple[dict[str, Any] | None, str | None]:
    try:
        import torch
    except Exception as exc:
        return None, f"torch import failed: {exc}"
    try:
        state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    except Exception as exc:
        return None, f"cannot load checkpoint {ckpt_path}: {exc}"
    if not isinstance(state, dict) or "model" not in state:
        return None, "checkpoint is not a Tex-JEPA state dict with 'model' and 'cfg'"
    return state, None


def check_checkpoint(checks: Checks, ckpt_path: Path, cfg: dict[str, Any] | None, mode: str,
                     actual_features: list[str] | None, manifest_sha: str | None) -> dict[str, Any] | None:
    if not ckpt_path.is_file() or ckpt_path.stat().st_size == 0:
        action = "Train first: python scripts/train.py --config <config> --tag <new_tag> --seed <seed> (requires prepared data + gene modules)."
        checks.add("checkpoint", "blocker", f"Checkpoint not found: {ckpt_path}", action=action)
        return None
    state, err = _inspect_checkpoint(ckpt_path)
    if err:
        checks.add("checkpoint", "blocker", f"Checkpoint invalid: {err}",
                   action="Provide a valid Tex-JEPA checkpoint produced by scripts/train.py.")
        return None
    dcfg = (state.get("cfg") or {}).get("data", {})
    gene_mean, gene_std = dcfg.get("gene_mean"), dcfg.get("gene_std")
    details: dict[str, Any] = {
        "path": str(ckpt_path), "has_gene_mean": bool(gene_mean), "has_gene_std": bool(gene_std),
        "has_input_contract": bool(state.get("input_contract")),
        "contract_version": (state.get("input_contract") or {}).get("contract_version"),
    }
    if gene_mean is None or gene_std is None:
        action = ("Retrain with data.standardize_genes=true on training split to store gene_mean/gene_std in the "
                  "checkpoint (split_mode='none' evaluation refuses to fit statistics on evaluation data).")
        sev = "blocker" if mode == "revised_protocol" else "blocker"
        checks.add("checkpoint_gene_stats", sev,
                   "Checkpoint has no cfg.data.gene_mean/gene_std; split_mode='none' evaluation cannot proceed", action=action)
    else:
        checks.add("checkpoint_gene_stats", "ok", "Checkpoint stores training gene_mean/gene_std",
                   details={"n_genes": len(gene_mean), "n_std": len(gene_std)})
        if actual_features is not None and len(gene_mean) != len(actual_features):
            checks.add("checkpoint_gene_stats", "blocker",
                       f"Checkpoint gene stats length {len(gene_mean)} != data features {len(actual_features)}")
    contract = state.get("input_contract")
    if not contract:
        if mode == "revised_protocol":
            checks.add("checkpoint_input_contract", "blocker",
                       "Revised checkpoint has no input_contract: ordered features cannot be verified",
                       action="Retrain with scripts/train.py (writes checkpoint['input_contract']) or attach a "
                              "verified contract to a NEW derived checkpoint via scripts/attach_input_contract.py.")
        else:
            checks.add("checkpoint_input_contract", "warning",
                       "LEGACY CHECKPOINT: no input feature contract; feature names/order cannot be verified. "
                       "Evaluation will label results legacy_unverified (see docs/reproducibility.md).",
                       action="Use scripts/attach_input_contract.py with a verified feature manifest to create a NEW derived "
                              "checkpoint if you can independently confirm the training feature list.")
    else:
        try:
            from texjepa.input_contract import REQUIRED_CONTRACT_FIELDS, validate_contract_against_input
            missing = [k for k in REQUIRED_CONTRACT_FIELDS if k not in contract]
            if missing:
                raise ValueError(f"missing contract fields {missing}")
            if actual_features is not None:
                validate_contract_against_input(contract, actual_features, cfg=None, allow_legacy_unverified=False)
            if manifest_sha and contract.get("feature_sha256") != manifest_sha:
                raise ValueError("contract feature_sha256 differs from feature_manifest.json sha256")
            if cfg is not None:
                sig = contract.get("model_signature", {})
                m = cfg.get("model", {})
                for key in ("hidden_dim", "latent_dim", "cell_layers", "tme_layers", "predictor_layers"):
                    if sig.get(key) != m.get(key):
                        raise ValueError(f"model architecture mismatch for {key}: checkpoint={sig.get(key)} config={m.get(key)}")
            if mode == "revised_protocol":
                if contract.get("preprocessing_protocol") != "revised":
                    raise ValueError(f"contract preprocessing_protocol={contract.get('preprocessing_protocol')!r} (expected 'revised')")
                if contract.get("standardize_stats_source") not in ("train_split", None, "unknown"):
                    raise ValueError(f"contract standardize_stats_source={contract.get('standardize_stats_source')!r}")
                if contract.get("standardize_stats_source") != "train_split":
                    checks.add("checkpoint_contract", "warning",
                               f"contract standardize_stats_source={contract.get('standardize_stats_source')!r} "
                               "(expected 'train_split')")
            checks.add("checkpoint_input_contract", "ok",
                       f"Input contract verified (version {contract.get('contract_version')}, "
                       f"{contract.get('feature_count')} ordered features, sha256={str(contract.get('feature_sha256'))[:16]}…)",
                       details={"preprocessing_protocol": contract.get("preprocessing_protocol"),
                                "standardize_stats_source": contract.get("standardize_stats_source"),
                                "feature_count": contract.get("feature_count")})
        except Exception as exc:
            checks.add("checkpoint_input_contract", "blocker", f"Input contract validation failed: {exc}",
                       action="Ensure the checkpoint was trained on the exact same ordered feature list; do not reorder columns silently.")
    checks.add("checkpoint", "ok", "Checkpoint loaded read-only and basic structure is valid", details=details)
    return state


def check_external_inputs(checks: Checks, root: Path, external_dir: Path, mode: str,
                          actual_features: list[str] | None, manifest_sha: str | None,
                          data_dir: Path) -> None:
    missing_raw = [n for n in EXTERNAL_RAW if not (external_dir / n).is_file()]
    missing_prep = [n for n in EXTERNAL_PREPARED if not (external_dir / n).is_file()]
    if missing_raw:
        checks.add("external_raw_inputs", "blocker",
                   f"Missing external raw files in {external_dir}: {missing_raw}",
                   action="Download GSE115978 and GSE253352 files from GEO into a local directory (see docs/datasets.md); "
                          "do not commit raw matrices.")
    else:
        checks.add("external_raw_inputs", "ok", "External raw count/metadata files are present")
    if missing_prep:
        checks.add("external_prepared_inputs", "blocker",
                   f"Missing external prepared files in {external_dir}: {missing_prep}",
                   action=(f"After B3 (export_train_gene_stats.py) produces {data_dir / 'train_gene_stats.json'}, run "
                           "scripts/prep_external.py for gse115978 and gse253352_bx into a NEW output directory, "
                           "then scripts/extract_gse253352_markers.py."))
    else:
        checks.add("external_prepared_inputs", "ok", "External prepared H5AD and CAR-T marker files are present")
    for name in ("gse115978.h5ad", "gse253352.h5ad"):
        p = external_dir / name
        if not p.is_file():
            continue
        names, n_obs, uns, err = _read_h5ad_meta(p)
        if err:
            checks.add("external_feature_alignment", "blocker", f"{name}: {err}")
            continue
        problems = []
        if actual_features is not None and names != actual_features:
            if names is not None and len(names) == len(actual_features) and set(names) == set(actual_features):
                problems.append("same gene set but different ORDER than train.h5ad")
            else:
                problems.append(f"var_names differ from train.h5ad (n={len(names) if names else None} vs {len(actual_features)})")
        if manifest_sha and uns.get("feature_sha256") and uns["feature_sha256"] != manifest_sha:
            problems.append("uns feature_sha256 does not match train feature_manifest.json")
        if problems:
            checks.add("external_feature_alignment", "blocker",
                       f"External file {name} feature-order validation failed: {'; '.join(problems)}",
                       action="Re-run scripts/prep_external.py with --train-stats exported from the SAME checkpoint/training panel.")
        else:
            checks.add("external_feature_alignment", "ok",
                       f"{name} features aligned with training panel ({len(names or [])} genes, n_cells={n_obs})")
    checks.add("external_independence", "warning",
               "External-cohort independence from TMEAtlas is NOT VERIFIED: check raw metadata for overlapping study/sample IDs "
               "before claiming independent external validation.")


def run_preflight(args: argparse.Namespace) -> dict[str, Any]:
    root = _resolve(args.root, Path.cwd()) or ROOT
    checks = Checks()
    mode = args.mode
    packages = DEMO_PACKAGES if mode == "quick_demo" else CORE_PACKAGES
    check_environment(checks, packages, mode)
    check_common_files(checks, root, mode)
    context: dict[str, Any] = {"mode": mode, "root": str(root)}

    if mode == "quick_demo":
        checks.add("quick_demo_ready", "ok",
                   "Run: .venv/bin/python examples/quickstart.py --out-dir outputs/demo (synthetic CPU demo, ~3s)",
                   details={"outputs": "outputs/demo/ (synthetic demo outputs only)"})
    else:
        config_path = _resolve(args.config, root)
        context["config"] = str(config_path)
        cfg, module_path_value = check_config(checks, config_path, mode) if config_path else (None, None)
        raw_dir = _resolve(args.raw_dir, root) or (root / "data" / "tmeatlas_raw")
        counts = _resolve(args.counts, root)
        meta = _resolve(args.meta, root)
        check_raw_tmeatlas(checks, root, raw_dir, counts, meta)

        data_dir = _resolve(args.data_dir, root) or (root / "data" / "tmeatlas")
        context["data_dir"] = str(data_dir)
        actual_features, n_for_modules = check_prepared_data(checks, root, data_dir, mode)

        modules_path = _resolve(args.gene_modules, root)
        if modules_path is None and module_path_value:
            modules_path = _resolve(module_path_value, root)
        if modules_path is None:
            checks.add("gene_modules_path", "blocker",
                       "No gene-modules path in config (masking.module_genes_path) and --gene-modules not given",
                       action="Set masking.module_genes_path or pass --gene-modules.")
        else:
            context["gene_modules"] = str(modules_path)
            check_gene_modules_file(modules_path, checks, "gene_modules", n_for_modules, root,
                                    config_path_value=module_path_value)
            if actual_features is not None and n_for_modules == len(actual_features):
                checks.add("gene_module_alignment_note", "ok" if n_for_modules == len(actual_features) else "warning",
                           "Gene modules are positional index lists (no gene names); alignment is valid only because "
                           "indices cover 0..n_features-1 exactly and the same feature order is enforced by "
                           "feature_manifest/input_contract (see docs/reproducibility.md).",
                           details={"n_features": len(actual_features)})

        ckpt_path = _resolve(args.ckpt, root) or (root / "checkpoints" / "texjepa_tmeatlas_v6.pt")
        context["checkpoint"] = str(ckpt_path)
        manifest_path = data_dir / "feature_manifest.json"
        manifest_sha = None
        if manifest_path.is_file():
            try:
                m = json.loads(manifest_path.read_text(encoding="utf-8"))
                if isinstance(m, dict) and m.get("sha256"):
                    manifest_sha = str(m["sha256"])
            except Exception:
                pass
        ckpt_state = check_checkpoint(checks, ckpt_path, cfg, mode, actual_features, manifest_sha)
        check_train_stats(checks, data_dir, actual_features, ckpt_path, ckpt_state)

        if args.external_dir:
            external_dir = _resolve(args.external_dir, root)
        else:
            external_dir = root / "data" / ("external_revised" if mode == "revised_protocol" else "external")
        context["external_dir"] = str(external_dir)
        check_external_inputs(checks, root, external_dir, mode, actual_features, manifest_sha, data_dir)

        if mode == "revised_protocol":
            checks.add("revised_multiseed_requirement", "warning",
                       "Revised protocol requires >=3 pre-registered seeds and paired group-bootstrap CIs; "
                       "preflight checks one checkpoint path only.",
                       action="Train seeds 42, 1, 2 (+3, 4) into NEW checkpoint paths and report Mean±SD + paired CI.")
            checks.add("revised_output_isolation", "warning",
                       "Write revised outputs to NEW directories (for example data/tmeatlas_revised, "
                       "checkpoints_benchmark, outputs/revised); never overwrite existing prepared data.")

    return {
        "preflight_version": PREFLIGHT_VERSION,
        "mode": mode,
        "read_only": True,
        "status": "blocked" if checks.has_blocker() else "ready",
        "summary": checks.counts(),
        "context": context,
        "checks": checks.items,
    }


def _print_human(report: dict[str, Any]) -> None:
    print(f"Tex-JEPA preflight ({report['preflight_version']}) — mode={report['mode']} — READ-ONLY")
    for item in report["checks"]:
        tag = {"ok": "OK", "warning": "WARN", "blocker": "BLOCK", "skipped": "SKIP"}[item["severity"]]
        print(f"[{tag}] {item['id']}: {item['message']}")
        if item.get("action"):
            print(f"       action: {item['action']}")
    counts = report["summary"]
    print(f"\nSummary: {counts['ok']} ok, {counts['warning']} warning, {counts['blocker']} blocker")
    print(f"Status: {report['status'].upper()}")
    if report["status"] == "blocked":
        print("Resolve all [BLOCK] items above (in dependency order; see docs/reproducibility.md) and re-run preflight.")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", required=True,
                        choices=["quick_demo", "original_protocol", "revised_protocol"])
    parser.add_argument("--root", default=str(ROOT), help="Repository root (default: script's repository)")
    parser.add_argument("--config", default=None,
                        help="Config path (default: configs/benchmark/tmeatlas_v6_revised.json for revised_protocol, "
                             "else configs/legacy/tmeatlas_v6_reference.json)")
    parser.add_argument("--raw-dir", default=None, help="TMEAtlas raw directory (default: data/tmeatlas_raw)")
    parser.add_argument("--counts", default=None, help="Explicit TMEAtlas counts .h5 path")
    parser.add_argument("--meta", default=None, help="Explicit TMEAtlas metadata .csv.gz path")
    parser.add_argument("--data-dir", default=None,
                        help="Prepared data dir (default: data/tmeatlas_revised for revised, else data/tmeatlas)")
    parser.add_argument("--external-dir", default=None,
                        help="External data dir (default: data/external_revised for revised, else data/external)")
    parser.add_argument("--ckpt", default=None, help="Checkpoint path (default: checkpoints/texjepa_tmeatlas_v6.pt)")
    parser.add_argument("--gene-modules", default=None, help="Override gene_modules.json path")
    parser.add_argument("--json", action="store_true", help="Emit machine-readable JSON only")
    return parser


def _apply_mode_defaults(args: argparse.Namespace) -> argparse.Namespace:
    root = Path(args.root)
    if args.mode in ("original_protocol", "revised_protocol"):
        if args.config is None:
            args.config = ("configs/benchmark/tmeatlas_v6_revised.json" if args.mode == "revised_protocol"
                           else "configs/legacy/tmeatlas_v6_reference.json")
        if args.data_dir is None:
            args.data_dir = "data/tmeatlas_revised" if args.mode == "revised_protocol" else "data/tmeatlas"
        if args.ckpt is None:
            args.ckpt = ("checkpoints_benchmark/texjepa_tmeatlas_v6_s42.pt" if args.mode == "revised_protocol"
                         else "checkpoints/texjepa_tmeatlas_v6.pt")
    _ = root
    return args


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    args = _apply_mode_defaults(args)
    report = run_preflight(args)
    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
    else:
        _print_human(report)
    return 0 if report["status"] == "ready" else 1


if __name__ == "__main__":
    raise SystemExit(main())
