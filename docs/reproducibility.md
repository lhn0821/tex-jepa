# Reproducibility Guide

## What can be reproduced without private data

- **Public tests**: `pytest -q` (no real data required).
- **CPU synthetic demo**: `python examples/quickstart.py --out-dir outputs/demo` or `texjepa demo --out-dir outputs/demo`.
- **Four notebooks**: execute from a clean environment using only the installed package, synthetic data and public aggregate tables.
- **Public aggregate checks**: `python scripts/analysis/public_benchmark_summary.py` verifies/prints key comparisons from `benchmarks/results/model_comparison.csv`.
- **Public figures**: `python scripts/visualization/generate_assets.py --repo-root .` regenerates the visual assets from public aggregate tables.
- **Public report**: `docs/research_report.md` / PDF and Chinese counterpart.
- **Website**: serve the repository root over localhost and open `/website/index.html` (no public deployment).

## What requires authorized local data (provided by the researcher)

- Re-running training/evaluation on real TMEAtlas revised data or external cohorts requires obtaining the original data from official providers and preparing split-first inputs following `docs/datasets.md`.
- Real model checkpoints are not included; training runs are deterministic on CPU/GPU with fixed seeds in configs, but shared-hardware timing may vary.
- Raw per-cell predictions and patient-level records are intentionally excluded.

## Clean-environment validation performed for 1.0.0rc1

The candidate was validated in a fresh temporary directory from the exported tracked files using a fresh Python 3.12.16 virtual environment (macOS arm64, CPU). No original research directory was on `PYTHONPATH` and no editable install of an original project existed. Dependencies were bootstrapped offline from a local preinstalled Python 3.12 environment because external package index access was unavailable; the project itself was built/installed from the exported source, wheel and sdist. See `docs/test_report.md` for exact checks, counts and limitations.

## Reproducibility notes / honest limits

- Only Python 3.12.16 was executed in validation. Python 3.10/3.11 are declared in `pyproject.toml` but were **not run**; no claim of multi-version execution is made.
- Floating-point CPU determinism for fixed seeds is checked by tests on synthetic data; real-data results depend on the original data versions/checkpoints not included here.
- Revised test and external cohorts were previously inspected; `benchmarks/results/` reproduces the reported aggregate numbers, not a fresh untouched confirmatory study.
- If a package index is unavailable, use `PIP_NO_BUILD_ISOLATION=0 PIP_NO_INDEX=1` (or install build deps beforehand) to avoid network waits during local wheel tests.
