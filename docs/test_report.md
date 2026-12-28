# Test and Clean-Environment Validation Report

Candidate: **Tex-JEPA Research Preview `1.0.0rc1`** (research iteration RC4).  
Validation date: 2026-12-28.  
Scope: local pre-release verification only; no GitHub Actions run, no remote repository, no public deployment.

## Environment

- **Host:** macOS arm64 (Darwin 25.6.0), CPU-only checks; no GPU required for public tests/demo.
- **Clean virtual environment:** fresh `venv` created with Python **3.12.16** in a temporary directory outside the repository.
- **Offline dependency bootstrap:** external package index was unavailable; runtime/test dependencies were copied offline from a local preinstalled Python 3.12 environment into the fresh venv, explicitly excluding the original editable `tex-jepa` package, its dist-info and `.pth` pointer. This is **not** a fresh PyPI network installation and is disclosed as a validation limitation.
- **Measured versions:** Python 3.12.16, PyTorch 2.16.0, NumPy 2.5.5, pandas 3.1.2, scikit-learn 1.10.0, Matplotlib 3.11.2, anndata 0.13.5, h5py 3.16.0, pytest, ruff, nbformat/nbclient/ipykernel, Pillow.
- **Python compatibility:** `pyproject.toml` declares `>=3.10`; validation executed **only Python 3.12.16**. Python 3.10 and 3.11 were **not executed** and are not claimed as tested.
- **Source export:** `git archive HEAD` extracted to a fresh temporary directory; no `.git` directory or inherited Git history in the exported tree. Tracked files at final validation: 202; no raw data, H5AD, checkpoints or weights.
- **Network:** no network access used by validation; website checks bind an ephemeral `127.0.0.1` localhost port only.

## Result summary

**24 of 24 validation items passed** with zero failures. Public pytest suite: **102 passed**. `ruff check .`: **All checks passed**. Four notebooks executed cleanly with zero error outputs. Website browser acceptance passed at desktop, tablet and mobile widths in English and Chinese with zero console errors, page errors or failed requests. Privacy scan: **0 sensitive-literal hits** and **0 disallowed data/weight/archive files**. Original research directories: **5 of 5 fingerprints unchanged**.

## Test result classification (final run)

| Category | Count / status | Notes |
|---|---:|---|
| **Passed** | **102 pytest tests**; **24/24 validation items**; **13/13** focused README/site tests; **4/4** notebooks; ruff pass; browser acceptance pass | Local working repo and fresh clean env both 102 passed |
| **Failed** | **0** | No failing public test or validation item |
| **Skipped** | **0 pytest tests** | Ruff excludes `notebooks/` by configuration (not a test skip); notebooks are separately executed and inspected. No pytest skip/xfail markers are used |
| **Blocked** | **0** | All required local checks ran; no missing dependency blocked validation |
| **Not Run** | Python 3.10/3.11; GPU training; real-data training/evaluation; remote GitHub Actions; PyPI network install; public website deployment; GitHub push/remote/release | Explicitly not executed and not claimed; see Limitations |

## Relation to the original 85-test internal research suite

The RC4 research codebase had an internal suite of **85 passing tests**. The public candidate has **102 passing tests** (including parametrized cases), **0 skipped**, **0 failed**. No failing test was deleted to obtain an all-green result: the internal 85-test suite was passing at RC4, and the public suite adapts/extends it.

- **Kept / adapted:** data format/loading/masking/TME; model/loss/metrics; smoke; training/config/CLI; input contracts; train-only HVG/preprocessing isolation; feature manifest/exclusion provenance; label tie/reliability; evaluation protocol metadata; engineering/overwrite/checkpoint/wheel checks; fairness/evaluation-mode checks.
- **Internal-only tests removed or rewritten because their fixtures/artifacts are intentionally absent from the public candidate (not because of failures):**
  - `test_split_validation_artifact_consistency` (depended on internal `audit_rc2/` + protected `results/` files) → replaced with public benchmark-table group-disjointness/independence-limit checks.
  - `test_original_archive_checksums_unchanged` (depended on internal archive checksum manifest) → original-research integrity is verified independently by protected-directory SHA-256 fingerprints during validation.
  - `test_revised_fairness_artifacts_and_blocked_status` (depended on internal `benchmarks/revised/` synthetic-controlled artifacts) → replaced with public fair-benchmark invariants tests.
  - Archived-statistics portions of preflight tests/config paths (internal `results/`, `configs/rc2/`, `audit_rc2/`) → adapted to public configs/benchmarks; `preflight_real_data.py` archive mode removed from public script.
  - Formal-script import test list updated to the public script set; wheel test updated to offline `--no-build-isolation` build; test file names renamed from internal iteration labels to public names.
- **Added public tests:** evaluation/probe API semantics, public aggregate table traceability/invariants, privacy/secret/data-exclusion scan, website structure/no-external-resources/interactivity, notebook cleanliness/execution, CPU synthetic demo end-to-end, README EN/ZH links/images/bilingual checks, workflow/community template checks, selected public recipe config consistency.
- Full public test inventory is `tests/` (19 test modules + `conftest.py`/`__init__.py`, 102 test cases including parametrizations).

## 24-item validation matrix

| # | Check | Status | Key observed evidence |
|---:|---|---|---|
| 01 | `git archive` clean export; tracked files only | PASS | 202 tracked/exported files; single local branch `main`; zero git remotes; clean export contains no `.git`, raw data or weights |
| 02 | Fresh Python 3.12.16 venv; offline dependency bootstrap; original package absent before install | PASS | `texjepa_present_before_install False`; Python 3.12.16; dependencies importable; no network |
| 03 | Editable install from clean export (`pip install --no-index --no-build-isolation -e .`) | PASS | Return code 0; package built from extracted source only |
| 04 | Import path and version consistency from outside the repo | PASS | `texjepa.__version__ = 1.0.0rc1`; `CONTRACT_VERSION = 1.0.0rc1`; `FEATURE_MANIFEST_VERSION = 1.0.0rc1`; import path inside temporary export, not original workspace |
| 05 | CLI `version`, `info`, `validate-config`, invalid-config failure, console script | PASS | 4 valid configs accepted; `/nonexistent/nope.json` exits 1; `texjepa version` prints `tex-jepa 1.0.0rc1` |
| 06 | All public scripts `--help` | PASS | 15/15 scripts return usage with exit 0 |
| 07 | CPU synthetic demo via `examples/quickstart.py` | PASS | Clean-env validation run observed 2.94 s internal / 5.95 s wall, ~504.9 MB peak RSS (synthetic only); earlier default run observed 1.39 s internal / 3.59 s wall, ~479 MB; values vary by run/host; all 8+ outputs generated; no absolute user path in text outputs |
| 08 | CPU synthetic demo via CLI `texjepa demo` | PASS | ~2.59 s internal, ~503.2 MB peak RSS; synthetic warning present; `summary.html` generated |
| 09 | Minimal demo-data → train → validate → evaluate checkpoint chain | PASS | Checkpoint saved (47,951 bytes); evaluation JSON contains Tex-JEPA, PCA+LogReg, MLP, AutoEncoder, Vanilla-JEPA; protocol `within_cohort_grouped_cv`; synthetic AUROC in [0,1] |
| 10 | Checkpoint save/load and input contract | PASS | Keys `cfg`, `config_hash`, `history`, `input_contract`, `metadata`, `metrics`, `model`; contract version `1.0.0rc1`; 84 features after marker exclusion |
| 11 | Full public pytest suite in clean env | PASS | **102 passed**, 36 warnings (warnings are anndata/implicit-index and scikit-learn `C` deprecation notices); no real data/network |
| 12 | `ruff check .` in clean env | PASS | All checks passed (notebooks excluded from ruff by config; notebook cleanliness checked separately) |
| 13 | Execute all four notebooks from scratch in clean venv | PASS | 01: 2 images / 7.03 s; 02: 2 images / 3.14 s; 03: 1 image / 3.25 s; 04: 3 images / 1.79 s; total ~15.2 s; 0 errors; no `/Users/` leak in text outputs; synthetic artifacts removed from temp export after check |
| 14 | Public aggregate analysis and diagnostic plots | PASS | `public_benchmark_summary.py` reproduces 0.830948 / 0.810851 / −0.020097 / L0; `representation_diagnostics.py` writes `effective_rank.png`; `frozen_vs_refit_probes.py` writes 2 synthetic protocol rows |
| 15 | README local links/images and bilingual/website static tests | PASS | 13/13 focused tests pass (README EN/ZH sections, local links, images, PDF existence, website structure, no external resources/placeholders) |
| 16 | Localhost Playwright website acceptance | PASS | Desktop 1440×1000, tablet 834×1112, mobile 390×844: 14/14 sections present, 8 images loaded, 0 horizontal overflow, 0 console/page errors, 0 failed requests, bar fills non-zero; 15 interaction keys (tabs, filters, metrics, cohorts, probes, geometry, seeds, language toggle, copy, jump-to-probe) |
| 17 | Privacy scan and hygiene | PASS | 0 sensitive-literal hits and 0 disallowed data/weight/archive files across extracted export and tracked repo; 5 intentional scanner/test files allowlisted; no remote; no raw/patient data |
| 18 | Wheel build, contents, isolated install | PASS | `tex_jepa-1.0.0rc1-py3-none-any.whl`; required modules/entry point present; `Version: 1.0.0rc1`, `License: MIT`; excludes tests/raw data; installs to venv site-packages; import and CLI work; exact hash in release `SHA256SUMS` |
| 19 | sdist build and install from sdist | PASS | `tex_jepa-1.0.0rc1.tar.gz`; pyproject/src/README/docs included; no raw/weight data; installs cleanly; import path site-packages; CLI works; exact hash in release `SHA256SUMS` |
| 20 | Release archive extract and reinstall | PASS | Final zip/tar artifacts extracted; tracked source count preserved; no `.git`, raw data or weights; installs and runs CPU demo from extracted archive |
| 21 | Original RC4/RC3/RC2/Preview integrity | PASS | All 5 baseline fingerprints unchanged: RC4 365 files / 37,979,517 bytes; RC3 236 / 23,344,984; RC2/WorkBuddy 45,888 / 1,322,244,523; Preview 48 / 256,884; Preview.zip 88,703 bytes (`62aeac…`) |
| 22 | Manifest, data exclusion, version, Git policy | PASS | Tracked files valid; 0 banned raw/weight paths; branch `main`; 0 remotes; local commit history only; version `1.0.0rc1` consistent across `pyproject.toml`, `CITATION.cff`, `__init__.py`; MIT + `lhn0821` |
| 23 | Package metadata and public API smoke | PASS | Finite effective rank (~11.5/12 on random toy matrix), CKA identity ≈ 1.0, frozen-probe AUROC finite in [0,1], validation-selected C |
| 24 | Release artifact checksums and file manifest consistency | PASS | `SHA256SUMS` verified for zip/tar/wheels/sdist; `FILE_MANIFEST.csv` rows match tracked file sizes and SHA-256 values; no `.git`, venv, raw data or weights in artifacts |

## Acceptance details and residual risks

- **Not executed:** Python 3.10/3.11; GPU training; real-data training/evaluation; remote GitHub Actions; network PyPI install; public website deployment; any GitHub push/remote write. None of these are claimed as passed.
- **Validation infrastructure:** PDF reports were generated before clean-env validation using pandoc + Playwright Chromium on this Mac; browser tests use system Python Playwright against a localhost ephemeral port and save screenshots under `review/screenshots/` in the delivery workspace (outside the public repo).
- **Determinism scope:** CPU determinism for the public demo/tests is checked on synthetic data; real-data results depend on original data versions/checkpoints not included. The public aggregate CSVs are fixed outputs curated from RC4 artifacts.
- **Data/privacy boundary:** the candidate excludes raw human data, H5AD files, expression matrices, weights, per-cell predictions, patient/clone identifiers, private logs and server addresses. Users must confirm original data licenses and permissions independently before any use or redistribution.
- **Science boundary:** all validation evidence is software/artifact-level; it does not upgrade the scientific evidence level. Revised test and external cohorts were previously inspected; Level 4 independent confirmatory evidence is unavailable and not claimed. No clinical, causal, diagnostic or commercial claim is made.
- **Git identity note:** local commits use repository-local identity `lhn0821 <lhn0821@localhost>` (no global Git configuration modified, no fabricated external contact). The maintainer should configure an appropriate public commit identity if publishing later.
