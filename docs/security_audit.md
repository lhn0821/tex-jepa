# Privacy, Release-Hygiene and Security Audit

Audit date: 2026-12-28 · Candidate: Tex-JEPA Research Preview `1.0.0rc1` (research iteration RC4)  
Scope: local public-candidate repository `tex-jepa/` and local release artifacts; no public deployment, no GitHub remote, no third-party upload.

## 1. Data and privacy boundary

Included in the candidate:

- Original source code, tests, scripts, sanitized configs, documentation, notebooks with synthetic/public outputs.
- Curated **aggregate** benchmark tables (`benchmarks/results/*.csv`, 19 CSVs) containing no per-cell or patient-level rows.
- Original generated figures and conceptual diagrams from aggregates/synthetic data.
- Bilingual reports with aggregate values only.
- Public synthetic demo outputs (generated at runtime, clearly labelled synthetic).

Explicitly excluded from the candidate and release archives:

- Raw human single-cell data, expression matrices, raw/derived H5AD/H5/HDF5 files, `.npz`/`.npy` data arrays (other than runtime demo outputs not tracked).
- Model checkpoints/weights (`*.pt`, `*.pth`, `*.ckpt`), pickles, joblib files.
- Per-cell predictions, patient-level tables, clone-level tables, patient/clone identifiers, real patient metadata.
- Credentials, SSH keys/addresses, tokens, passwords, `.env` files, private logs.
- Internal working records, review workspace files, local validation scratch/temp directories, original project `.git` histories.

## 2. Sensitive-information scan

Rules checked across all detected text files in the git-exported source tree and tracked repository files (Markdown, Python, configs, JSON/CSV/YAML, notebooks, SVG, HTML/CSS/JS, CFF, etc.):

| Rule | Pattern class | Result |
|---|---|---|
| Absolute macOS home path | absolute macOS user-home path form | 0 hits |
| Absolute Linux home path | absolute Linux user-home path form | 0 hits |
| Private/system data path | private temp/var or restricted user-data path patterns | 0 hits |
| Server hostname literal | internal server-hostname pattern | 0 hits |
| Private key block | PEM private-key block marker | 0 hits |
| SSH/Git URL | SSH URL scheme and git-at-host remote forms | 0 hits |
| GitHub repository URL | GitHub repository URL form | 0 hits |
| Credential assignment | password/api_key/token/secret assignments | 0 hits |
| GitHub token pattern | `ghp_`/`github_pat_` etc. | 0 hits |
| Cloud access key | AWS `AKIA…` pattern | 0 hits |

**Result:** 0 sensitive-literal hits; 0 disallowed data/weight/archive files in exported/tracked trees.

**Allowlist (intentional detector/test literals):** `scripts/verify_release.py` contains detection regexes, and five test modules define privacy patterns/test fixtures (`tests/test_public_privacy.py`, `tests/test_engineering.py`, `tests/test_public_benchmark_data.py`, `tests/test_public_notebooks.py`). These contain no real credentials, paths or personal data; they are the scanners/negative tests themselves. Content scanning also verified their effective public text outputs (README, DATA_USAGE, MODEL_CARD, docs, notebooks, website) contain no sensitive findings.

## 3. Checkpoint/public artifact checks

- No checkpoint, H5AD/H5, `.npz`/`.npy`, `.pt`, `.pth`, `.ckpt`, `.parquet`, `.zip`, `.gz`, `.pem`, `.key` files are tracked in the public repository.
- Release archives (`tex-jepa-v1.0.0rc1.zip`, `.tar.gz`) are built from `git archive HEAD` and explicitly exclude `.git/`, virtual environments, caches, raw data, weights, local review/validation directories and release artifacts themselves.
- Wheel/sdist contain only `src/texjepa`, packaging metadata, README/LICENSE/notices; no tests, notebooks, raw data or weights.
- The synthetic demo writes `.npy` embeddings and a `.pt` checkpoint only under the caller's output directory at runtime; these are clearly labelled synthetic demonstration artifacts and are ignored by Git (`.gitignore`).

## 4. Repository and GitHub-remote safety

- Local Git repository initialized in `tex-jepa/` on branch `main`.
- **No remote configured** (`git remote` empty); no GitHub repository, release, PR, issue, Pages deployment, Zenodo/PyPI upload or public deployment was created.
- Local history is a fresh single candidate history; no original RC1–RC4 `.git` directory or history was copied.
- No workflow was run remotely; `.github/workflows/tests.yml` is a local CI template with least-privilege read-only permissions (`permissions: contents: read`) and no secrets or publish steps.
- Local commit identity is repository-local `lhn0821 <lhn0821@localhost>`; global Git configuration was not modified. Replace with an appropriate public identity only if the maintainer publishes; no fake email/ORCID/affiliation is included.

## 5. Website and external-resource safety

- Static website uses only local CSS/JS/data/images/PDFs; no CDNs, external fonts, trackers, analytics, third-party badge services or external links required for rendering.
- No `http://`/`https://` resource references in website HTML/CSS/JS/data; all local `href`/`src` targets resolve.
- Browser acceptance on localhost ephemeral port (`127.0.0.1`) verified no console errors, page errors or failed network requests at desktop/tablet/mobile widths.
- Site explicitly marks: local preview, not deployed publicly, not peer-reviewed, no DOI, previously inspected cohorts, no clinical/causal claims.
- Website copy of report PDFs matches `docs/reports/` copies by SHA-256 at packaging time.

## 6. Original-research integrity

Five protected original locations were fingerprinted before work and rechecked after:

| Location | Files | Bytes | SHA-256 fingerprint | Result |
|---|---:|---:|---|---|
| RC4 research output | 365 | 37,979,517 | `8d6f7285fca33b49e488c4ac53998b63e931033822902ad463a15b308ac72b30` | unchanged |
| RC3 research output | 236 | 23,344,984 | `1c92c7c374a68ad075993ba001a181e540729608e481c7a5a47f1e9de5023dfe` | unchanged |
| RC2/earlier project (WorkBuddy) | 45,888 | 1,322,244,523 | `e94cb11067d6ef4f21184af8740f0fc1ab3e1ca150a561a89fa10ae17fdfbb87` | unchanged |
| Tex-JEPA-preview directory | 48 | 256,884 | `0017e94963a6161989b0285ccf22bb62ab8e66a873bb05f40d3a1fc2e0d663d2` | unchanged |
| Tex-JEPA-preview.zip | 1 | 88,703 | `62aeacabb0b67d3401c97082fdb59d9a6a300afbd285a688b640025ea535ae29` | unchanged |

Fingerprints include relative path, size and mtime for directories (plus raw file SHA-256 for the zip), so unchanged values indicate original artifacts were not modified, deleted or rewritten.

## 7. Licensing and third-party review

- Original code and documentation: **MIT License**, Copyright © 2026 `lhn0821`.
- Citation metadata (`CITATION.cff`): author identifier `lhn0821`; no invented legal name, email, ORCID, institution, repository URL, DOI or publication record. Version `1.0.0rc1`; not peer-reviewed.
- Third-party datasets (TMEAtlas/Zenodo, GSE115978, GSE253352) are not redistributed; see `DATA_USAGE.md` and `THIRD_PARTY_NOTICES.md`. Their terms remain governed by original providers; no legal authorization or redistribution permission is assumed beyond aggregate results curated for this research preview.
- Original visual assets are generated locally with Matplotlib/hand-authored SVG; no third-party icons, stock images or external badges.
- References cite public literature/datasets; bibliographic details for external datasets should be verified at original sources before any formal manuscript submission.

## 8. Residual risks and required maintainer decisions

1. **Public-release authorization:** not yet given; this audit covers only local preparation. No GitHub push, remote creation, release upload, Pages deployment or third-party upload has occurred.
2. **Data license/terms confirmation:** maintainer should confirm that publishing aggregate tables/figures derived from the original datasets is permitted under the applicable dataset terms; this audit is not legal advice.
3. **Commit identity/contact:** choose public author identity/contact before any public push (no email published yet; local commits use `lhn0821@localhost`).
4. **CI workflow:** `.github/workflows/tests.yml` was not executed on GitHub; if published, monitor first run (especially Python 3.10/3.11 matrix coverage not locally tested).
5. **No independent security review:** this is a self-audit of a small research codebase. Code executes standard scientific Python libraries and loads user-specified H5AD/checkpoint paths; users should run untrusted inputs in a sandbox and never deserialize untrusted PyTorch pickle checkpoints (`torch.load` is used with `weights_only=False` in legacy checkpoint tests/utilities for compatibility; prefer trusted checkpoints only).
6. **Website hosting:** if hosted later, link paths (`../docs`, `../README`) and local PDF copies should be adjusted or the repository root used as site base; static site has no analytics/auth/forms.
7. **Synthetic demo outputs** are not scientific evidence and must remain clearly labelled if shared.
