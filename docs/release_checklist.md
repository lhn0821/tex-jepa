# Release Readiness Checklist — Tex-JEPA v1.0.0rc1 (Research Preview)

Status: **local preparation complete; not published**. This checklist records what was verified locally and what remains a maintainer decision. It does not claim peer review, publication, DOI, public deployment, remote GitHub CI, Python 3.10/3.11 execution or real-data re-execution.

## A. Scientific scope and claims

- [x] Research question, protocol and primary endpoint stated explicitly (validation-only selection; frozen train-fit probe; revised test previously inspected).
- [x] All key values trace to curated public aggregate tables (`benchmarks/results/*.csv`); no numbers altered from RC4 aggregates.
- [x] Negative primary result and all baselines reported without selective suppression (PCA 0.8309 vs selected JEPA 0.8109 ± 0.0037; Δ −0.0201 [−0.0453, −0.0157], 0/5 seeds positive, L0).
- [x] Evidence levels 0–4 defined; max achievable level 3; Level 4 not claimed; previously inspected cohorts flagged throughout.
- [x] Limitations documented: proxy labels, sample-level group proxies, 26 test groups, partial external independence, missing-gene imputation, capacity/structure confounding, single-seed AE/MLP references, finite grids, shared hardware timing.
- [x] No clinical, causal, diagnostic, regulatory or commercial claim.
- [x] No fabricated results, metrics, citations, DOIs, institutions, emails, GitHub URLs, star counts or CI statuses.

## B. Data, privacy and licensing

- [x] No raw human data, H5AD/H5 files, expression matrices, per-cell predictions, patient/clone identifiers, patient-level tables, weights/checkpoints or private logs in candidate repo/artifacts.
- [x] Public tables contain aggregate values only; data dictionary/source description/protocol/statistics docs present.
- [x] Sensitive-literal scan: 0 hits; disallowed file-type scan: 0 hits; intentional scanner/test allowlist documented.
- [x] MIT License for original code/docs (Copyright © 2026 lhn0821); DATA_USAGE, THIRD_PARTY_NOTICES and MODEL_CARD state dataset exclusions and boundaries.
- [x] Citation metadata has no invented DOI/URL/email/ORCID; not peer-reviewed stated.
- [ ] **Maintainer decision:** confirm dataset terms/licensing before any public release; not legal advice.

## C. Code, tests and validation

- [x] Public package/CLI version `1.0.0rc1`; contract/feature-manifest versions aligned; sanitized configs (demo, default, functional benchmark reference, selected random_tme recipe, public protocol metadata, legacy reference).
- [x] `pytest -q`: **102 passed** locally and in clean env.
- [x] `ruff check .`: all checks passed.
- [x] Clean-environment validation: **24/24** checks passed from `git archive` export in fresh Python 3.12.16 venv with offline dependency bootstrap (real Python 3.10/3.11 not executed).
- [x] Editable install, wheel build/contents/install, sdist build/install, archive extract/reinstall verified.
- [x] CPU synthetic demo verified via script and CLI (measured runs: 1.39–2.94 s internal / 3.59–5.95 s wall, ~479–505 MB peak RSS depending on run; synthetic only).
- [x] Minimal demo-data → train → evaluate chain, checkpoint save/load and input-contract verification passed.
- [x] Four notebooks executed from scratch in clean venv: 0 errors, image outputs present, no private paths; outputs removed from temp export.
- [x] Aggregate analysis scripts and diagnostic plot generation verified.
- [x] Original RC4/RC3/RC2/Preview/Preview.zip fingerprints rechecked: 5/5 unchanged.

## D. Visuals, reports and website

- [x] Bilingual README (EN/ZH, 21 sections each), consistent facts, working local links/images.
- [x] Bilingual public technical reports (Markdown + PDF) with Technical Report/Research Preview label, methods/results/negative findings/limitations/evidence boundary.
- [x] Original visual system: logo, banner, social preview, architecture, timeline, graphical abstract, benchmark, geometry, probe, evidence figures, local SVG badges; no external images/badge services.
- [x] Independent static website: 14 required sections, EN/ZH switch, interactive results/representation/external/seeds/probe/geometry charts, all local resources; localhost browser tests desktop/tablet/mobile passed with 0 console/page/request errors, no horizontal overflow, 14/14 sections.
- [x] Website marks local preview, not deployed, not peer-reviewed, no DOI, previously inspected cohorts, no clinical claims.

## E. Git and release artifacts

- [x] Independent local Git repository on branch `main`; fresh history; no remote configured; no push/PR/release/Pages or third-party upload performed.
- [x] Release artifacts built locally: source zip/tar, wheel, sdist, `SHA256SUMS`, `FILE_MANIFEST.csv`; manifest excludes `.git`, venv, caches, raw data, weights, review/validation workspace files.
- [x] Artifact checksums and manifest verified; archive extract/reinstall verified.

## F. Release materials and review workspace

- [x] 13 release materials prepared (GitHub About/topics, release notes EN/ZH, social drafts, academic introduction, resume entry, interview guide, future issues) with honest non-published framing.
- [x] Review workspace contains source inventory, original integrity, experiment traceability, issue tracker, file manifests (public/excluded), privacy/license/scientific review, release readiness, test report, README preview, screenshots.
- [x] `START_HERE.md` and `progress.md` describe status, paths, validation and remaining maintainer actions.

## G. Not done / pending maintainer decision

- [ ] Authorize any public release and choose the actual GitHub repository/owner/URL; create remote and push only if/after authorized.
- [ ] Review dataset terms/legal permissions for aggregate tables/figures and any future data use.
- [ ] Configure public commit identity/contact (no personal email published; local commits use `lhn0821@localhost`).
- [ ] Decide whether/how to deploy the static website (currently local preview only) and update links if hosted separately.
- [ ] Optionally validate Python 3.10/3.11 in real CI and confirm `.github/workflows/tests.yml` after first remote push.
- [ ] Optionally generate release/tag/DOI after actual publication decision; none exists now.
- [ ] Real-data reproduction requires authorized local TMEAtlas/GEO data and is not included or re-executed in this preparation.
