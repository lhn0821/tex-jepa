# Changelog

## 1.0.0rc1 — Research Preview (public release candidate 1; research iteration RC4)

First clean public Research Preview candidate prepared from the completed Tex-JEPA research iterations RC1–RC4.

### Added

- Clean public repository layout: core source, training/evaluation utilities, curated examples, four executable notebooks, public aggregate benchmark tables, static documentation and an independent project website.
- Public reusable representation diagnostics (`texjepa.evaluation.representation`): effective rank, spectral energy, variance, redundancy, pairwise cosine/uniformity and linear CKA.
- Public reusable probe protocols (`texjepa.evaluation.probes`): frozen train-fit linear probe and within-cohort GroupKFold refit probe with validation-only C selection.
- Public aggregate benchmark results, statistics, data dictionary, evaluation protocol and source description under `benchmarks/`.
- Original Research Preview visual identity: logo, README banner, social preview, graphical abstract, architecture diagram, research timeline and core scientific figures generated from public aggregate data.
- Public bilingual research reports (`docs/research_report.md`, `docs/research_report_cn.md` + PDFs), website candidate, local GitHub Actions test workflow, issue/PR templates, release materials and review checklists.
- Real CPU synthetic quick-start demo (`texjepa demo` / `examples/quickstart.py`) and four teaching notebooks.

### Changed

- Unified public candidate version to `1.0.0rc1` across package metadata, `texjepa.__version__`, CLI output, documentation, citation metadata and website (research iteration RC4 is documented separately).
- Rewrote English and Chinese READMEs around the real research story, including the benchmark result that validation-selected PCA remained stronger than selected JEPA.
- Separated public source/examples/benchmark aggregates from internal server experiment orchestration; private paths, raw data, patient-level records, weights and internal logs remain in the controlled environment.

### Known limitations

- The revised test split and external cohorts were previously inspected during research iterations; Level 4 confirmation requires fresh cohorts.
- Expression-proxy labels, study__sample group proxies, 26 test groups, partial external independence and residual capacity structural differences remain explicit limitations.
- Real human data and model weights are not redistributed; only public aggregate results, code and synthetic demo are included.

## Pre-public history (internal research iterations)

- **RC4** — Representation Learning, Generalization and Fair Benchmarking: representation diagnostics, capacity-matched controls, frozen vs refit probes, validation-only fair PCA/JEPA selection, 5-seed final evaluation, masking robustness, external review, 12 figures, bilingual research reports and local website.
- **RC3** — real-data revised validation: exact legacy reproduction, split-first real dataset (430,966 cells / 3,015 genes / 250 groups), controlled revised evaluations and auditing.
- **RC2** — independent audit and engineering revision: leakage/label/contract/fairness fixes and synthetic protocol validation.
- **RC1** — initial archived benchmark and code baseline.
