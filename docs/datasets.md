# Datasets and Provenance

**The repository shares aggregate results only.** This page documents the datasets used in the controlled study and how to obtain them from official sources.

## Revised TMEAtlas panel (real; read-only research input)

- 430,966 cells, 3,015 genes, 250 `study__sample` proxy groups, 35,595 CD8+ T target cells.
- Split-first splits: train 231,660 cells total / 11,835 CD8+ target / 122 groups; validation 102,830 / 11,752 / 24; test 96,476 / 12,008 / 26.
- Features: standardized using training statistics only, clipped [-10, 10]; 16 exhaustion label genes excluded from inputs; 43 functional gene modules (42 legacy-mapped + remainder).
- Feature manifest SHA-256 (research protocol): `fd689edfae7774516521be277b6911d4f27639df65deb430226d464219dea408` (documented provenance; raw files not included).
- Grouping: `study__sample` proxies, patient independence requires verification (no `patient_id`).
- Label: expression-derived proxy from 8 core exhaustion genes with train-calibrated CDF/median split; functional validation remains a separate step.

## External cohorts (real; previously inspected; descriptive only)

| Cohort | Target CD8+ cells | Groups/patients | Missing panel genes (filled with train mean) | Platform / notes |
|---|---:|---:|---:|---|
| GSE115978 melanoma | 1,759 | 31 effective sample groups | 217 | Smart-seq2; sample-level grouping; cohort-relative proxy label |
| GSE253352 CAR-T biopsies | 23,223 | 8 patients | 54 | 10x; cohort-relative proxy label; only 8 patients; exploratory |

Independence evidence is partial: exact sample/study-name overlap with TMEAtlas metadata is zero, but patient identity under different identifiers cannot be verified. External cohorts were previously inspected in research iterations; Level 4 confirmation requires a fresh cohort.

## Official sources and licenses

- TMEAtlas: https://zenodo.org/records/23029384 (CC0 per project documentation; verify at source).
- GSE115978: https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE115978
- GSE253352: https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE253352

Original data remain governed by their providers' terms. This repository's MIT license does not extend to third-party data. See `DATA_USAGE.md` and `THIRD_PARTY_NOTICES.md`.

## Synthetic data

The synthetic demo (`texjepa demo` / `examples/quickstart.py`) generates random demonstration data with no biological meaning. Synthetic results are labelled and must never be cited as real-data evidence.
