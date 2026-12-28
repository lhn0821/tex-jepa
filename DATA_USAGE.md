# Data Usage and Privacy Boundary

Tex-JEPA is an observational computational research project. This repository is a **local Research Preview candidate** and does **not** redistribute raw human single-cell data, real H5AD files, per-cell predictions, patient-level tables, model weights or private logs.

## What is included in this repository

- Original source code, synthetic-data generators, tests, configuration templates and documentation.
- Lightweight **synthetic** demonstration data generated at runtime (never real biological data).
- Aggregate result tables and figures derived from the RC4 controlled study (`benchmarks/results/`, `benchmarks/figures/`, `assets/figures/`).
- No raw expression matrices, no patient identifiers, no clone identifiers, no per-cell rows.

## What is NOT included

- TMEAtlas raw/derived expression matrices or H5AD files.
- GSE115978 / GSE253352 expression matrices, sample-level metadata or per-patient predictions.
- Trained model checkpoints or weights.
- Patient-level or clone-level data of any kind.
- Server paths, credentials, SSH keys, tokens or private logs.

## Accessing the underlying public data

Researchers must obtain the original data directly from the official sources and follow their licenses/terms:

- TMEAtlas: https://zenodo.org/records/23029384 (as recorded in project provenance; CC0 per project documentation; verify terms at source).
- GSE115978: https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE115978
- GSE253352: https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE253352

The MIT license of this repository applies to the original code and documentation authored for this project. It does **not** automatically extend to third-party datasets, patient-derived materials, or third-party content. Users are responsible for confirming data-use and redistribution permissions for any local use.

## Scientific scope and prohibited interpretations

The exhaustion-related label is an expression-derived proxy score, functional T-cell exhaustion requires separate validation. TME contexts are sample-level mean expression summaries, spatial information requires separate measurements. The revised test split and external cohorts were previously inspected during research iterations and are not independent confirmatory cohorts.

This project must not be used for clinical diagnosis, treatment selection, patient-level prognosis, cell-therapy quality release, causal claims about the tumour microenvironment, or as a substitute for regulated clinical evidence. No clinical, causal or regulatory claim is made.
