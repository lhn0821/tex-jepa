# Public Benchmark Archive (Research Preview)

This directory contains the **public, privacy-checked aggregate results** from the Tex-JEPA controlled study (research iteration RC4), packaged for the 1.0.0rc1 Research Preview candidate. Raw human data, model weights and per-cell predictions are **not** included.

## Contents

- `protocols/` — public protocol matrix and fair-selection summary (no raw data).
- `results/` — aggregate CSV tables with `data_dictionary.md`, `source_description.md` and `evaluation_protocol.md`.
- `statistics/` — public statistical methods and evidence summary.
- `figures/` — original figures generated from the public aggregate tables (`scripts/visualization/generate_assets.py`).

## Protocol separation (do not mix rankings across protocols)

| Tier | Description | Public status |
|---|---|---|
| Legacy RC1 | Historical archived single-seed benchmark; transductive preprocessing; mixed input budgets | Historical reference only; not directly comparable |
| RC3 revised | Split-first revised data; group-OOF refit probes; multi-seed for functional variants | Research iteration reference; test previously inspected |
| RC4 controlled | Validation-only fair PCA and JEPA selection; frozen train-fit probe primary; 5 seeds; capacity/probe/masking audits | Public aggregate tables in this directory |
| Synthetic demo | Random synthetic data for software demonstration | Clearly labelled synthetic; never a scientific result |

## Key verified aggregate results

- Fairly selected PCA (`n_components=200`, `C=0.01`): AUROC **0.8309**.
- Selected JEPA (`random_tme`, `z_cell`, 5 pre-registered seeds): AUROC **0.8109 ± 0.0037**.
- Paired difference (selected JEPA − fair PCA): **−0.0201** (95% group-bootstrap CI [−0.0453, −0.0157]); evidence level **0** (no observed JEPA advantage).
- Fixed PCA50 reference: 0.8131; AutoEncoder seed42: 0.8229; supervised MLP reference (labels used in training; not a frozen representation probe): 0.8005.
- Effective rank (seed42 full input): JEPA predictor z 4.86/128, z_cell 5.23/128, AutoEncoder 36.27/128, PCA(50) 13.34/50, PCA(512) 219.14/512.

The revised test split and external cohorts were previously inspected during research iterations. No independent confirmatory cohort exists; evidence level 4 is not claimed.

## License and data boundary

The repository MIT License covers original code/documentation, not third-party raw data. See `../DATA_USAGE.md` and `../THIRD_PARTY_NOTICES.md`.
