# Model Card: Tex-JEPA (Research Preview 1.0.0rc1)

## Model summary

Tex-JEPA is a compact microenvironment-conditioned Joint Embedding Predictive Architecture for single-cell transcriptomic representation learning. It encodes a masked expression context with a cell encoder, encodes a sample-level TME profile with a TME encoder, combines them in a predictor to produce `z`, and trains with an EMA target encoder and a latent prediction objective plus variance/covariance regularization. `z_cell` is the cell-encoder output and does not use TME input.

- Public release candidate: `1.0.0rc1` (research iteration RC4).
- Intended use: research on representation learning, benchmark methodology, representation geometry and evaluation protocols on **authorized, de-identified observational data**.
- Not intended use: clinical diagnosis, treatment decisions, patient-level prognosis, causal inference, cell engineering, or commercial deployment.

## Architecture (public implementation)

- Cell encoder: MLP 3,015 → 512 → 512 → 128 (LayerNorm, GELU, dropout 0.2 in the reference benchmark configuration).
- TME encoder (optional): MLP 3,015 → 512 → 512 → 128 for sample-level TME context.
- Target encoder: EMA copy of the cell encoder (stop-gradient).
- Predictor: concat(z_cell, z_tme) input 256 when TME is enabled (128 when absent) → MLP → z ∈ R^128.
- TME branch adds 1,878,542 parameters and changes predictor input width 128→256. TME-vs-no-TME comparisons are therefore capacity/architecture-confounded; see `benchmarks/results/model_capacity_audit.csv`.

## Training data used in the controlled study

The research study used a revised split-first TMEAtlas subset: 430,966 cells, 3,015 genes, 250 `study__sample` proxy groups, 35,595 CD8+ T target cells; train/val/test target cells 11,835 / 11,752 / 12,008 (122 / 24 / 26 groups). External descriptive analyses used previously inspected GSE115978 (1,759 CD8+ target cells / 31 groups) and GSE253352 (23,223 CD8+ target cells / 8 patients). **No real data are redistributed here.**

## Evaluation summary (real aggregate results; research iteration RC4)

- Primary endpoint: validation-selected JEPA (`random_tme` / `z_cell`, 5 pre-registered seeds 42/1/2/3/4) vs validation-selected fair PCA (`n_components=200`, `C=0.01`), revised test full input, frozen train-fit probe: **fair PCA 0.8309 vs selected JEPA 0.8109 ± 0.0037 AUROC**; paired Δ **−0.0201** (95% CI [−0.0453, −0.0157]); evidence level **0** (reference matches or leads).
- PCA led the primary comparison across all five JEPA seeds. See `benchmarks/results/` and `docs/results.md`.
- The revised test and external cohorts were previously inspected; Level 4 independent validation requires a fresh cohort.

## Limitations and risks

- Expression-proxy labels (8 core genes), functional validation remains a separate step.
- `study__sample` groups are proxies for patients, patient independence requires verification; only 26 test groups.
- External independence is partial (zero exact sample/study-name overlap but patient identity unverifiable); labels are cohort-relative proxies; missing genes are imputed with training mean.
- Capacity and predictor-input differences confound TME-vs-no-TME comparisons; residual structural differences remain after matched controls.
- Refit probes can adapt to altered input conditions; frozen probes are the primary protocol in this project.
- JEPA readouts can be strongly low-rank/anisotropic; effective rank is a descriptive geometric measure, not proof of complete collapse or biological dimensionality.
- Observational research only are made.
