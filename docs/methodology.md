# Methodology

## Research design

The controlled study compares a microenvironment-conditioned JEPA representation against strong linear and neural baselines under an explicit evaluation protocol. The public package exposes the reusable methods and public aggregate results; it does not redistribute raw human data.

## Controlled evaluation principles

1. **Split-first preprocessing**: train-only feature statistics, label thresholds and HVG selection; no test leakage into preprocessing.
2. **Fair input budgets**: every method in a condition receives the same visible genes (full input, identical shared random mask, or identical shared functional-module mask). PCA is fitted/evaluated on the same masked matrix; no method gets extra hidden genes.
3. **Validation-only model selection**: fair PCA selects `n_components` × `C` on validation; JEPA candidates select family/readout/C on validation (discovery seeds). Final test is evaluated once after freezing; no test-based switching.
4. **Frozen train-fit probe (primary)**: logistic probe fitted only on training representations with `C` selected on validation, applied unchanged to test/external cohorts.
5. **Refit GroupKFold probe (secondary)**: probe refit within test folds (RC3 style); explicitly transductive and adaptive, and reported separately.
6. **Group-aware uncertainty**: study__sample/patient groups are resampled; cells are never treated as independent patients.
7. **Multi-seed repeatability**: pre-registered seeds 42,1,2,3,4 for formal JEPA families; no seed dropping.
8. **Multiplicity**: primary contrast pre-registered; secondary Holm; exploratory BH-FDR.
9. **Evidence levels** 0–4 (see `benchmarks/results/evaluation_protocol.md`); Level 4 requires independent confirmatory data and is unavailable for previously inspected cohorts.

## Representation diagnostics

Implemented in `src/texjepa/evaluation/representation.py` and demonstrated in `scripts/analysis/representation_diagnostics.py` and Notebook 02. Metrics include effective rank (entropy of normalized squared singular values), cumulative spectral energy, variance and dead-dimension counts, mean off-diagonal absolute correlation, pairwise cosine similarity, Gaussian uniformity and linear CKA.

**Caveats**: effective rank is a continuous geometric summary, not a count of genes or literal biological dimensions. Low effective rank/anisotropy is compatible with partial dimensional compression; it does not by itself prove complete representation collapse or a causal mechanism. CKA is a similarity measure and does not imply task utility.

## Probe protocols

Implemented in `src/texjepa/evaluation/probes.py`. The frozen protocol never uses test labels for fitting or selection; the refit protocol uses GroupKFold OOF predictions inside the evaluated cohort. Comparing the two protocols reveals adaptation effects (e.g., in the public aggregate results, TME-zero degradation observed with the frozen probe is largely absorbed by refit).

## Capacity confounding

TME-vs-no-TME comparisons are audited with parameter/FLOP/memory accounting and pre-specified capacity-matched no-TME controls. Matching cannot fully equate predictor input width or graph structure; residual differences are disclosed rather than interpreted as pure biological mechanism.
