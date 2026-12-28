# Public Results Summary

All numbers below are real aggregate results from the controlled RC4 study, as packaged in `benchmarks/results/model_comparison.csv`. The revised test cohort was previously inspected and is not an independent confirmatory cohort.

## Primary controlled comparison (revised test, full input, frozen train-fit probe)

| Method | AUROC (mean ± SD) | AUPRC | Δ vs fair PCA [95% CI] | Evidence | Notes |
|---|---:|---:|---|---|---|
| Fairly selected PCA (`n_components=200, C=0.01`) | **0.8309** (deterministic) | 0.7696 | 0 (reference) | Reference | Validation-selected; closed-form |
| Selected JEPA (`random_tme`, `z_cell`, 5 seeds) | **0.8109 ± 0.0037** | 0.7317 | **−0.0201** [−0.0453, −0.0157] | L0 (primary) | All 5 seeds negative; frozen probe |
| Fixed PCA50 (historical reference) | 0.8131 (deterministic) | 0.7387 | −0.0178 [−0.0317, −0.0159] | Reference | Not used as the only PCA baseline |
| AutoEncoder (seed42 baseline) | 0.8229 (single seed) | 0.7549 | −0.0080 [−0.0245, −0.0051] | L0 | Input context masking during training |
| Supervised MLP (reference) | 0.8005 (single seed) | 0.7279 | −0.0305 [−0.0354, −0.0205] | L0 (supervised ref) | Labels used in training; not frozen-probe representation |

Additional JEPA readouts/families: functional+TME z_cell 0.7923 ± 0.0031; functional+TME predictor z 0.7877 ± 0.0020; functional no-TME z_cell 0.7743 ± 0.0039. All show negative Δ vs fair PCA at Level 0.

## Masking and probe protocol

- Shared masks give every method identical visible genes: random 50% visible fraction 0.5000 ± 0.0090; functional 0.4882 ± 0.0502.
- Frozen probe: selected JEPA − fair PCA = −0.0034 [−0.0265, +0.0012] (shared random), −0.0056 [−0.0272, −0.0016] (shared functional), both Level 0.
- RC3-style refit probe: shared-mask point estimates are positive (+0.0249 random, p=0.48; +0.0204 functional, p=0.51) but CIs include 0 after Holm correction — probe-protocol sensitivity, not a robust advantage.
- Seed42 predictor z TME-zero: frozen probe drops 0.785→0.707 while refit recovers 0.783; TME-shuffle frozen is 0.787; selected `z_cell` is TME-invariant by construction.

## Capacity controls

TME hidden512 z_cell (3 seeds) 0.7919 vs no-TME hidden512 0.7743 (Δ +0.0176 [0.0035, 0.0206]); vs trainable-matched hidden736 0.7795 (Δ +0.0125 [0.0005, 0.0170]); vs total-matched hidden656 0.7816 (Δ +0.0103 [0.0013, 0.0192]). Capacity explains part of the TME gap; residual structural differences (predictor input width, graph) remain and are not pure biological evidence.

## External cohorts (previously inspected, descriptive)

Fair PCA cross-cohort frozen / within-cohort refit: GSE115978 0.8822 / 0.8559; GSE253352 0.8114 / 0.8276. Selected JEPA (5-seed means): GSE115978 0.7577 / 0.7444; GSE253352 0.7075 / 0.7017. All paired differences negative (Level 0). External independence is partial; no Level 4 claim.

## Negative findings and evidence boundary

- No condition shows a statistically supported JEPA advantage over fairly selected PCA; primary endpoint is negative with CI entirely below 0.
- Level 4 independent generalization is unavailable because the revised test and both external cohorts were previously inspected.
- Functional masking did not outperform random masking; exploratory BH-significant contrasts favored random masking in several conditions.
- The full narrative and limitations are in `docs/research_report.md` / `docs/research_report_cn.md`.
