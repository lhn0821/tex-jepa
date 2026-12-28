# Data Dictionary for Public Aggregate CSV Tables

All files are comma-separated aggregate tables. No per-cell, patient-level or private records are present. Missing values are blank/NaN. Method keys are stable identifiers used by `scripts/analysis/public_benchmark_summary.py`.

## `model_comparison.csv` (10 rows)

| column | meaning |
|---|---|
| `method_key` | stable method identifier (`pca_fair`, `selected_jepa`, `pca_hist`, `autoencoder`, `mlp`, `noTME_zcell`, `func_zcell`, `random_zcell`, `jepa_cell_encoder`, `func_z`) |
| `method` | display name |
| `protocol` | `revised_test_full_input_frozen_train_fit_probe` |
| `cohort_status` | `previously inspected evaluation cohort` |
| `rc3_auroc_reference` | historical RC3 reference value/text (different refit protocol; not directly comparable; `*` = different protocol or readout not evaluated) |
| `rc4_auroc_mean`, `rc4_auroc_sd` | mean and sample SD across reported seeds (deterministic methods have blank SD) |
| `auroc_per_seed_values` | semicolon-separated per-seed AUROC values |
| `auprc_mean`, `balanced_accuracy_mean` | mean secondary metrics (same protocol) |
| `n_seeds` | number of seeds contributing to mean/SD |
| `params` | total model/projection parameters (PCA rows are projection+probe counts) |
| `train_time` | measured training/probe time description (shared hardware; approximate) |
| `delta_vs_fair_pca` | paired mean AUROC difference (method − fair PCA) for the primary protocol; 0 for reference fair PCA |
| `ci_low`, `ci_high` | 95% paired group-bootstrap CI of the difference |
| `p_boot` | two-sided paired bootstrap p-value (descriptive, multiplicity-unadjusted) |
| `q_exploratory` | BH-FDR q-value within non-primary/non-reference exploratory comparisons (blank for primary/reference) |
| `evidence_level` | `Reference`, `L0`, or `L0 (pre-registered primary)`; see protocol definitions |
| `note` | concise interpretation/context |

## `representation_metrics.csv` (34 rows)

One row per model/readout/split/condition with `test` + `full_input` diagnostic values (aggregate only). Columns include `model_id`, `readout`, `split`, `condition`, `dim`, `n_cells`, `singular_values_first10`, `effective_rank`, `effective_rank_normalized`, `participation_ratio`, `top1_energy_ratio`, `top5_energy_ratio`, `top10_energy_ratio`, `cumvar_at_10/32/64/128`, `n_dims_for_90pct`, `max_rank`, variance metrics (`mean_dim_var`, `median_dim_var`, `min_dim_var`, `max_dim_var`, `dim_var_cv`, dead/low-variance dimension counts), correlation metrics (`mean_abs_offdiag_corr`, `median_abs_offdiag_corr`, `p95_abs_offdiag_corr`, `max_abs_offdiag_corr`, `frac_abs_corr_gt_0.9`), cosine/uniformity metrics (`pairwise_cosine_mean/std/p05/p95`, `cosine_positive_fraction`, `row_l2_mean/std`, `uniformity_log_est`, `n_pairs`) and descriptive frozen-probe columns (`probe_selected_C`, `probe_val_auroc`, `probe_test_frozen_auroc`). Effective rank is an entropy-based geometric summary, not a literal count of genes or biological dimensions.

## `representation_level_benchmark.csv` (18 rows)

One row per seed42 representation/readout under identical full-input protocol: `model_id`, `resolved_model_id`, `readout`, `label`, `embedding_dim`, `val_auroc`, `selected_C`, `test_frozen_auroc`, `test_frozen_auprc`, `test_frozen_balanced_accuracy`, `test_frozen_macro_f1`, `test_frozen_accuracy`, `test_frozen_precision`, `test_frozen_recall`, `test_frozen_spearman`, `test_refit_C1_auroc`, `test_refit_C1_auprc`, `test_refit_C1_balanced_accuracy`, `test_refit_C1_macro_f1`, `n_cells`, `n_groups`, `effective_rank`, `effective_rank_normalized`, `mean_dim_var`, `mean_pairwise_cosine`, `mean_abs_offdiag_corr`.

## `model_capacity_audit.csv` (21 rows)

Architecture/parameter/FLOP audit without local paths: `model_id`, `source`, `family`, `seed`, `hidden_dim`, `latent_dim`, `uses_tme`, `total_params`, `trainable_params_online`, `frozen_target_encoder_params`, `cell_encoder_params`, `tme_encoder_params`, `predictor_params`, `predictor_input_dim`, parameter ratios and percentage deltas vs TME hidden512, `param_storage_mb_float32`, `forward_flops_per_cell`, `forward_mflops_per_cell`, `approx_train_flops_per_cell_order`, `status`.

## Capacity control tables

- `capacity_control_summary.csv` (128 rows): `group`, `readout`, `protocol`, `metric`, `n_seeds`, `mean`, `sd`, `median`, `min`, `max`, `per_seed` for groups TME_hidden512, noTME_hidden512, noTME_hidden736_trainable_matched, noTME_hidden656_total_matched (seeds 42/1/2).
- `capacity_control_pairs.csv` (352 rows): paired group-bootstrap contrasts `group_a`, `group_b`, `readout`, `protocol`, `seed` (per seed or `mean_of_3`), `metric`, `value_a`, `value_b`, `observed_diff`, bootstrap summaries/CI, `fraction_gt_zero`, `p_boot_two_sided`, `n_valid_boot`.

## `masking_robustness.csv` (166 rows)

`family`, `model_id`, `seed`, `readout`, `condition` (`full_input`, `shared_random_mask50`, `shared_functional_mask50`, `model_native_mask50`), `protocol`, `selected_C`, `selection_val_auroc`, `training_masking`, `eval_masking`, `visible_fraction_mean`, `visible_fraction_std`, `mask_seed_rule`, `mask_consistency`, `native_equiv_condition`, metrics (`auroc`, `auprc`, `accuracy`, `balanced_accuracy`, `macro_f1`, `precision`, `recall`, `spearman_score`), `n_cells`, `n_groups`.

## `paired_comparisons.csv` (AUROC rows)

Paired group-bootstrap comparisons on identical cells/groups: `comparison_id`, `comparison_type`, `comparison_family`, `dataset`, `condition`, `protocol`, `readout`, `seed`, `metric` (`auroc`), `value_a`, `value_b`, `observed_diff` (A−B), `bootstrap_mean_diff`, `bootstrap_sd_diff`, `ci_low`, `ci_high`, `fraction_gt_zero`, `p_boot_two_sided`, `n_valid_boot`, `note`, `n_seeds_paired`.

## `evidence_levels.csv` (9 rows)

`comparison`, `comparison_id`, `condition`, `protocol`, `n_seeds`, `seed_auroc_diffs`, `positive_seeds`, `mean_seed_auroc_diff`, `ci_low`, `ci_high`, `p_boot_two_sided`, `evidence_level`, `level_definition`, `independent_confirmatory`, `previously_inspected_data`, `max_achievable_level`, `directly_comparable`, `additional_compute_cost`.

## `external_validation.csv` (24 rows) / `cohort_independence.csv` (2 rows)

Aggregate external-cohort metrics for fair PCA and selected JEPA: `cohort`, `model_id`, `family`, `seed`, `readout`, `protocol` (`cross_cohort_frozen_probe_train_fit`, `within_cohort_refit_group_oof_C1`), `selected_C`, `n_cells`, `n_groups`, metrics, `val_auroc_revised`. Independence table documents cohort sizes, feature alignment/imputation and partial independence evidence.

## `probe_protocol_comparison.csv` (30 rows)

Seed42 JEPA model probe-protocol comparison: `model_id`, `readout`, `condition`, `protocol` (`frozen_train_fit_probe`, `refit_group_oof_rc3style_C1`, `refit_group_oof_Cselected`), `selected_C`, `selection_val_auroc`, metrics, prediction agreement/`vs_full_*` statistics and deltas vs full input.

## `training_dynamics.csv` (160 rows)

`model_id`, `epoch`, `train_loss`, `val_loss` from real training logs (20 epochs per model); no fabricated curves.

## `representation_cka_matrix.csv` (27×27)

Linear CKA similarity matrix across representations on a deterministic sampled subset of identical test cells; first column `representation` labels rows and columns.

## `model_selection_audit.csv` (16 rows)

Validation-only candidate ranking: `family`, `readout`, `n_discovery_seeds`, `mean_val_auroc`, `min_val_auroc`, `max_val_auroc`, `embedding_dim`, `selected_C_seeds`, `val_auroc_seeds`, `selected_for_final`.

## `inference_cost_cpu.csv` / `inference_cost_gpu.csv`

Measured latency/memory table columns: `device`, `batch_size`, `runs`, `ms_per_batch`, `ms_per_cell`, `peak_mem_mb`, `threads`, `model_id`, `label`, `params_total`. Timing is approximate on shared hardware and uses random-shaped inputs only for cost measurement, not accuracy.

## `supervised_mlp_reference.csv` (1 row)

Single-seed supervised MLP reference (`seed=42`, labels used during training; not a frozen representation probe): model/seed/dataset/condition/protocol, parameter count, runtime, metrics.

## `rc3_reproduction.csv` (72 rows)

Exact reproduction check of RC3 controlled metrics in the RC4 environment: `model`, `condition`, `metric`, `rc3_value`, `rc4_reproduction_value`, `abs_diff`, `exact_match_1e-12` (all exact, max absolute difference 0).
