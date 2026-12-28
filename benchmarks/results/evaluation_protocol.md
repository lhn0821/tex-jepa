# Evaluation Protocol for Public Aggregate Results

## Four protocols kept separate

1. **Frozen train-fit probe (primary)**: LogisticRegression(`class_weight='balanced'`, solver `lbfgs`, max_iter 2000) fitted once on revised training representations with `C` selected on validation only; applied unchanged to the evaluated test/external cohort. No test labels are used for fitting or selection.
2. **Refit GroupKFold OOF probe (secondary / historical RC3 style)**: probe refit inside the evaluated cohort with GroupKFold (5 folds, C=1) so cells from one `study__sample` group never span train/held-out folds. This protocol is transductive within the evaluated cohort and can adapt to condition-specific feature changes.
3. **Within-cohort grouped evaluation**: independent unit = study__sample group/patient; group-level percentile bootstrap (n=1000, seed=42).
4. **Cross-cohort frozen probe**: train-fit probe applied unchanged to external cohort; never fitted on external labels; external cohort labels are cohort-relative proxies.

## Input fairness

- Every method in a given condition sees the **same visible gene mask** (full input, shared random 50% mask, or shared functional-module mask). PCA is fitted on the same masked training matrix and evaluated on the same masked test cells; no method receives hidden extra genes.
- Measured visible fractions in the revised test split: shared random mask 0.5000 ± 0.0090; shared functional mask 0.4882 ± 0.0502 (functional modules vary in size).
- TME profiles are sample-level mean expression summaries (not spatial data). `z_cell` is the cell-encoder output and does not use TME input by construction; `z` is predictor output combining `z_cell` and `z_tme`.

## Metrics and inference

- Primary metric: AUROC. Key secondary: AUPRC, balanced accuracy, macro-F1, accuracy, precision, recall, Spearman correlation with the continuous proxy score.
- Cells are never treated as independent samples; groups are the resampling unit.
- Pre-registered primary contrast: selected JEPA − validation-selected fair PCA on full input, frozen train-fit probe, mean over seeds 42/1/2/3/4.
- Secondary family: Holm step-down; exploratory family: Benjamini-Hochberg FDR. Non-significance is not equivalence.
- Evidence levels: 0 = reference matches or leads; 1 = observed; 2 = repeatable (positive across all 5 pre-registered seeds); 3 = statistically supported (fair protocol + CI + multiplicity); 4 = independent generalization (requires independent confirmatory data; **unavailable** here because cohorts were previously inspected).
