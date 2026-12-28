# Evaluation Protocol

Detailed public protocol documentation is in `benchmarks/results/evaluation_protocol.md` and machine-readable metadata in `configs/benchmark/public_protocol.json`.

## Protocol names used by `scripts/eval.py`

- `training_diagnostics` — monitoring on training/validation splits; not a held-out performance claim.
- `within_cohort_grouped_cv` — GroupKFold OOF probe inside a cohort.
- `held_out_evaluation` — held-out split evaluation (still previously inspected if it is the revised test split).
- `external_cohort_evaluation` — external cohort evaluation with baselines fitted on training data.
- `frozen_probe_transfer` — frozen train-fit probe applied to a target cohort.
- `in_sample_diagnostic` — probe fitted on the same cohort; diagnostic only.

## Public primary endpoint

Selected JEPA (`random_tme`, `z_cell`) minus validation-selected fair PCA (`n_components=200`, `C=0.01`), full input, revised test split, frozen train-fit probe, mean over 5 pre-registered seeds: **Δ −0.0201** (95% CI [−0.0453, −0.0157]); evidence level **0**.

## Evaluation rules for users

- Never use evaluation/test labels to select checkpoints, readouts, features, masks or `C`.
- Keep the frozen and refit protocols separate; do not report a refit result as a frozen-probe result.
- Report all pre-registered seeds; include the status and outcome of every run.
- Treat cells as clustered within patient/sample groups; use group-level resampling.
- Do not compare numbers across protocols (legacy vs revised vs synthetic) as if they were a single ranking.
