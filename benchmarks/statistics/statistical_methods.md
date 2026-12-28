# Statistical Methods (Public Summary)

- **Independent unit**: `study__sample` proxy group in TMEAtlas and sample/patient group in external cohorts; cells are never treated as independent patients.
- **Uncertainty**: group-level percentile bootstrap (n=1000, seed=42) resampling groups with replacement; paired comparisons resample identical groups/cells for both methods, preserving pairing.
- **Multi-seed aggregation**: mean, sample SD, median, min/max and per-seed values for pre-registered seeds 42/1/2/3/4 (formal JEPA families); multi-seed paired summary averages per-seed paired differences draw-by-draw.
- **Multiplicity**: one pre-registered primary contrast (unadjusted); declared secondary family Holm step-down; exploratory comparisons BH-FDR (q-values in `benchmarks/results/paired_comparisons.csv` note/multiple-testing provenance and in the research report).
- **Effect size**: mean paired difference with 95% CI; standardized paired effect reported for the primary contrast in the public report. Non-significance is not equivalence.
- **Evidence levels**: 0 reference matches or leads; 1 observed; 2 repeatable across all 5 seeds; 3 statistically supported (fair protocol + CI + multiplicity); 4 independent generalization (unavailable because all available evaluation cohorts were previously inspected).
- **Limitations**: 26 test groups produce coarse discrete CIs; seeds represent training randomness, not biological replication; bootstrap p-values are descriptive; multiple comparison correction does not create independence.
