# Source Description of Public Aggregate Tables

These files are curated, path-stripped aggregate tables derived from the completed RC4 controlled study (research iteration RC4, public candidate 1.0.0rc1). They contain no raw expression data, patient identifiers, per-cell predictions, model weights or private logs.

## Cohort / protocol summary

- **Revised TMEAtlas panel**: 430,966 cells, 3,015 genes, 250 `study__sample` proxy groups, 35,595 CD8+ T target cells; split-first splits: train 11,835 target cells/122 groups, validation 11,752/24 groups, test 12,008/26 groups (test is a **previously inspected evaluation cohort**).
- **External cohorts (descriptive; previously inspected)**: GSE115978 (1,759 CD8+ target cells / 31 groups; 217 panel genes missing filled with training mean) and GSE253352 (23,223 CD8+ target cells / 8 patients; 54 missing genes filled with training mean). Labels are cohort-relative expression proxies; independence evidence is partial.
- **Labels**: expression-derived proxy from an 8-core-gene panel (train-calibrated CDF/median split in revised data); functional T-cell exhaustion requires separate validation.
- **Primary evaluation protocol**: revised test, full input, frozen train-fit logistic probe selected on validation, 5 pre-registered seeds (42,1,2,3,4); fair PCA deterministic.
- **Reference protocol**: RC3-style GroupKFold out-of-fold refit probe inside the evaluated cohort (secondary/descriptive; transductive within test).
- **Aggregation**: group-level (study__sample/patient) percentile bootstrap, `n_boot=1000`, `seed=42`; paired comparisons use identical cells/groups and identical group resamples; mean-over-seeds paired bootstrap averages per-seed paired differences draw-by-draw.

## How the tables were curated

- Paths to local checkpoints, prediction files and internal directories were removed.
- Non-relevant internal columns were dropped; quantitative values were preserved exactly from the source aggregate tables (values can be verified against the reports and `scripts/analysis/public_benchmark_summary.py`).
- Internal research iteration labels (RC3/RC4) are retained where they describe protocol provenance and must not be interpreted as public package versions (public candidate version is `1.0.0rc1`).
- Non-public per-cell files, patient-level tables, raw matrices and weights are excluded and were never placed in this repository.
