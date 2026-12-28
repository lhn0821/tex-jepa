# Limitations

1. **Previously inspected evaluation cohorts**: the revised test split and both external cohorts were inspected in earlier research iterations; no untouched independent confirmatory cohort exists. Level 4 evidence is impossible with the available data.
2. **Proxy labels**: the exhaustion label is an expression-derived proxy from 8 core genes, not functionally validated T-cell exhaustion; 10 activation/cytotoxic genes remain in the panel.
3. **Group proxies**: the 250 TMEAtlas `study__sample` groups are not proven independent patients; the test split has only 26 groups, so confidence intervals are coarse/discrete.
4. **External validity**: external cohorts have few groups/patients (31 sample groups; 8 patients), cohort-relative labels, platform/domain shift, and missing panel genes imputed with training mean. Independence is partial.
5. **Capacity & structural confounding**: the TME branch changes predictor input width 128→256, parameter count and graph; matched controls cannot equalise all structural differences. TME-vs-no-TME differences are not pure biological mechanism evidence.
6. **Probe protocol sensitivity**: within-cohort refit probes are transductive/adaptive and can absorb condition-specific changes; frozen probes are preferred but depend on training data quality and fixed threshold.
7. **Diagnostics are descriptive**: effective rank/anisotropy/redundancy do not prove complete representation collapse or a causal mechanism; CKA does not imply task utility.
8. **Baseline scope**: PCA is deterministic; AutoEncoder and supervised MLP are single-seed references; capacity controls use 3 seeds; grid selections are finite. Broader hyperparameter searches could change results.
9. **Hardware/timing**: training/inference timing was measured on shared hardware and is approximate; no dedicated-hardware benchmark claim is made.
10. **Licensing/redistribution**: raw data and patient-level materials are not included; users must confirm data licenses and permissions independently. No clinical, causal, regulatory or commercial claim is made.
