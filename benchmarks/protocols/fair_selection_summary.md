# Fair Model Selection Protocol (Summary)

Pre-registered before new RC4 model evaluation; see `configs/benchmark/public_protocol.json` for machine-readable metadata.

- **Role of splits**: train = model/probe fitting only; validation = selection only (PCA n_components × C; JEPA readout/family/probe C); test = single evaluation after freeze (previously inspected cohort; never used for selection).
- **Fair PCA grid**: `n_components ∈ {10,20,50,100,200,300,512}`, `C ∈ {0.01,0.1,1.0,10.0}`; logistic probe fitted on train PCA scores, validation AUROC selection; tie-break smaller n_components then smaller C. Selected full-input configuration: `n_components=200, C=0.01`, validation AUROC 0.819916.
- **JEPA candidate families/readouts**: functional+TME, functional no-TME, random+TME, capacity-matched no-TME controls; readouts z, z_cell, hidden/cell readouts, TME output, concatenations. Ranked by mean validation AUROC over discovery seeds 42/1/2; tie-break within 0.0005: lower dimension, simpler readout, family order, smaller C. Selected: `random_tme / z_cell`, validation mean AUROC 0.791697. Frozen selection file has `test_data_read=false`.
- **Strict separation**: model/readout/PCA-C selection used train/validation only; final test evaluation ran once after freezing. No seed was dropped; all pre-registered seeds are reported.
- **Fairness caveats**: finite PCA grid; PCA deterministic while JEPA has training randomness; capacity matching cannot fully equate predictor input width or graph; all limits are disclosed.
