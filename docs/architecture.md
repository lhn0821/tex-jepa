# Model Architecture

![Tex-JEPA architecture](../assets/architecture/architecture.png)

*Accurate schematic of the public implementation; `z_cell` is the cell-encoder output and `z` is the predictor output.*

## Components

1. **Expression input**: standardized log-normalized expression vectors over the gene panel (reference benchmark: 3,015 genes, clipped to [-10, 10]).
2. **Gene masking**: context view with a deterministic per-cell mask (functional-module or random masking; nominal 50% context). Target view is the unmasked expression vector.
3. **Cell Encoder**: MLP `n_genes → hidden_dim → hidden_dim → latent_dim` with LayerNorm, GELU and dropout. Reference: hidden 512, latent 128. L2-normalized output is `z_cell`.
4. **Target Encoder**: EMA copy of the cell encoder with stop-gradient; produces target latent for the prediction objective.
5. **TME Encoder** (optional): MLP `n_genes → 512 → 512 → 128` applied to sample-level TME mean-expression profiles; L2-normalized output `z_tme`.
6. **Predictor**: takes `concat(z_cell, z_tme)` (input 256 when TME enabled; 128 when disabled) through an MLP to output `z ∈ R^128`.
7. **Objective**: latent prediction loss between predictor output and target latent plus variance/covariance regularization (VICReg-style terms; reference `lambda_var=0`, `lambda_cov=0.01`, but see configs for current values).
8. **Linear probe / evaluation**: frozen train-fit linear probe (primary) or GroupKFold OOF refit probe (secondary) on `z` or `z_cell`, with group-level uncertainty.

## Important distinction: z_cell vs z

- `z_cell` = cell-encoder output. Its inputs come exclusively from the cell expression profile. TME shuffle/zero cannot change it.
- `z` = predictor output. It combines cell and TME latents when TME is enabled; TME ablations can affect `z`.

## Capacity confounding

Enabling the TME branch adds the TME encoder (**1,878,542 parameters**) and widens the predictor input from 128 to 256, changing trainable parameters, total parameters and forward compute. In the reference audit: TME hidden512 has 6,884,010 total / 4,742,812 online trainable parameters vs no-TME hidden512 4,939,676 / 2,798,478; forward cost 9.45 vs 5.58 MFLOPs/cell; float32 storage 26.26 vs 18.84 MB. Capacity-matched no-TME controls are provided in the public results; residual structural differences remain (predictor input width and TME encoder graph). See `benchmarks/results/model_capacity_audit.csv` and `docs/methodology.md`.
