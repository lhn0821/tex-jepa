# Representation Geometry

![Representation geometry](../assets/figures/representation_geometry.png)

*Public aggregate diagnostics on the revised test full input (seed42/real checkpoints; aggregate values only).*

## What the diagnostics show

- JEPA outputs have much lower entropy-based effective rank than their nominal width: predictor `z` **4.86 / 128**, cell `z_cell` **5.23 / 128**, while PCA(512) has **219.14 / 512**, PCA(50) **13.34 / 50** and AutoEncoder latent **36.27 / 128**.
- Across the measured JEPA 128-d outputs, top-10 spectral energy is high (about 0.97–0.996), mean pairwise cosine is substantial (about 0.58–0.74; functional+TME seed42: 0.709 for `z`, 0.684 for `z_cell`; random+TME seed42 `z_cell`: 0.582) and mean absolute off-diagonal correlation is elevated (about 0.34–0.41), consistent with anisotropic / redundant geometry.
- No dimensions have variance below 1e-8 in the measured outputs; this is better described as severe anisotropy / partial collapse-like compression, **not** complete rank-1 collapse.

## How to run

```bash
python scripts/analysis/representation_diagnostics.py --out-dir outputs/representation_diagnostics
# or with your own arrays:
python scripts/analysis/representation_diagnostics.py --input-npz my_embeddings.npz --out-dir outputs/diag
```

The script writes `representation_metrics.csv`, `representation_metrics.json` and `effective_rank.png`. Notebook `notebooks/02_representation_geometry.ipynb` walks through the concepts using synthetic matrices and public aggregate tables.

## Interpretation boundary

Effective rank is a continuous geometric summary; it is not a count of genes or literal biological dimensionality, and it does not prove complete collapse or a causal mechanism. Geometry diagnostics complement downstream probing but do not replace it.
