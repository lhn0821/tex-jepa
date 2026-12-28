# Quick Start: CPU Synthetic Demo

The quickest way to explore Tex-JEPA is the synthetic demonstration. It uses random synthetic data, requires no GPU or network download, and is clearly marked **SYNTHETIC DATA — DEMONSTRATION ONLY**.

## Option A: CLI

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[viz]"
texjepa demo --out-dir outputs/demo
```

## Option B: example script

```bash
python examples/quickstart.py --out-dir outputs/demo
```

Smaller/faster demo:

```bash
python examples/quickstart.py --out-dir outputs/demo --patients 12 --cells-per-patient 40 --genes 120 --epochs 1 --seed 7
```

## Outputs (inside `outputs/demo/`)

- `metrics.json` — demo metrics, environment, checks and synthetic-data warning.
- `evaluation.csv` — comparison of Tex-JEPA z, z_cell, PCA+LogReg and supervised LogReg on synthetic test data.
- `embeddings.npy`, `z_cell_embeddings.npy`, `embeddings_index.csv`.
- `training_loss.png`, `model_comparison.png`, `summary.html`.
- `checkpoints/demo_texjepa.pt` — synthetic demo checkpoint only.

The demo runs on CPU in a few seconds on a typical laptop (measurement: 1.39 s internal runtime, 3.59 s wall time, peak RSS ~479 MB on macOS arm64 / Python 3.12.16 / PyTorch 2.16.0 CPU, default settings). **These numbers are environment-specific and synthetic demo metrics are not scientific results.**

## Interpreting the demo

The synthetic demo demonstrates the mechanics of leakage-controlled synthetic data generation, gene-marker exclusion, masking, model training, representation extraction, patient-grouped linear probing, baseline comparison and report generation. Synthetic AUROC values depend on the random synthetic construction and do not estimate performance on real single-cell data.

For real aggregate findings, read `docs/results.md`, `benchmarks/README.md` and `docs/research_report.md`.
