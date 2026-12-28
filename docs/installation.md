# Installation

## Requirements

- Declared Python: `>=3.10` (pyproject). The public Research Preview validation was actually executed only on **Python 3.12.16** (macOS arm64, CPU). Python 3.10/3.11 are declared supported but were **not executed** in this validation environment; do not assume they were tested.
- No GPU required for the synthetic demo, notebooks or tests.
- No network access is required at runtime after dependencies are installed.

## Install from source

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[viz]"
```

Optional extras:

- `.[viz]` — adds Matplotlib for demo plots.
- `.[data]` — adds anndata and h5py for H5AD data preparation/evaluation.
- `.[dev]` — adds pytest, ruff, nbformat, nbclient, ipykernel, pandas, matplotlib, anndata, h5py.
- `.[full]` — data + visualization + development tools.

The core runtime dependencies include numpy, scipy, scikit-learn, torch, tqdm and pandas. `anndata`/`h5py` are only required if you load H5AD files; the synthetic demo uses generated arrays.

## Offline / restricted environments

If PyPI is not reachable, install dependencies from your organization's package mirror or preinstalled environment, then install this repository without dependency resolution:

```bash
python -m pip install --no-deps --no-build-isolation .
```

For wheel/sdist builds offline you also need `setuptools>=68` and a wheel-capable build environment in the active virtual environment (see `docs/reproducibility.md` for exactly what was validated).

## Verify installation

```bash
python -c "import texjepa; print(texjepa.__version__)"
texjepa version
texjepa info
texjepa validate-config configs/demo.json
```

Expected version for this candidate: `1.0.0rc1`.

## Real-data usage

Human data remain with their providers. To use authorized local TMEAtlas/GEO data, set paths in a copy of `configs/benchmark/tmeatlas_v6_revised.json` and follow `docs/datasets.md` and `docs/reproducibility.md`. Never commit raw data or patient-level materials to this repository.
