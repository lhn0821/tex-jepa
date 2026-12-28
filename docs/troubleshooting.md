# Troubleshooting

## `ModuleNotFoundError: texjepa` after installation

Activate the same virtual environment used for installation (`source .venv/bin/activate`) and verify `python -c "import texjepa; print(texjepa.__file__)"`. For direct source execution without installation, `examples/quickstart.py` adds the repository `src/` to `sys.path`; formal scripts assume the package is installed.

## `pip install` hangs or fails without internet

The environment may not reach a package index. Options:
- Use your organization's offline wheelhouse/mirror.
- If dependencies are already present, run `PIP_NO_BUILD_ISOLATION=0 PIP_NO_INDEX=1 python -m pip install --no-deps .` (the `PIP_NO_BUILD_ISOLATION=0` value is the pip convention used in validation to disable build isolation offline).
- For wheel test/build offline, ensure `setuptools>=68` is present and use `--no-build-isolation`/`--no-index` with a local source of build requirements.

## Demo error: pandas/matplotlib missing

Install visualization/demo extras: `python -m pip install -e ".[viz]"` (core includes pandas; Matplotlib is in `[viz]`).

## `texjepa demo` refuses/throws validation errors about patients

Use at least 10 synthetic patients so train/validation/test groups are all non-empty (default 20). The quickstart example uses 12 patients minimum.

## H5AD scripts fail with missing anndata/h5py

Install data extras: `python -m pip install -e ".[data]"`. Real data are not included; follow `docs/datasets.md` and use authorized local files.

## Notebook kernel not found in a clean environment

Install dev extras and register the clean environment's kernel, for example:
```bash
python -m pip install -e ".[dev]"
python -m ipykernel install --prefix .venv --name texjepa_clean
jupyter nbconvert --to notebook --execute notebooks/01_quickstart.ipynb --output outputs/01_quickstart_executed.ipynb
```

## Browser test fails on images/console

Serve the website directory over localhost with a static server (for example `python -m http.server 8000 --directory website`); do not open `index.html` via `file://` if relative resources fail in your browser. For browser checks, verify layout at desktop, tablet and mobile widths and confirm there are no console errors or failed local requests.

## Numerical differences from public aggregate tables

Public aggregate tables are fixed outputs from the controlled RC4 study; re-running training on different hardware/data versions can produce small numerical differences. Do not compare numbers across protocols (legacy/revised/synthetic) as one ranking.
