"""RC2 engineering regression tests: formal entrypoints, clean/wheel imports,
overwrite protection, input validation and original-archive immutability."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import zipfile
from pathlib import Path

import pandas as pd
import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _tiny_script_config(tmp_path: Path) -> tuple[Path, Path]:
    cfg = {
        "seed": 42,
        "data": {
            "demo": True, "h5ad_path": None, "npz_path": str(tmp_path / "demo.npz"),
            "n_patients": 14, "n_cells_per_patient": 25, "n_genes": 100,
            "target_cell_type": "CD8_T",
            "tme_cell_types": ["CD4_T", "Treg", "NK", "Macrophage", "Monocyte", "DC", "B", "CAF", "Endothelial", "Tumor"],
            "split_mode": "patient", "exclude_label_genes": True,
            "hvg_top": 0, "min_genes": 0, "max_pct_mt": 100.0,
            "train_frac": 0.7, "val_frac": 0.15, "test_frac": 0.15,
            "standardize_genes": True, "deterministic_eval": True,
        },
        "model": {"hidden_dim": 24, "latent_dim": 8, "cell_layers": 1, "tme_layers": 1,
                  "predictor_layers": 1, "dropout": 0.0, "ema_decay": 0.99},
        "masking": {"strategy": "pathway", "mask_ratio": 0.4, "n_modules": 8, "module_genes_path": None},
        "loss": {"lambda_var": 0.05, "lambda_cov": 0.01},
        "train": {"epochs": 1, "batch_size": 64, "lr": 0.005, "weight_decay": 1e-4, "grad_clip": 1.0,
                  "precision": "fp32", "device": "cpu", "num_workers": 0, "log_every": 100,
                  "ckpt_dir": str(tmp_path / "checkpoints")},
        "eval": {"probe_epochs": 10, "n_splits": 2, "n_bootstrap": 10, "bootstrap_seed": 42,
                 "deterministic_eval": True},
    }
    cfg_path = tmp_path / "config.json"
    cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    return cfg_path, tmp_path / "demo.npz"


def test_all_formal_scripts_import_without_error():
    """Every script module must import cleanly (including texjepa.data.loading)."""
    scripts = [
        "make_demo_data.py", "prep_tmeatlas.py", "prep_external.py", "train.py", "eval.py",
        "eval_transfer_probe.py", "eval_subtype.py", "export_train_gene_stats.py",
        "preflight_real_data.py", "attach_input_contract.py", "verify_release.py",
        "analysis/representation_diagnostics.py", "analysis/frozen_vs_refit_probes.py",
        "analysis/public_benchmark_summary.py", "visualization/generate_assets.py",
    ]
    code = (
        "import runpy, sys\n"
        f"scripts = {scripts!r}\n"
        "for s in scripts:\n"
        "    runpy.run_path('scripts/' + s, run_name='__public_import_check__')\n"
        "print('IMPORTED', len(scripts))\n"
    )
    res = subprocess.run([sys.executable, "-c", code], cwd=str(ROOT), capture_output=True, text=True, timeout=180)
    assert res.returncode == 0, res.stderr[-2000:]
    assert "IMPORTED" in res.stdout


@pytest.mark.parametrize("script", ["scripts/train.py", "scripts/eval.py", "scripts/make_demo_data.py"])
def test_formal_cli_help(script):
    res = subprocess.run([sys.executable, script, "--help"], cwd=str(ROOT), capture_output=True, text=True, timeout=120)
    assert res.returncode == 0, res.stderr[-1000:]
    assert "usage:" in res.stdout.lower()


def test_make_demo_train_eval_chain_and_overwrite_guards(tmp_path):
    cfg_path, npz_path = _tiny_script_config(tmp_path)
    # 4) make_demo_data minimal generation
    r = subprocess.run([sys.executable, "scripts/make_demo_data.py", "--config", str(cfg_path), "--out", str(npz_path)],
                       cwd=str(ROOT), capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr[-1500:]
    assert npz_path.exists() and npz_path.stat().st_size > 0
    # 5) formal training + checkpoint save
    r = subprocess.run([sys.executable, "scripts/train.py", "--config", str(cfg_path), "--tag", "pubt", "--seed", "42"],
                       cwd=str(ROOT), capture_output=True, text=True, timeout=180)
    assert r.returncode == 0, r.stderr[-2000:]
    ckpt = tmp_path / "checkpoints" / "texjepa_pubt.pt"
    assert ckpt.exists()
    state = torch.load(ckpt, map_location="cpu", weights_only=False)
    assert {"model", "cfg", "history", "metrics", "metadata"}.issubset(state.keys())
    # 6/7) formal evaluation reloads checkpoint, writes result JSON
    out = tmp_path / "eval_out.json"
    r = subprocess.run([sys.executable, "scripts/eval.py", "--config", str(cfg_path), "--ckpt", str(ckpt),
                        "--out", str(out), "--baselines"], cwd=str(ROOT), capture_output=True, text=True, timeout=180)
    assert r.returncode == 0, r.stderr[-2000:]
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert {"Tex-JEPA", "PCA+LogReg", "MLP", "AutoEncoder", "Vanilla-JEPA", "_metadata"}.issubset(payload.keys())
    assert 0.0 <= payload["Tex-JEPA"]["test"]["auroc"] <= 1.0
    assert payload["_metadata"]["protocol"] == "within_cohort_grouped_cv"
    assert payload["_metadata"]["evaluation_protocol"] == "within_cohort_grouped_cv"
    # 20) refuse overwriting existing checkpoint / output without --overwrite
    before_out = out.read_bytes()
    r2 = subprocess.run([sys.executable, "scripts/train.py", "--config", str(cfg_path), "--tag", "pubt"],
                        cwd=str(ROOT), capture_output=True, text=True, timeout=120)
    assert r2.returncode != 0 and "Refusing to overwrite" in (r2.stderr + r2.stdout)
    r3 = subprocess.run([sys.executable, "scripts/eval.py", "--config", str(cfg_path), "--ckpt", str(ckpt),
                         "--out", str(out)], cwd=str(ROOT), capture_output=True, text=True, timeout=120)
    assert r3.returncode != 0 and "Refusing to overwrite" in (r3.stderr + r3.stdout)
    assert out.read_bytes() == before_out
    r4 = subprocess.run([sys.executable, "scripts/eval.py", "--config", str(cfg_path), "--ckpt", str(ckpt),
                         "--out", str(out), "--overwrite"], cwd=str(ROOT), capture_output=True, text=True, timeout=180)
    assert r4.returncode == 0, r4.stderr[-1500:]


def test_wheel_contents_and_isolated_import(tmp_path):
    dist = tmp_path / "dist"
    r = subprocess.run([sys.executable, "-m", "pip", "wheel", ".", "--no-deps", "--no-build-isolation", "-w", str(dist), "-q"],
                       cwd=str(ROOT), capture_output=True, text=True, timeout=240)
    assert r.returncode == 0, r.stderr[-2000:]
    wheels = list(dist.glob("*.whl"))
    assert len(wheels) == 1
    with zipfile.ZipFile(wheels[0]) as z:
        names = z.namelist()
    assert any(n.endswith("texjepa/data/loading.py") for n in names)
    assert any(n.endswith("texjepa/cli.py") for n in names)
    for mod in ("texjepa/evaluation/statistics.py", "texjepa/benchmark/metadata.py",
                "texjepa/utils/seeding.py", "texjepa/demo.py"):
        assert any(n.endswith(mod) for n in names), mod
    target = tmp_path / "site"
    r2 = subprocess.run([sys.executable, "-m", "pip", "install", "--no-deps", "--target", str(target), str(wheels[0]), "-q"],
                        capture_output=True, text=True, timeout=120)
    assert r2.returncode == 0, r2.stderr[-1500:]
    check = (
        f"import sys; sys.path.insert(0, {str(target)!r}); "
        "import texjepa, texjepa.data.loading as l, texjepa.cli as c; "
        f"assert l.__file__.startswith({str(target)!r}), l.__file__; "
        f"assert c.__file__.startswith({str(target)!r}), c.__file__; "
        "print('WHEEL_IMPORT_OK', texjepa.__version__)"
    )
    r3 = subprocess.run([sys.executable, "-c", check], cwd=str(tmp_path), capture_output=True, text=True, timeout=120)
    assert r3.returncode == 0, r3.stderr[-1500:]
    assert "WHEEL_IMPORT_OK" in r3.stdout


def test_h5ad_tests_require_anndata_not_skip():
    import importlib.util

    assert importlib.util.find_spec("anndata") is not None, "anndata must be installed via dev extras (no silent skip)"
    assert importlib.util.find_spec("h5py") is not None


def test_missing_file_and_invalid_label_errors(tmp_path):
    from texjepa.data.dataset import load_h5ad

    with pytest.raises(FileNotFoundError, match="H5AD input not found"):
        load_h5ad(str(tmp_path / "does_not_exist.h5ad"))
    import anndata as ad

    n, g = 8, 12
    obs = pd.DataFrame({
        "patient_id": ["P1"] * n, "sample_id": ["S1"] * n, "cell_type": ["CD8_T"] * n,
        "exhaustion_score": [0.0] * n,
        "exhaustion_label": [0, 1, 2, 0, 1, -3, 0, 1],
    })
    a = ad.AnnData(X=pd.DataFrame(1.0, index=range(n), columns=[f"G{i}" for i in range(g)]).to_numpy(),
                   obs=obs, var=pd.DataFrame(index=[f"G{i}" for i in range(g)]))
    p = tmp_path / "bad_labels.h5ad"
    a.write_h5ad(p)
    with pytest.raises(ValueError, match="Invalid exhaustion_label"):
        load_h5ad(str(p), target_cell_type="CD8_T", tme_cell_types=None, exclude_labels=False,
                  min_genes=0, max_pct_mt=100, hvg_top=0, already_lognormalized=True)


def test_no_src_python_file_is_gitignored():
    src_py = [str(p.relative_to(ROOT)) for p in (ROOT / "src").rglob("*.py")]
    assert src_py
    if (ROOT / ".git").exists():
        for rel in src_py:
            r = subprocess.run(["git", "check-ignore", "-q", rel], cwd=str(ROOT))
            assert r.returncode != 0, f"source file is ignored by git: {rel}"
    else:
        ignore_lines = {line.strip() for line in (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()}
        assert "*.py" not in ignore_lines and "src/" not in ignore_lines and "src" not in ignore_lines


def test_release_files_are_clean_of_private_material():
    """Public candidate must not ship raw human data, weights, or private path literals."""
    forbidden_suffixes = {".h5ad", ".h5", ".pt", ".pth", ".ckpt", ".npz", ".parquet", ".feather"}
    bad = []
    for base in ("src", "scripts", "configs", "benchmarks", "docs", "notebooks", "assets", "examples", "tests"):
        root = ROOT / base
        if not root.exists():
            continue
        for p in root.rglob("*"):
            if p.is_file() and p.suffix.lower() in forbidden_suffixes:
                bad.append(str(p.relative_to(ROOT)))
    assert bad == [], f"disallowed data/checkpoint files in public repository: {bad}"
    for rel in ("README.md", "DATA_USAGE.md", "MODEL_CARD.md"):
        text = (ROOT / rel).read_text(encoding="utf-8")
        for needle in ("/data/users", "srv01", "BEGIN PRIVATE KEY", "ssh://", "git@", "password=", "api_key="):
            assert needle.lower() not in text.lower(), f"private literal {needle!r} found in {rel}"
