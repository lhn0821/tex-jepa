# Contributing

Thank you for considering a contribution to Tex-JEPA. This is a research-preview project; scientific clarity and reproducibility take priority over benchmark rankings.

## Useful contribution areas

- Independent replication of the public aggregate benchmark checks.
- Representation geometry diagnostics and theory-grounded evaluation.
- Statistical evaluation improvements (group-aware resampling, multiplicity, uncertainty).
- Fair baselines and ablation protocols that use identical input visibility.
- Documentation, bilingual clarity, tutorials and reproducibility tooling.
- CPU-only synthetic demonstrations and test coverage.

## Ground rules

1. Never weaken or misconfigure a baseline to make a proposed model look better.
2. Never use held-out/final test labels for model selection or hyperparameter tuning.
3. Keep synthetic demonstration results clearly separated from real-data scientific claims.
4. Do not add raw human data, patient-level records, model weights, credentials or private logs.
5. Do not claim clinical, causal or regulatory utility.
6. Include tests and documentation for code changes; run `pytest` and `ruff check`.
7. Report all outcomes and their uncertainty transparently.

## Local development

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[viz,dev]"
pytest -q
ruff check .
python examples/quickstart.py --out-dir outputs/demo
```

By contributing, you agree that your original code/documentation contributions are licensed under the repository's MIT License. Third-party data remain subject to their own terms.
