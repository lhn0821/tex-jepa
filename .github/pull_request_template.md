## Summary

What does this change do and why?

## Verification

- [ ] `pytest -q` passes.
- [ ] `ruff check .` passes.
- [ ] `python scripts/analysis/public_benchmark_summary.py` runs.
- [ ] `python examples/quickstart.py --out-dir outputs/demo` runs (CPU synthetic demo only).
- [ ] If notebooks changed, they were executed cleanly and all output paths were verified to exclude private locations.

## Scientific integrity and privacy checklist

- [ ] No raw human data, H5AD files, patient-level or clone-level records, per-cell predictions, model weights or private logs are added.
- [ ] No credentials, tokens, SSH addresses, personal server paths or internal work records are added.
- [ ] Any numerical claim is traceable to a public aggregate table or a documented synthetic demo; no fabricated results, citations, DOIs, repository URLs or GitHub Actions status.
- [ ] Fair baselines and negative/uncertain results are not hidden or weakened.
- [ ] Previously inspected cohorts and evidence-level limits remain explicit; no clinical, causal or patient-level claims are added.
- [ ] Original historical research artifacts are not modified by this change.

## Notes for reviewers

Mention any remaining risk, unverified compatibility (for example Python versions not executed), or follow-up work.
