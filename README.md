<p align="center">
  <img src="assets/banner/banner.png" alt="Tex-JEPA — Single-cell Representation Learning; Controlled Evaluation of JEPA and PCA" width="100%">
</p>

# Tex-JEPA

**Can JEPA Outperform PCA in Single-Cell Representation Learning?**  
*A Controlled Study of T-cell Exhaustion, Representation Geometry and Evaluation Bias*

<p>
  <img src="assets/icons/badge_status.svg" alt="Status: Research Preview 1.0.0rc1">
  <img src="assets/icons/badge_python.svg" alt="Python 3.10+ declared, 3.12 tested">
  <img src="assets/icons/badge_license.svg" alt="License: MIT">
  <img src="assets/icons/badge_demo.svg" alt="CPU synthetic demo">
</p>

**English** | [简体中文](README_CN.md)

> **Research Preview — candidate version `1.0.0rc1` (research iteration RC4), local pre-release.** This is not a peer-reviewed publication, has no DOI, and is **not** clinical or causal evidence. Raw human data, patient-level records, model weights and per-cell predictions are **not** included.

> **Research question:** *Can a self-supervised model learn a more useful representation than a strong linear baseline on single-cell transcriptomic data?*
>
> **What we found:** Across a controlled evaluation of CD8⁺ T-cell exhaustion-related expression scores, a validation-selected **PCA + Logistic Regression** baseline remained stronger than the selected **JEPA** representation: **0.8309 vs 0.8109 ± 0.0037 AUROC** (5 seeds; paired Δ **−0.0201**, 95% CI [−0.0453, −0.0157]). The project investigates why — representation geometry, capacity confounding, probe protocols and evaluation bias — and reports the negative result transparently.

**Jump to:** [Results](#05-benchmark-results) · [Quick Start](#09-quick-start) · [Representation Geometry](#07-representation-geometry) · [Evaluation Matters](#08-evaluation-matters) · [Limitations](#16-limitations) · [Research Report](docs/research_report.md) ([PDF](docs/reports/research_report_en.pdf)) · [Website](website/index.html)

---

## 01 Overview

Tex-JEPA is an open research project studying self-supervised Joint Embedding Predictive Architecture (JEPA) representations for single-cell transcriptomics. It combines CD8⁺ T-cell expression with sample-level tumour microenvironment (TME) context and asks whether a learned representation improves downstream discrimination of exhaustion-related expression states beyond a simple linear baseline.

The controlled real-data study (research iteration RC4, packaged here as public release candidate `1.0.0rc1`) found that validation-selected PCA remained stronger on the primary frozen-probe endpoint, and JEPA readouts displayed low-rank, anisotropic geometry. This repository provides:

- the core Tex-JEPA implementation and training/evaluation utilities;
- reusable representation-quality diagnostics and frozen/refit probe protocols;
- curated **public aggregate** benchmark tables and original figures (no raw human data);
- a CPU synthetic quick-start demo and four executable teaching notebooks;
- a bilingual research report, model card, data-usage policy and static project website.

**Scope boundary:** observational computational study only; labels are expression-derived proxies, groups are `study__sample` proxies, and the revised test/external cohorts were previously inspected. Not for clinical, causal or patient-level use.

## 02 Key Findings

![Main controlled benchmark](assets/figures/benchmark_main.png)

*Real aggregate controlled results (revised test full input; frozen train-fit probe; 5 pre-registered seeds for selected JEPA). Negative difference means PCA higher. The revised test cohort was previously inspected.*

| Method | AUROC (mean ± SD) | AUPRC | Δ vs fair PCA [95% CI] | Evidence | Notes |
|---|---:|---:|---|---|---|
| **Fairly selected PCA** (`n_components=200, C=0.01`) | **0.8309** (deterministic) | 0.7696 | 0 (reference) | Reference | Validation-selected; closed-form |
| **Selected JEPA** (`random_tme`, `z_cell`, 5 seeds) | **0.8109 ± 0.0037** | 0.7317 | **−0.0201** [−0.0453, −0.0157] | L0 (primary) | All 5 seeds negative; frozen probe |
| Fixed PCA50 (historical reference) | 0.8131 | 0.7387 | −0.0178 [−0.0317, −0.0159] | Reference | Not the only PCA baseline |
| AutoEncoder (seed42 baseline) | 0.8229 | 0.7549 | −0.0080 [−0.0245, −0.0051] | L0 | Single seed; context masking |
| Supervised MLP (reference) | 0.8005 | 0.7279 | −0.0305 [−0.0354, −0.0205] | L0 (supervised ref) | Labels used in training; not a frozen-probe representation |

**Key points**

1. **Strong simple baseline:** a validation-selected PCA + Logistic Regression baseline is the strongest frozen-probe method in this study.
2. **Why JEPA lags:** JEPA 128-d outputs are low-rank/anisotropic (effective rank 4.86–5.23 / 128 vs PCA(512) 219.14 / 512), with high cosine similarity and redundancy; TME branches add capacity and change predictor input width 128→256.
3. **Evaluation matters:** frozen train-fit probes expose TME-zero degradation (0.785→0.707) that a within-test refit probe largely absorbs (0.783).
4. **Bounded evidence:** the revised test and external cohorts were previously inspected; Level 4 independent generalization is unavailable, and external results are descriptive (PCA remains competitive).

All numbers trace to `benchmarks/results/model_comparison.csv`, `evidence_levels.csv` and `paired_comparisons.csv`; see the data dictionary and evaluation protocol in `benchmarks/results/` for column-level definitions.

## 03 Why This Project

- **Methodological honesty:** negative results and uncertainty are first-class outputs; PCA is given the same validation-selection budget as JEPA.
- **Mechanistic diagnosis:** representation geometry, capacity matching, frozen vs refit probes and masking fairness are investigated systematically.
- **Reproducibility without private data:** everything in this repository runs on CPU with synthetic data and public aggregate tables; raw human data are not needed to understand or test the code.
- **Clear scope:** expression-proxy labels and sample-level TME summaries; no clinical, causal or regulatory claims.

## 04 Research Journey

![Research timeline](assets/figures/research_timeline.png)

```mermaid
flowchart LR
    A[1 Initial hypothesis] --> B[2 Unexpected result<br/>legacy PCA 0.7822 vs JEPA 0.6918]
    B --> C[3 Independent audit<br/>input budgets, preprocessing, probes]
    C --> D[4 Controlled re-evaluation<br/>revised real data]
    D --> E[5 Representation diagnostics<br/>geometry, capacity, probes]
    E --> F[6 Fair final benchmark<br/>PCA 0.8309 vs JEPA 0.8109]
```

The full narrative is in [docs/research_story.md](docs/research_story.md). Protocols across iterations differ (legacy/revised/RC4/synthetic) and must not be mixed into a single ranking. See [docs/results.md](docs/results.md) for the detailed results and negative findings.

## 05 Benchmark Results

### Primary controlled comparison

- **Cohort:** revised TMEAtlas test split (12,008 CD8⁺ target cells / 26 `study__sample` groups), **previously inspected evaluation cohort**.
- **Probe:** frozen train-fit Logistic Regression (`class_weight='balanced'`, `lbfgs`, `C` selected on validation only; selected test probe C=10.0 for selected JEPA; fair PCA `C=0.01`).
- **Fair PCA selection:** validation grid `n_components ∈ {10,20,50,100,200,300,512}` × `C ∈ {0.01,0.1,1.0,10.0}` → `n_components=200, C=0.01`, validation AUROC 0.819916.
- **JEPA selection:** validation-only ranking across families/readouts → `random_tme / z_cell` (mean validation AUROC 0.791697 over discovery seeds 42/1/2); test evaluated once after freeze.
- **Seeds:** formal JEPA seeds 42, 1, 2, 3, 4 (mean 0.8109; SD 0.0037; per-seed 0.8094, 0.8112, 0.8069, 0.8169, 0.8098).

### Shared masks and probe protocols

- Shared masks use identical per-cell masks across all methods; visible fractions: random 0.5000 ± 0.0090; functional 0.4882 ± 0.0502.
- Frozen shared masks: selected JEPA − fair PCA = −0.0034 [−0.0265, +0.0012] (random), −0.0056 [−0.0272, −0.0016] (functional), both Level 0.
- Refit shared-mask point estimates are positive (+0.0249, p=0.48; +0.0204, p=0.51) but CIs include 0 — probe-protocol sensitivity, not a robust advantage.
- Functional masking did not outperform random masking; exploratory BH-significant contrasts favored random masking in several conditions.

Data: [`model_comparison.csv`](benchmarks/results/model_comparison.csv) · [`paired_comparisons.csv`](benchmarks/results/paired_comparisons.csv) · [`evidence_levels.csv`](benchmarks/results/evidence_levels.csv) · [Data dictionary](benchmarks/results/data_dictionary.md) · [Source description](benchmarks/results/source_description.md) · [Protocol details](benchmarks/results/evaluation_protocol.md).

## 06 Model Architecture

![Architecture](assets/architecture/architecture.png)

- **Cell Encoder:** MLP `n_genes → 512 → 512 → 128` (LayerNorm, GELU, dropout) → L2-normalized `z_cell` (128-d; no TME input).
- **TME Encoder (optional):** MLP `n_genes → 512 → 512 → 128` → `z_tme` from sample-level TME mean expression.
- **Target Encoder:** EMA copy of the cell encoder (no gradient).
- **Predictor:** `concat(z_cell, z_tme)` input 256 (128 without TME) → MLP → `z ∈ R^128`.
- **Objective:** latent prediction + variance/covariance regularization.

**TME capacity note:** enabling TME adds 1,878,542 parameters, widens predictor input 128→256 and increases total params 6,884,010 vs 4,939,676 (online trainable 4,742,812 vs 2,798,478) and forward compute 9.45 vs 5.58 MFLOPs/cell. Capacity-matched controls and residual structural caveats are in [`capacity_control_summary.csv`](benchmarks/results/capacity_control_summary.csv) and [docs/architecture.md](docs/architecture.md).

## 07 Representation Geometry

![Representation geometry](assets/figures/representation_geometry.png)

- JEPA predictor `z` effective rank **4.86 / 128**; `z_cell` **5.23 / 128**; AutoEncoder **36.27 / 128**; PCA(50) **13.34 / 50**; PCA(512) **219.14 / 512**.
- Across the measured JEPA 128-d readouts: top-10 energy ~0.97–0.996, mean pairwise cosine ~0.58–0.74 (functional+TME seed42: 0.709 for `z`, 0.684 for `z_cell`; random+TME seed42 `z_cell`: 0.582), mean |off-diagonal correlation| ~0.34–0.41.
- No dead dimensions (<1e-8 variance) were observed; this is **severe anisotropy / partial collapse-like compression**, not complete rank-1 collapse. Effective rank is a continuous geometric measure, not a literal count of genes or biological dimensions.

Reproduce with [`scripts/analysis/representation_diagnostics.py`](scripts/analysis/representation_diagnostics.py) or [Notebook 02](notebooks/02_representation_geometry.ipynb). Details: [docs/representation_geometry.md](docs/representation_geometry.md), [`representation_metrics.csv`](benchmarks/results/representation_metrics.csv), [`representation_level_benchmark.csv`](benchmarks/results/representation_level_benchmark.csv).

## 08 Evaluation Matters

![Frozen vs refit probes](assets/figures/frozen_vs_refit.png)

- A **frozen train-fit probe** (fit on training only, applied unchanged) exposes TME-zero degradation for predictor `z`: 0.785→0.707.
- A **GroupKFold refit probe** inside the evaluated test cohort can adapt to zeroed TME features and recovers 0.783 — masking the dependence.
- `z_cell` is invariant to TME shuffle/zero by construction, so zero TME deltas there are expected (not evidence of predictor-z TME independence).

Fairness rules: identical visible features across methods, validation-only selection, no test-label tuning, group-level bootstrap, multiplicity control and evidence levels 0–4. See [docs/evaluation_protocol.md](docs/evaluation_protocol.md) and [Notebook 03](notebooks/03_fair_benchmark.ipynb).

## 09 Quick Start

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[viz]"

# Run the CPU synthetic demo (no GPU, no network, no real data)
texjepa demo --out-dir outputs/demo
# or:
python examples/quickstart.py --out-dir outputs/demo
```

Default synthetic demo measured on macOS arm64 (CPU, Python 3.12.16, PyTorch 2.16.0): **1.39 s internal runtime / 3.59 s wall, ~479 MB peak RSS**; outputs `metrics.json`, `evaluation.csv`, `embeddings.npy`, `z_cell_embeddings.npy`, `training_loss.png`, `model_comparison.png`, `summary.html`, `checkpoints/demo_texjepa.pt`. **All demo data are synthetic and must not be cited as scientific results.**

![Synthetic demo comparison](assets/figures/demo_comparison.png)

*Actual output from the synthetic quick-start demo (synthetic data only; demonstration of the pipeline, not a scientific claim).*

## 10 Installation

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[viz]"
texjepa version
texjepa info
texjepa validate-config configs/demo.json
```

- **Python:** `>=3.10` declared; validation executed on Python **3.12.16** only (macOS arm64, CPU). Python 3.10/3.11 were not executed in validation.
- **Extras:** `[viz]` Matplotlib; `[data]` anndata+h5py; `[dev]` pytest/ruff/notebooks; `[full]` all.
- Real human data are not included; see [docs/datasets.md](docs/datasets.md) and [docs/reproducibility.md](docs/reproducibility.md).

## 11 Run the Synthetic Demo

```bash
texjepa demo --out-dir outputs/demo
python examples/quickstart.py --out-dir outputs/demo --patients 12 --cells-per-patient 40 --genes 120 --epochs 1 --seed 7
```

The demo generates synthetic patients/cells/genes, excludes the 16 marker genes from inputs, trains a small Tex-JEPA on CPU, extracts `z` and `z_cell`, runs patient-grouped linear probes, compares with synthetic PCA+LogReg and supervised LogReg, and writes plots plus a self-contained HTML summary. All outputs are clearly labelled synthetic. See [docs/quickstart.md](docs/quickstart.md).

## 12 Explore the Results

- [Notebook 01 — Getting Started](notebooks/01_quickstart.ipynb)
- [Notebook 02 — Representation Geometry](notebooks/02_representation_geometry.ipynb)
- [Notebook 03 — Fair Benchmarking](notebooks/03_fair_benchmark.ipynb)
- [Notebook 04 — Exploring the Research Results](notebooks/04_explore_results.ipynb)
- [Public benchmark tables](benchmarks/README.md) · [Statistical methods](benchmarks/statistics/statistical_methods.md) · [Public research report](docs/research_report.md) ([English PDF](docs/reports/research_report_en.pdf)) · [中文报告](docs/research_report_cn.md) ([中文 PDF](docs/reports/research_report_zh.pdf))
- [Project website (local preview)](website/index.html)

```bash
python scripts/analysis/public_benchmark_summary.py
python scripts/analysis/representation_diagnostics.py --out-dir outputs/representation_diagnostics
python scripts/analysis/frozen_vs_refit_probes.py --out-dir outputs/probe_protocols
```

## 13 Reproduce the Benchmark

The public repository reproduces the **public aggregate checks, figures, synthetic demo, notebooks and software tests** without private data. Re-running the real-data training/evaluation requires obtaining the original TMEAtlas/GEO datasets from official providers and preparing data with authorized local paths (not included). See [docs/reproducibility.md](docs/reproducibility.md) and [docs/datasets.md](docs/datasets.md).

```bash
pytest -q
ruff check .
python scripts/visualization/generate_assets.py --repo-root .
```

## 14 Datasets

| Resource | Role | Role in this repository |
|---|---|---|
| TMEAtlas revised panel (430,966 cells, 3,015 genes, 250 `study__sample` groups, 35,595 CD8⁺ target cells) | Controlled in-domain study | Aggregate results only; raw data not included |
| GSE115978 melanoma (1,759 CD8⁺ target cells / 31 groups) | External descriptive cohort (previously inspected) | Aggregate results only; partial independence |
| GSE253352 (23,223 CD8⁺ target cells / 8 patients) | External descriptive cohort (previously inspected) | Aggregate results only; partial independence |
| Synthetic demo data | Software demonstration | Generated at runtime; never scientific evidence |

Original data terms are governed by the original providers; see [DATA_USAGE.md](DATA_USAGE.md) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). No raw data, H5AD files, patient identifiers, clone identifiers, model weights or per-cell predictions are included.

## 15 Repository Structure

```text
tex-jepa/
├── README.md, README_CN.md
├── LICENSE, CITATION.cff, CHANGELOG.md, CONTRIBUTING.md, CODE_OF_CONDUCT.md, SECURITY.md
├── DATA_USAGE.md, MODEL_CARD.md, THIRD_PARTY_NOTICES.md
├── pyproject.toml, requirements.txt, .gitignore, .gitattributes
├── src/texjepa/            # core model, data, evaluation (statistics, probes, representation diagnostics), CLI, demo
├── scripts/                # training/evaluation scripts + public analysis/visualization scripts
├── configs/                # demo, benchmark and legacy reference configs (no private paths)
├── examples/quickstart.py  # runnable synthetic quick start
├── notebooks/              # 01–04 teaching notebooks (executed, no private paths)
├── benchmarks/             # public aggregate results, protocols, statistics, figures, data dictionary
├── assets/                 # original logo, banner, social preview, architecture, timeline and figures
├── docs/                   # 15+ documentation pages + public bilingual research report + PDFs
├── website/                # independent static project website (local preview, not deployed)
├── tests/                  # public test suite
└── .github/                # local CI workflow template + issue/PR templates (not triggered here)
```

## 16 Limitations

- All evaluation cohorts were **previously inspected**; no independent confirmatory cohort exists (Level 4 unavailable).
- Exhaustion labels are **expression-proxy scores**, not functional exhaustion.
- `study__sample` groups are proxies, not proven independent patients; test has only 26 groups.
- External cohorts have partial independence, cohort-relative labels and missing-gene train-mean imputation.
- TME branch capacity/structure confounding cannot be fully eliminated; matched controls leave predictor-input/graph differences.
- Frozen probes can differ from refit probes; results are protocol-dependent.
- Single-seed/limited-seed baselines (AE, MLP, capacity controls), finite selection grids, shared-hardware timing noise.
- No clinical, causal, regulatory or commercial claim; data licensing/redistribution remains subject to original providers.

Detailed discussion: [docs/limitations.md](docs/limitations.md) and [docs/research_report.md](docs/research_report.md).

## 17 Roadmap

See [docs/roadmap.md](docs/roadmap.md). Priorities: independent pre-specified external confirmatory cohorts, strong variance/covariance regularized JEPA objectives, better capacity/structure matching, richer geometry diagnostics and community benchmark standards.

## 18 Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) and [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md). Useful contributions include independent replication, fair baselines, representation diagnostics, statistical evaluation improvements, documentation and CPU synthetic tests. Never submit raw/patient data, weights, credentials or private logs.

## 19 Citation

Citation metadata is in [CITATION.cff](CITATION.cff). No paper has been published and no DOI exists yet; please do not cite a DOI, venue or publication until the maintainer announces one. Candidate version: `1.0.0rc1` (research iteration RC4).

## 20 License

Original code and documentation are released under the [MIT License](LICENSE) (Copyright © 2026 lhn0821). The MIT License does **not** extend to third-party datasets, patient-derived materials or external content. See [DATA_USAGE.md](DATA_USAGE.md) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## 21 References

See [docs/references.md](docs/references.md) for the full list. Key resources:

- LeCun Y. A Path Towards Autonomous Machine Intelligence. 2022.
- Assran M. et al. Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture. CVPR 2023. arXiv:2301.08243.
- Bardes A., Ponce J., LeCun Y. VICReg. ICLR 2022. arXiv:2105.04906.
- Kornblith S. et al. Similarity of Neural Network Representations Revisited. ICML 2019.
- Roy O., Vetterli M. The effective rank. EUSIPCO 2007.
- Wang T., Isola P. Alignment and Uniformity on the Hypersphere. ICML 2020.
- Jerby-Arnon L. et al. Cell 175:984–997 (2018). GSE115978.
- Steffin D. et al. Nature (2025). GSE253352 (verify details at source).
- Januszyk M. et al. Nature (2026). TMEAtlas; Zenodo 10.5281/zenodo.23029384 (verify terms at source).

---

*Local Research Preview candidate — not deployed, not pushed to GitHub, not peer-reviewed. For the full analysis, read [docs/research_report.md](docs/research_report.md) / [English PDF](docs/reports/research_report_en.pdf) or [docs/research_report_cn.md](docs/research_report_cn.md) / [中文 PDF](docs/reports/research_report_zh.pdf).*
