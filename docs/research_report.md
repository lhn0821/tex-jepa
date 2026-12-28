# Tex-JEPA: Can JEPA Outperform PCA in Single-Cell Representation Learning?

**Technical Report / Research Preview · Candidate Version 1.0.0rc1 (Research Iteration RC4)**  
*Controlled Study of T-cell Exhaustion, Representation Geometry and Evaluation Bias*  
Author / maintainer: **lhn0821** · Date: 2026-12-28  
Status: local pre-release, not peer-reviewed, no DOI, no published paper. English PDF: [docs/reports/research_report_en.pdf](reports/research_report_en.pdf). 中文版：[research_report_cn.md](research_report_cn.md) · [中文 PDF](reports/research_report_zh.pdf).

> **Research question.** Can a self-supervised Joint Embedding Predictive Architecture (JEPA) learn a more useful representation of single-cell transcriptomic data than a strong linear baseline — specifically, a fairly validation-selected PCA + logistic regression — under a controlled, pre-specified evaluation that gives both approaches the same inputs, selection budget and probe?
>
> **Bottom line.** In the controlled CD8⁺ T-cell exhaustion-related expression-score task, the answer is **no overall**: the validation-selected PCA baseline achieved frozen-probe test AUROC **0.8309** (AUPRC 0.7696), while the validation-selected JEPA (`random_tme`, `z_cell`, five pre-registered seeds) achieved **0.8109 ± 0.0037** (AUPRC 0.7317). The paired difference was **−0.0201 AUROC** (95% group-bootstrap CI **[−0.0453, −0.0157]**, p=0.001998); all five seeds were negative and the primary evidence level is **L0** (no observed JEPA advantage). We report the negative result, diagnose plausible mechanisms (low-rank/anisotropic geometry, capacity and structural confounding, probe-protocol sensitivity), preserve exploratory findings, and bound every claim by explicit limitations. The revised test split and both external cohorts were **previously inspected**; Level 4 independent confirmatory evidence is unavailable and is not claimed.

---

## 1. Introduction

Self-supervised representation learning is often motivated by the hope that learned embeddings capture biological structure better than classical linear projections, especially for complex single-cell states such as T-cell exhaustion. Tex-JEPA is a research project designed to test that hypothesis rigorously rather than to promote a model. It combines CD8⁺ T-cell expression profiles with sample-level tumour microenvironment (TME) summaries in a JEPA objective, then evaluates the resulting representations with frozen linear probes.

The project evolved through an unexpected negative result, an independent code and protocol audit, a revised split-first preprocessing pipeline, large-scale representation diagnostics, capacity-matched controls, and a fair multi-seed benchmark. Across these stages the main finding became clearer: on the evaluated task and data, a simple, fairly selected PCA + logistic regression baseline is stronger than the tested JEPA variants, and much of the apparent JEPA behavior depends on evaluation protocol, readout level and capacity choices. This report documents the final controlled study (research iteration RC4), packaged as public release candidate `1.0.0rc1`. It is written for researchers who want to understand what was tested, what failed, what remains uncertain, and how to reproduce or challenge the result.

**Scope boundary.** This is an observational computational study on expression-derived proxy labels and sample-level proxy groups. It does not provide clinical, causal, diagnostic, regulatory or patient-level claims.

## 2. Background

### 2.1 Joint-embedding predictive learning

JEPA-style self-supervised learning learns representations by predicting the latent representation of a masked or transformed target view from a context view, often using a target encoder that is an exponential moving average (EMA) of the online encoder. Tex-JEPA applies this idea to single-cell expression: a cell encoder maps an input expression vector to `z_cell`; an optional TME encoder maps sample-level TME expression to `z_tme`; a predictor maps a masked-input-derived context to a latent target. The training objective combines latent prediction with variance/covariance regularization (VICReg-style terms), but the variance term weight was zero in the selected recipe (`lambda_var=0.0`, `lambda_cov=0.01`), which is relevant when interpreting geometry.

### 2.2 PCA and linear evaluation

PCA is a closed-form linear projection that preserves maximum variance directions under an orthogonality constraint. On standardized gene expression, PCA followed by logistic regression is a strong, inexpensive baseline. A fair comparison requires giving PCA the same validation-selection budget as JEPA rather than comparing JEPA against an arbitrarily fixed PCA configuration.

### 2.3 Diagnostic quantities

Representation diagnostics used here are descriptive, not proof of a mechanism:

- **Effective rank**: if `p_i = s_i^2 / sum_j s_j^2` are normalized squared singular values of centered embeddings, effective rank is `exp(-sum_i p_i log p_i)`; it is a continuous entropy-based geometric summary, not a literal count of genes or biological dimensions.
- **Top-k energy ratio**: cumulative fraction of squared spectral energy in the first `k` components.
- **Pairwise cosine and uniformity**: cosine similarity between sampled cell pairs after row normalization; Gaussian uniformity uses the Wang–Isola convention.
- **Mean absolute off-diagonal correlation**: average `|r|` between embedding dimensions after standardization, summarizing linear redundancy.
- **Linear CKA**: centered-kernel alignment between two representations over the same cells; CKA does not imply task utility.
- **Dead dimensions**: dimensions with variance below `1e-8`; absence of dead dimensions does not rule out severe anisotropy.

## 3. Data and Provenance

Raw human data, H5AD files, patient identifiers, clone identifiers, per-cell predictions and model weights are **not** included in the public repository. All public tables contain only aggregate values.

| Dataset | Role | Cells | Panel genes | Target CD8⁺ cells | Groups | Split / status |
|---|---|---:|---:|---:|---:|---|
| TMEAtlas revised panel | Controlled in-domain study | 430,966 | 3,015 | 35,595 | 250 `study__sample` groups | Split-first: train 231,660 cells / 11,835 CD8⁺ / 122 groups; val 102,830 / 11,752 / 24; test 96,476 / 12,008 / 26 |
| GSE115978 melanoma (Smart-seq2) | External descriptive cohort | 7,186 | 2,798 present + 217 imputed | 1,759 | 31 sample groups | Previously inspected; partial independence |
| GSE253352 CAR-T biopsies (10x) | External descriptive cohort | 36,470 | 2,961 present + 54 imputed | 23,223 | 8 patients | Previously inspected; partial independence |

The 16 exhaustion marker genes used to construct labels were excluded from model inputs. Features were standardized using training-split statistics only and clipped to [−10, 10]; missing TME profiles were set to zero for modeling. `study__sample` groups are proxies; TMEAtlas metadata does not contain a verified patient identifier. External missing panel genes were imputed with training means; labels in external cohorts are cohort-internal expression proxies, not absolute cross-cohort clinical labels. Exact sample/study-name overlap with TMEAtlas metadata is zero, but patient identity under different identifiers cannot be verified, so independence evidence is only **partial**.

## 4. Model and Training

### 4.1 Architecture

| Component | Specification |
|---|---|
| Cell encoder | MLP `3015 → 512 → 512 → 128` (LayerNorm, GELU, dropout), L2-normalized `z_cell` (128-d; no TME input) |
| TME encoder (optional) | MLP `3015 → 512 → 512 → 128` producing `z_tme` from sample-level TME mean expression |
| Target encoder | EMA copy of the cell encoder (no gradient) |
| Predictor | `concat(z_cell, z_tme)` input 256 (128 without TME) → MLP → `z ∈ R^128` |
| Loss | Latent prediction + covariance regularization; selected recipe `lambda_cov=0.01`, `lambda_var=0.0` |

For the main controlled benchmark the selected JEPA family is `random_tme` with readout `z_cell` (5 seeds 42, 1, 2, 3, 4). Selected training recipe: 20 epochs, batch size 512, learning rate 5e-4, weight decay 1e-4, gradient clip 1.0, bf16 precision, random masking ratio 0.5, dropout 0.2, EMA decay 0.99. The validation-only selection chose this family/readout among candidate families/readouts using discovery seeds 42/1/2; test data were not read during selection.

### 4.2 Capacity audit

Enabling the TME branch adds **1,878,542 parameters**, widens the predictor input from 128 to 256, and increases total parameters from 4,939,676 to 6,884,010 (online trainable 4,742,812 vs 2,798,478) and forward cost from 5.58 to 9.45 MFLOPs/cell. Checkpoint storage is approximately 26.26 MB vs 18.84 MB. Capacity-matched no-TME controls (hidden width 736 to match online trainable parameters; hidden width 656 to match total parameters) were trained for 3 seeds to probe how much of the TME-branch difference is explained by capacity.

## 5. Evaluation Design

### 5.1 Fair validation-only selection

Both PCA and JEPA are selected using validation data only, before the frozen test evaluation:

- **Fair PCA grid:** `n_components ∈ {10, 20, 50, 100, 200, 300, 512}` × logistic `C ∈ {0.01, 0.1, 1.0, 10.0}`; selected `n_components=200, C=0.01` (validation AUROC 0.819916).
- **JEPA selection:** validation mean AUROC across discovery seeds 42/1/2 over candidate families and readouts (`z`, `z_cell`, `cell_hidden`, `predictor_hidden`, `tme`, concatenations); selected `random_tme / z_cell` (mean validation AUROC 0.791697).
- After freezing the choices, the test split was evaluated once for the selected JEPA seeds and the deterministic PCA baseline.

### 5.2 Input fairness and probes

All methods in the primary comparison use the full input feature panel (no masking) with identical cells and groups. Masking robustness experiments use **shared masks**: every method sees exactly the same per-cell visible genes under a given condition. Frozen train-fit probes are the primary protocol: logistic regression is fit on training representations, regularization `C` is selected on validation only, and the classifier is applied unchanged to the test split. A within-cohort GroupKFold refit probe (secondary, transductive) is reported separately because it can adapt to condition-specific feature changes and can therefore mask representation dependence.

### 5.3 Metrics, uncertainty and evidence levels

The primary metric is AUROC on the previously inspected revised test split (12,008 CD8⁺ cells, 26 groups), with AUPRC, balanced accuracy, accuracy, macro-F1, precision, recall and Spearman correlation reported as secondary metrics. Uncertainty uses group-level bootstrap resampling (`n_boot=1000`, seed 42) with the `study__sample` group as the independent unit, never individual cells; paired comparisons use identical cells, groups and bootstrap resamples. Multi-seed paired summaries average per-seed paired differences draw by draw. Primary endpoint is a single pre-registered test; secondary endpoints use Holm step-down and exploratory comparisons use BH-FDR.

Evidence levels are: **0** no observed advantage; **1** observed advantage; **2** repeatable advantage (all five seeds > 0); **3** statistically supported advantage under fair protocol, CI > 0 and multiplicity control; **4** independent generalization advantage. Because the revised test and external cohorts were previously inspected, the maximum achievable level in this study is **3**; Level 4 is unavailable and never claimed.

## 6. Results

### 6.1 Primary controlled benchmark

![Controlled benchmark](../assets/figures/benchmark_main.png)

*Figure 1. Controlled benchmark on the previously inspected revised test split (full input, frozen train-fit probe; 5 seeds for selected JEPA).*

| Method | AUROC (mean ± SD) | AUPRC | Δ vs fair PCA [95% CI] | Evidence | Notes |
|---|---:|---:|---|---|---|
| **Fairly selected PCA** (`n_components=200, C=0.01`) | **0.8309** (deterministic) | 0.7696 | 0 (reference) | Reference | Validation-selected; closed-form |
| **Selected JEPA** (`random_tme`, `z_cell`, 5 seeds) | **0.8109 ± 0.0037** | 0.7317 | **−0.0201** [−0.0453, −0.0157] | L0 (primary) | All 5 seeds negative; frozen probe |
| Fixed PCA50 (historical reference) | 0.8131 | 0.7387 | −0.0178 [−0.0317, −0.0159] | Reference | Retained separately; not the only PCA baseline |
| AutoEncoder (seed42 baseline) | 0.8229 | 0.7549 | −0.0080 [−0.0245, −0.0051] | L0 | Single seed; context-masked input |
| Supervised MLP (reference) | 0.8005 | 0.7279 | −0.0305 [−0.0354, −0.0205] | L0 (supervised ref) | Uses labels during training; not a frozen-probe representation |

Selected JEPA per-seed test AUROCs: seed 42 = 0.8094, seed 1 = 0.8112, seed 2 = 0.8069, seed 3 = 0.8169, seed 4 = 0.8098. Mean 0.8109, SD 0.0037, AUPRC 0.7317. The paired difference vs fair PCA is negative with a 95% CI entirely below zero; zero of five seeds are positive; p=0.001998. The primary evidence level is L0.

Additional JEPA readouts/families, all evaluated with the same frozen protocol, also lag fair PCA: functional+TME `z_cell` **0.7923 ± 0.0031** (Δ −0.0386 [−0.0660, −0.0258]); functional+TME predictor `z` **0.7877 ± 0.0020** (Δ −0.0433 [−0.0725, −0.0319]); functional no-TME `z_cell` **0.7743 ± 0.0039** (Δ −0.0566 [−0.0772, −0.0373]). Every non-reference row in the public comparison table carries an L0 evidence label and the cohort status "previously inspected evaluation cohort".

### 6.2 Representation geometry

![Representation geometry](../assets/figures/representation_geometry.png)

*Figure 2. Representation spectrum, effective rank and anisotropy on revised test full input (real checkpoints; aggregate values only).*

| Representation | Dim | Effective rank | Top-10 energy | Mean pairwise cosine | Mean abs off-diag corr | Dead dims |
|---|---:|---:|---:|---:|---:|---:|
| PCA(50) | 50 | 13.34 | 0.835 | 0.697 | 0.191 | 0 |
| PCA(512) | 512 | 219.14 | 0.322 | 0.427 | 0.028 | 0 |
| JEPA functional+TME `z` (seed42) | 128 | 4.86 | 0.995 | 0.709 | 0.391 | 0 |
| JEPA functional+TME `z_cell` (seed42) | 128 | 5.23 | 0.988 | 0.684 | 0.384 | 0 |
| JEPA random+TME `z_cell` (seed42) | 128 | 5.22 | 0.988 | 0.582 | 0.395 | 0 |
| AutoEncoder latent (seed42) | 128 | 36.27 | — | — | — | 0 |

JEPA 128-d outputs occupy a much lower effective dimensionality (roughly 4.7–7.0 depending on family/readout) than their nominal width and than PCA(512) (219.14 / 512). Across the measured JEPA 128-d outputs, top-10 energy is about 0.97–0.996, mean pairwise cosine is roughly 0.58–0.74, and mean absolute off-diagonal correlation is about 0.34–0.41, consistent with anisotropic and redundant geometry. No dimension is completely dead (variance < 1e-8), so this is better described as **severe anisotropy / partial collapse-like compression**, not complete rank-1 collapse. Effective rank is a continuous geometric summary and does not by itself prove a causal mechanism or biological meaning.

The AutoEncoder latent has higher effective rank (36.27 / 128) and competitive AUROC (0.8229), consistent with the interpretation that low effective rank is one plausible contributor to weaker linear readout for JEPA outputs, though other factors (training objective, readout layer, signal-to-noise, capacity) are not ruled out. TME encoder output alone is near chance (AUROC ~0.55).

### 6.3 Capacity controls

![Capacity / evidence](../assets/figures/limitations_evidence.png)

*Figure 3. Evidence and limitation summary for the controlled study.*

Enabling TME adds parameters and changes predictor input width; capacity-matched no-TME controls show that capacity explains part, but not all, of the TME-branch difference under the frozen protocol (3 seeds, `z_cell`):

- TME hidden512 **0.7919** vs no-TME hidden512 **0.7743**: Δ **+0.0176** [0.0035, 0.0206].
- TME hidden512 vs no-TME hidden736 (online-trainable matched) **0.7795**: Δ **+0.0125** [0.0005, 0.0170].
- TME hidden512 vs no-TME hidden656 (total-parameter matched) **0.7816**: Δ **+0.0103** [0.0013, 0.0192].

These controls remain structurally imperfect: predictor input width (256 vs 128) and computation graph still differ, and the no-TME hidden512 vs hidden736 contrast is small and uncertain. Therefore TME-vs-no-TME differences cannot be interpreted as pure biological mechanism evidence; they are bounded as descriptive capacity-controlled associations.

### 6.4 Masking robustness and probe protocol sensitivity

Shared masks give every method identical visible features. Visible fractions were 0.5000 ± 0.0090 (random 50%) and 0.4882 ± 0.0502 (functional 50%). Under frozen train-fit probes, selected JEPA minus fair PCA was **−0.0034** [−0.0265, +0.0012] under shared random masks and **−0.0056** [−0.0272, −0.0016] under shared functional masks, both L0. Under the secondary within-cohort refit probe, point estimates became positive (+0.0249, p=0.48 for random; +0.0204, p=0.51 for functional) but confidence intervals include zero — a demonstration of probe-protocol sensitivity, not a robust JEPA advantage. Functional masking did not show a reliable advantage over random masking; exploratory BH-significant contrasts in several conditions favored random masking.

![Frozen vs refit probes](../assets/figures/frozen_vs_refit.png)

*Figure 4. Frozen train-fit versus within-cohort refit probe behavior under TME perturbation.*

For seed-42 functional+TME predictor `z`, zeroing TME reduced frozen-probe AUROC from 0.785 to 0.707, while a within-test refit probe recovered 0.783; shuffling TME gave 0.787 under the frozen probe. The selected `z_cell` readout is invariant to TME zero/shuffle by construction, so its zero-TME delta is expected and is not evidence that predictor `z` is TME-independent. These results show why probe selection and input view must be stated explicitly when interpreting representation dependence.

### 6.5 External cohorts (descriptive; previously inspected)

| Cohort | Method | Protocol | Cells | Groups | AUROC | AUPRC |
|---|---|---|---:|---:|---:|---:|
| GSE115978 | Fair PCA (`n=200`) | Frozen train-fit | 1,759 | 31 | 0.8822 | 0.8667 |
| GSE115978 | Fair PCA | Within-cohort refit (C=1) | 1,759 | 31 | 0.8559 | 0.8343 |
| GSE115978 | Selected JEPA (5-seed mean) | Frozen train-fit | 1,759 | 31 | 0.7577 | 0.7032 |
| GSE115978 | Selected JEPA | Within-cohort refit (C=1) | 1,759 | 31 | 0.7444 | 0.6955 |
| GSE253352 | Fair PCA (`n=200`) | Frozen train-fit | 23,223 | 8 | 0.8114 | 0.7928 |
| GSE253352 | Fair PCA | Within-cohort refit (C=1) | 23,223 | 8 | 0.8276 | 0.8110 |
| GSE253352 | Selected JEPA (5-seed mean) | Frozen train-fit | 23,223 | 8 | 0.7075 | 0.6725 |
| GSE253352 | Selected JEPA | Within-cohort refit (C=1) | 23,223 | 8 | 0.7017 | 0.6625 |

All paired differences are negative and L0. These external evaluations are descriptive only: both cohorts were previously inspected, independence is partial, labels are cohort-relative, and domain/platform shift plus missing-gene imputation limit interpretation. No external general superiority is claimed.

### 6.6 Computational efficiency

![Accuracy–efficiency context](../assets/figures/graphical_abstract.png)

*Figure 5. Graphical abstract summarizing the controlled study and its boundary.*

- Selected JEPA training (5 seeds) took about **599.8 s mean** per run (SD 11.8; range 583.7–614.5 s) on shared GPU hardware; the registry of 12 RC4 JEPA runs plus AutoEncoder totals **2.34 GPU-hours**.
- CPU inference (batch 512, 4 threads, shared CPU): TME functional hidden512 ~17.3 ms/batch (~0.034 ms/cell), random+TME ~17.9 ms (~0.035 ms/cell), no-TME ~9.1 ms (~0.018 ms/cell), PCA(512) linear transform ~4.6 ms (~0.009 ms/cell). GPU latency/memory measurements are in `benchmarks/results/inference_cost_gpu.csv` and are shared-hardware snapshots, not a dedicated benchmark.
- JEPA requires training, checkpoint storage (~26 MB per model) and neural inference; PCA is closed-form and CPU-only. Any JEPA advantage would have to justify this additional cost, and in this study no such advantage was observed.

### 6.7 Exploratory CAR-T analysis (preserved, not extended)

An earlier exploratory analysis of the GSE253352 CAR-T cohort (8 patients, 6 responders / 2 non-responders, 9 paired tests) reported no findings surviving multiplicity control (all BH-FDR q ≥ 0.1758; eff5 Δ=+0.3682 nominal p=0.0234 q=0.1758; mem6 Δ=−0.0777 p=0.0391 q=0.1758; exhaustion Δ=+0.1431 p=0.25 q=0.2812; clone-level descriptive ρ=−0.0743). No patient-level or clone-level rows are included in the public repository. This analysis is exploratory only and is **not** extended to clinical treatment decisions, biomarkers or causal claims.

## 7. Negative Findings and Interpretation

1. **The primary result is negative and unambiguous.** Validation-selected PCA is stronger than the selected JEPA on the primary frozen-probe test endpoint, and the entire 95% CI lies below zero. The result is not hidden, down-weighted or replaced by a more favorable mask/readout.
2. **Simple baselines are highly competitive.** PCA is closed-form and much cheaper; penalizing the comparison by giving PCA arbitrary weak settings would be unfair. Both methods received a validation-only selection budget, and PCA still won.
3. **Geometry helps explain, but does not prove, the gap.** JEPA 128-d outputs are severely low-rank (effective rank ~5) and anisotropic, while PCA(512) has effective rank ~219. This is consistent with reduced linear separability, but represents an association, not a causal mechanism.
4. **Capacity and structural changes are confounded with the TME branch.** TME increases parameters and predictor width; matched controls reduce but do not eliminate the difference. TME-branch gains should not be described as pure biological mechanism.
5. **Evaluation protocol can flip point estimates.** Refit probes absorb condition-specific changes (for example TME zeroing) and can produce positive point estimates under shared masks, while frozen probes expose dependence and are the primary protocol. Conclusions must always state the probe protocol and input view.
6. **Functional masking is not reliably superior to random masking.** Several exploratory significant contrasts favored random masking; no robust functional-masking special advantage is claimed.
7. **External generalization is unproven.** On the two previously inspected external cohorts PCA remains stronger; partial independence, cohort-relative labels and missing-gene imputation preclude confirmatory or Level 4 claims.
8. **We did not establish an independent confirmatory advantage anywhere.** All Level 4 evidence is unavailable because the evaluation cohorts were previously inspected.

## 8. Limitations

- **Previously inspected cohorts:** the revised test split and both external cohorts were inspected in earlier research iterations; there is no untouched independent confirmatory cohort. Level 4 evidence is impossible with the available data.
- **Proxy labels:** exhaustion labels are expression-derived proxy scores from 8 core genes, not functionally validated T-cell exhaustion; 10 activation/cytotoxic genes remain in the panel.
- **Group proxies:** the 250 TMEAtlas `study__sample` groups are not proven independent patients; the test split has only 26 groups, so bootstrap CIs are coarse/discrete.
- **External validity:** external cohorts have few groups/patients (31 sample groups; 8 patients), cohort-relative labels, platform/domain shift, and training-mean imputation for missing panel genes. Independence is partial.
- **Capacity and structure:** the TME branch changes predictor input width 128→256, parameter count and graph; matched controls cannot equalise all structural differences.
- **Probe sensitivity:** within-cohort refit probes are transductive/adaptive; frozen probes are preferred but depend on training data quality and fixed thresholds. Neither is a complete measure of representation usefulness.
- **Diagnostics are descriptive:** effective rank, anisotropy and redundancy do not prove complete collapse or a causal mechanism; CKA does not imply task utility.
- **Baseline scope:** PCA is deterministic; AutoEncoder and supervised MLP are single-seed references; capacity controls use 3 seeds; selection grids are finite. Broader hyperparameter searches could change results.
- **Hardware/timing:** training and inference timings were measured on shared hardware and are approximate; no dedicated-hardware benchmark claim is made.
- **Licensing/redistribution:** raw data and patient-level materials are not included; users must confirm original data licenses and permissions independently. No clinical, causal, regulatory or commercial claim is made.

## 9. Reproducibility and Public Artifacts

The public repository ships everything needed to inspect and run the software without private data:

- **CPU synthetic quick-start:** `texjepa demo --out-dir outputs/demo` or `python examples/quickstart.py --out-dir outputs/demo`; default demo measured 1.39 s internal / 3.59 s wall, ~479 MB peak RSS on macOS arm64 CPU (Python 3.12.16, PyTorch 2.16.0). Demo data are synthetic and not scientific evidence.
- **Four executable notebooks:** quick start, representation geometry, fair benchmarking, exploring results; all run on synthetic data and public aggregate tables.
- **Public aggregate tables:** `benchmarks/results/` contains 19 curated CSVs for model comparison, paired comparisons, evidence levels, representation metrics, capacity audit, masking robustness, external validation, cohort independence, probe protocols, training dynamics, CKA, selection audit, inference cost, supervised MLP reference and reproduction checks. Data dictionary, source description, evaluation protocol and statistical methods documents explain each column.
- **Analysis/reproduction scripts:** `scripts/analysis/public_benchmark_summary.py`, `representation_diagnostics.py`, `frozen_vs_refit_probes.py`; `scripts/visualization/generate_assets.py` regenerates all original figures from public tables.
- **Testing and validation:** `pytest -q` and `ruff check .`; clean-environment installation, wheel/sdist, notebook execution and local browser checks are summarized in `docs/test_report.md`.
- **Real-data training/evaluation:** can be rerun only with authorized local copies of the original datasets; raw human data and checkpoints are not redistributed. `scripts/preflight_real_data.py` provides read-only configuration/input/multi-seed checks, and `configs/benchmark/` holds sanitized reference configurations (including the selected `random_tme` recipe and a functional-mask reference).

All numbers in this report are aggregate values traceable to the public CSV tables in `benchmarks/results/`, which were curated from real RC4 experiment artifacts without altering values; data dictionary, source description and evaluation protocol documents define the columns and protocols.

## 10. Conclusion

Tex-JEPA set out to test whether a self-supervised JEPA representation could outperform a strong linear baseline on single-cell CD8⁺ T-cell exhaustion-related expression states. Under a controlled protocol with validation-only selection, identical inputs, frozen linear probes and group-level uncertainty, it did not: a fairly selected PCA baseline reached **0.8309 AUROC**, while the selected JEPA reached **0.8109 ± 0.0037** (paired Δ −0.0201, 95% CI [−0.0453, −0.0157], L0). Diagnostics show severe low-rank/anisotropic geometry in JEPA outputs and capacity/probe-protocol confounds that bound any local positive differences. The most useful contribution of this project is therefore not a claimed new state-of-the-art model, but a transparent, reproducible negative result and a reusable evaluation framework: fair baseline selection, identical input visibility, frozen versus refit probes, representation geometry diagnostics, capacity-matched controls, evidence levels and honest reporting of what remains unproven.

We invite independent replication, stronger regularized JEPA objectives, better-matched architectures, and — most importantly — untouched pre-specified external cohorts that could provide the Level 4 evidence this study cannot.

## References

1. LeCun Y. A Path Towards Autonomous Machine Intelligence. 2022.
2. Assran M., Duval Q., Misra I., Bojanowski P., Vincent P., Rabbat M., LeCun Y., Ballas N. Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture. CVPR 2023. arXiv:2301.08243.
3. Bardes A., Ponce J., LeCun Y. VICReg: Variance-Invariance-Covariance Regularization for Self-Supervised Learning. ICLR 2022. arXiv:2105.04906.
4. Kornblith S., Norouzi M., Lee H., Hinton G. Similarity of Neural Network Representations Revisited. ICML 2019.
5. Roy O., Vetterli M. The effective rank: A measure of effective dimensionality. EUSIPCO 2007.
6. Wang T., Isola P. Understanding Contrastive Representation Learning through Alignment and Uniformity on the Hypersphere. ICML 2020.
7. He K., Fan H., Wu Y., Xie S., Girshick R. Momentum Contrast for Unsupervised Visual Representation Learning. CVPR 2020.
8. Jerby-Arnon L. et al. A Cancer Cell Program Promotes T Cell Exclusion and Resistance to Checkpoint Blockade. Cell 175:984–997 (2018). Dataset GSE115978.
9. Steffin D. et al. Nature (2025). Dataset GSE253352 (verify details and terms at the original source).
10. Januszyk M. et al. Nature (2026). TMEAtlas; Zenodo record 10.5281/zenodo.23029384 (verify details and terms at the original source).

*Citation metadata for this software/report is in `CITATION.cff`. No paper has been published and no DOI exists; do not cite a venue, publication or DOI until the maintainer announces one.*
