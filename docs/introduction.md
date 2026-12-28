# Introduction

Tex-JEPA asks a narrow question with a deliberately strong baseline:

> **Can a self-supervised Joint Embedding Predictive Architecture (JEPA) learn a more useful single-cell representation than PCA + Logistic Regression under a fair, controlled evaluation?**

The project studies CD8+ T-cell exhaustion-related transcriptional states in public pan-cancer single-cell data, with sample-level tumour microenvironment (TME) profiles. Across the completed research iterations (RC1–RC4), **PCA leads on full input**: after validation-only model selection, a fairly selected PCA baseline remained stronger on the primary frozen-probe endpoint (0.8309 vs 0.8109 AUROC). The project investigates why and provides reusable code, public aggregate results, a CPU demo, notebooks and a transparent evidence boundary.

## What is in this Research Preview (1.0.0rc1)?

- Core Tex-JEPA implementation, training/evaluation pipeline and baseline code.
- Public representation-diagnostics and probe-protocol utilities.
- Curated aggregate benchmark tables, statistics and original figures.
- A runnable CPU synthetic demo and four teaching notebooks.
- Bilingual research report, data dictionary, model card, data-usage policy and static website.

## Scope boundaries

- Observational computational research only; scope limited to representation learning.
- Exhaustion labels are **expression-derived proxy scores** (8 core genes), functional validation is a separate research question.
- TME representations are sample-level mean expression summaries, spatial information requires separate measurements.
- The revised test split and external cohorts were **previously inspected** during research iterations; independent confirmation requires a fresh cohort.
- Raw human data, patient-level records, model weights and per-cell predictions remain in the controlled research environment.
