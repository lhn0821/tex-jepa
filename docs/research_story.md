# Research Story: The Hypothesis, the Failure, the Audit, and the Fair Benchmark

![Research timeline](../assets/figures/research_timeline.png)

## Chapter 1 — The hypothesis

Can a self-supervised model learn a more useful representation than a strong linear baseline on single-cell transcriptomic data? We built Tex-JEPA to combine CD8+ T-cell expression with sample-level TME context and test whether a JEPA objective could improve exhaustion-related representation learning on public observational data.

## Chapter 2 — The unexpected result

In the legacy single-seed benchmark, PCA + Logistic Regression reached AUROC **0.7822** while Tex-JEPA + TME reached **0.6918**. The more complex self-supervised model lagged far behind a simple linear baseline. We report this openly.

## Chapter 3 — Auditing the benchmark

A subsequent independent audit found methodological risks that could distort comparison:

- PCA and JEPA received different input information budgets (full genes vs masked context).
- Legacy preprocessing was transductive (global ranking/HVG computed before group splitting).
- Label ties were handled in an order-sensitive way.
- Double normalization was applied in the legacy loader.
- Evaluation protocol interpretation was ambiguous (refit vs frozen probe).
- Statistical independence and multi-seed replication were insufficient.
- Feature-exclusion provenance had a logging inconsistency.

These are documented risks and partial evidence; their causal contribution to the performance gap remains an open question.

## Chapter 4 — Rebuilding the experiment

RC3 re-ran the study on a split-first revised real dataset: 430,966 cells, 3,015 genes, 250 `study__sample` groups, 35,595 CD8+ T target cells; test evaluation used 12,008 CD8+ cells / 26 groups. Revised controlled seed42 AUROCs were PCA50 **0.8034**, JEPA random masking **0.7861**, JEPA functional+TME **0.7802**, JEPA functional without TME **0.7641**. TME branches showed a stable positive difference in multiple seeds, but shuffling TME pairing and refitting the classifier changed results little. New question: does the model benefit from matched biological context, extra capacity, or the evaluation protocol?

## Chapter 5 — Looking inside the representation

RC4 measured effective rank, geometry, redundancy, cell-vs-predictor readouts, capacity, frozen-vs-refit probes, five seeds and cross-cohort generalization. JEPA predictor effective rank was **4.86 / 128** (z) and **5.23 / 128** (z_cell), versus AutoEncoder **36.27 / 128** and PCA512 **219.14 / 512**. These are geometric summaries, not literal counts of genes or dimensions, and do not alone prove complete collapse.

## Chapter 6 — The final fair benchmark

With validation-only selection for both PCA and JEPA, the primary revised-test frozen-probe result was: fair PCA **0.8309**, AutoEncoder **0.8229** (single seed), fixed PCA50 **0.8131**, selected JEPA **0.8109 ± 0.0037** (5 seeds), supervised MLP **0.8005** (supervised reference). Paired selected JEPA − fair PCA: **−0.0201** [−0.0453, −0.0157]. The revised test and external cohorts were previously inspected; PCA remained competitive on external cohorts.

## Chapter 7 — What we learned

- Strong traditional baselines matter; fair evaluation must give them the same selection budget.
- Input fairness, capacity accounting and probe-protocol separation can change conclusions.
- Low-rank/anisotropic geometry and objective–validation mismatch help explain the JEPA gap.
- Reporting benchmark results and reproducible evidence boundaries is a scientific contribution.
- Open questions remain: better self-supervised objectives/geometries, independent confirmatory cohorts, causal mechanisms and rigorous evaluation standards.
