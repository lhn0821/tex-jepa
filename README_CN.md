<p align="center">
  <img src="assets/banner/banner.png" alt="Tex-JEPA — 单细胞表征学习；JEPA 与 PCA 的受控评估" width="100%">
</p>

# Tex-JEPA

**JEPA 能否在单细胞表征学习中优于 PCA？**  
*一项关于 T 细胞耗竭、表征几何与评估偏差的受控研究*

<p>
  <img src="assets/icons/badge_status.svg" alt="状态：Research Preview 1.0.0rc1">
  <img src="assets/icons/badge_python.svg" alt="声明支持 Python 3.10+，实测 3.12">
  <img src="assets/icons/badge_license.svg" alt="许可证：MIT">
  <img src="assets/icons/badge_demo.svg" alt="CPU 合成数据演示">
</p>

[English](README.md) | **简体中文**

> **Research Preview — 候选版本 `1.0.0rc1`（对应研究迭代 RC4），本地预发布版。** 本工作尚未经过同行评审、没有 DOI，**不构成**临床或因果证据。原始人类数据、患者级记录、模型权重与逐细胞预测均**不包含**在本仓库中。

> **研究问题：** *自监督模型能否在单细胞转录组数据上学习出比强线性基线更有用的表征？*
>
> **我们发现了什么：** 在针对 CD8⁺ T 细胞耗竭相关表达评分的受控评估中，仅在验证集选择的 **PCA + Logistic Regression** 基线仍强于入选的 **JEPA** 表征：**0.8309 vs 0.8109 ± 0.0037 AUROC**（5 个随机种子；配对 Δ **−0.0201**，95% CI [−0.0453, −0.0157]）。项目系统研究了原因——表征几何、容量混杂、探针协议与评估偏差——并透明报告这一负面结果。

**快速跳转：** [结果](#05-基准结果) · [快速开始](#09-快速开始) · [表征几何](#07-表征几何) · [评估的重要性](#08-评估协议为何重要) · [局限性](#16-局限性) · [研究报告](docs/research_report_cn.md)（[PDF](docs/reports/research_report_zh.pdf)） · [项目网站](website/index.html)

---

## 01 项目概览

Tex-JEPA 是一个开放研究项目，研究面向单细胞转录组的自监督联合嵌入预测架构（Joint Embedding Predictive Architecture, JEPA）表征。它将 CD8⁺ T 细胞表达与样本级肿瘤微环境（TME）上下文结合，并检验学习到的表征能否在耗尽相关表达状态的下游判别上超越简单线性基线。

受控真实数据研究（研究迭代 RC4，在本仓库中打包为公开候选版本 `1.0.0rc1`）发现：仅在验证集选择的 PCA 在主冻结探针端点上仍然更强，且 JEPA 读出呈现低秩、各向异性几何。本仓库提供：

- Tex-JEPA 核心实现与训练/评估工具；
- 可复用的表征质量诊断与冻结/重拟合探针协议；
- 经整理的**公开聚合**基准表格与原创图表（不含原始人类数据）；
- 可在 CPU 上运行的合成数据 Quick Start 演示与 4 个可执行教学 Notebook；
- 中英双语研究报告、模型卡、数据使用政策与静态项目网站。

**范围边界：** 本研究仅为观察性计算研究；标签是基于表达评分的代理变量，分组是 `study__sample` 代理；修订测试集与外部队列均已被先前查看（previously inspected）。不可用于临床、因果或患者级用途。

## 02 核心发现

![受控主基准](assets/figures/benchmark_main.png)

*真实聚合受控结果（修订测试集完整输入；冻结训练集拟合探针；入选 JEPA 为 5 个预注册种子）。差值为负表示 PCA 更高。修订测试队列已被先前查看。*

| 方法 | AUROC（均值 ± 标准差） | AUPRC | 相对公平 PCA 的 Δ [95% CI] | 证据等级 | 说明 |
|---|---:|---:|---|---|---|
| **公平选择的 PCA**（`n_components=200, C=0.01`） | **0.8309**（确定性） | 0.7696 | 0（参照） | Reference | 验证集选择；闭式解 |
| **入选 JEPA**（`random_tme`, `z_cell`, 5 种子） | **0.8109 ± 0.0037** | 0.7317 | **−0.0201** [−0.0453, −0.0157] | L0（主终点） | 5 个种子全部为负；冻结探针 |
| 固定 PCA50（历史参照） | 0.8131 | 0.7387 | −0.0178 [−0.0317, −0.0159] | Reference | 并非唯一 PCA 基线 |
| AutoEncoder（seed42 基线） | 0.8229 | 0.7549 | −0.0080 [−0.0245, −0.0051] | L0 | 单种子；上下文掩码输入 |
| 监督 MLP（参照） | 0.8005 | 0.7279 | −0.0305 [−0.0354, −0.0205] | L0（监督参照） | 训练使用标签；不是冻结探针表征 |

**要点**

1. **强简单基线：** 验证集选择的 PCA + Logistic Regression 是本研究中最强的冻结探针方法。
2. **JEPA 落后的原因：** JEPA 128 维输出低秩/各向异性（有效秩 4.86–5.23 / 128，而 PCA(512) 为 219.14 / 512），余弦相似度高且冗余；TME 分支增加容量并将 predictor 输入宽度从 128 变为 256。
3. **评估方式很重要：** 冻结训练集拟合探针暴露了 TME 置零导致的退化（0.785→0.707），而测试队列内重拟合探针基本吸收了该退化（0.783）。
4. **有限证据：** 修订测试集与外部队列均已被先前查看；Level 4 独立泛化不可获得，外部结果为描述性（PCA 仍具竞争力）。

所有数字可追溯至 `benchmarks/results/model_comparison.csv`、`evidence_levels.csv` 与 `paired_comparisons.csv`；逐列定义见 `benchmarks/results/` 中的数据字典与评估协议。

## 03 项目意义

- **方法学诚实：** 负面结果与不确定性是一等输出；PCA 与 JEPA 获得相同的验证集选择预算。
- **机制诊断：** 系统研究表征几何、容量匹配、冻结 vs 重拟合探针以及掩码公平性。
- **无需私有数据的可复现性：** 本仓库一切内容均可在 CPU 上用合成数据与公开聚合表运行；理解与测试代码不需要原始人类数据。
- **清晰范围：** 表达代理标签与样本级 TME 汇总；不提出临床、因果或监管声明。

## 04 研究历程

![研究时间线](assets/figures/research_timeline.png)

```mermaid
flowchart LR
    A[1 初始假设] --> B[2 意外结果<br/>早期 PCA 0.7822 vs JEPA 0.6918]
    B --> C[3 独立审计<br/>输入预算、预处理、探针]
    C --> D[4 受控重评估<br/>修订真实数据]
    D --> E[5 表征诊断<br/>几何、容量、探针]
    E --> F[6 公平最终基准<br/>PCA 0.8309 vs JEPA 0.8109]
```

完整叙述见 [docs/research_story.md](docs/research_story.md)。不同迭代（legacy/revised/RC4/synthetic）的协议不同，不可混合成单一排名。详细结果与负面发现见 [docs/results.md](docs/results.md)。

## 05 基准结果

### 主要受控对比

- **队列：** 修订 TMEAtlas 测试划分（12,008 个 CD8⁺ 目标细胞 / 26 个 `study__sample` 分组），**已被先前查看的评估队列**。
- **探针：** 冻结训练集拟合 Logistic Regression（`class_weight='balanced'`、`lbfgs`，`C` 仅在验证集选择；入选 JEPA 的测试探针 C=10.0；公平 PCA `C=0.01`）。
- **公平 PCA 选择：** 验证网格 `n_components ∈ {10,20,50,100,200,300,512}` × `C ∈ {0.01,0.1,1.0,10.0}` → `n_components=200, C=0.01`，验证 AUROC 0.819916。
- **JEPA 选择：** 验证集唯一排序跨模型家族/读出 → `random_tme / z_cell`（发现种子 42/1/2 验证 AUROC 均值 0.791697）；冻结后仅评估测试集一次。
- **随机种子：** 正式 JEPA 种子 42、1、2、3、4（均值 0.8109；标准差 0.0037；各种子 0.8094、0.8112、0.8069、0.8169、0.8098）。

### 共享掩码与探针协议

- 共享掩码在所有方法间使用相同的逐细胞掩码；可见比例：random 0.5000 ± 0.0090；functional 0.4882 ± 0.0502。
- 冻结共享掩码：入选 JEPA − 公平 PCA = −0.0034 [−0.0265, +0.0012]（random），−0.0056 [−0.0272, −0.0016]（functional），均为 Level 0。
- 重拟合共享掩码点估计为正（+0.0249, p=0.48；+0.0204, p=0.51），但置信区间包含 0——这是探针协议敏感性，不是稳健优势。
- 功能性掩码未优于随机掩码；若干探索性 BH 显著对比反而支持随机掩码。

数据：[`model_comparison.csv`](benchmarks/results/model_comparison.csv) · [`paired_comparisons.csv`](benchmarks/results/paired_comparisons.csv) · [`evidence_levels.csv`](benchmarks/results/evidence_levels.csv) · [数据字典](benchmarks/results/data_dictionary.md) · [数据来源说明](benchmarks/results/source_description.md) · [协议细节](benchmarks/results/evaluation_protocol.md)。

## 06 模型架构

![模型架构](assets/architecture/architecture.png)

- **Cell Encoder：** MLP `n_genes → 512 → 512 → 128`（LayerNorm、GELU、Dropout）→ L2 归一化 `z_cell`（128 维；不输入 TME）。
- **TME Encoder（可选）：** MLP `n_genes → 512 → 512 → 128` → 由样本级 TME 平均表达得到 `z_tme`。
- **Target Encoder：** Cell Encoder 的 EMA 副本（无梯度）。
- **Predictor：** `concat(z_cell, z_tme)` 输入 256（无 TME 时 128）→ MLP → `z ∈ R^128`。
- **目标函数：** 潜在空间预测 + 方差/协方差正则化。

**TME 容量说明：** 启用 TME 增加 1,878,542 个参数，将 predictor 输入从 128 扩展为 256，总参数从 4,939,676 增至 6,884,010（在线可训练参数 4,742,812 vs 2,798,478），前向计算从 5.58 增至 9.45 MFLOPs/细胞。容量匹配对照与残余结构差异见 [`capacity_control_summary.csv`](benchmarks/results/capacity_control_summary.csv) 与 [docs/architecture.md](docs/architecture.md)。

## 07 表征几何

![表征几何](assets/figures/representation_geometry.png)

- JEPA predictor `z` 有效秩 **4.86 / 128**；`z_cell` **5.23 / 128**；AutoEncoder **36.27 / 128**；PCA(50) **13.34 / 50**；PCA(512) **219.14 / 512**。
- 在已测量的 JEPA 128 维读出中：top-10 能量约 0.97–0.996，平均成对余弦约 0.58–0.74（functional+TME seed42：`z` 为 0.709、`z_cell` 为 0.684；random+TME seed42 `z_cell` 为 0.582），平均非对角绝对相关约 0.34–0.41。
- 未观察到死维度（方差 <1e-8）；这属于**严重各向异性 / 类部分坍缩压缩**，不是完全秩 1 坍缩。有效秩是连续几何汇总，不是基因数量或生物学维度的字面计数。

可用 [`scripts/analysis/representation_diagnostics.py`](scripts/analysis/representation_diagnostics.py) 或 [Notebook 02](notebooks/02_representation_geometry.ipynb) 复现。详见 [docs/representation_geometry.md](docs/representation_geometry.md)、[`representation_metrics.csv`](benchmarks/results/representation_metrics.csv)、[`representation_level_benchmark.csv`](benchmarks/results/representation_level_benchmark.csv)。

## 08 评估协议为何重要

![冻结与重拟合探针](assets/figures/frozen_vs_refit.png)

- **冻结训练集拟合探针**（仅在训练集拟合、原样应用）暴露 predictor `z` 的 TME 置零退化：0.785→0.707。
- **测试队列内 GroupKFold 重拟合探针**能适应置零后的 TME 特征并恢复到 0.783——从而掩盖这种依赖。
- `z_cell` 按构造对 TME 打乱/置零不变，因此其零 TME 差值是预期行为（不能作为 predictor `z` 不依赖 TME 的证据）。

公平规则：各方法可见特征一致、仅验证集选择、不使用测试标签调参、分组级 bootstrap、多重性控制与证据等级 0–4。详见 [docs/evaluation_protocol.md](docs/evaluation_protocol.md) 与 [Notebook 03](notebooks/03_fair_benchmark.ipynb)。

## 09 快速开始

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[viz]"

# 运行 CPU 合成数据演示（无需 GPU、网络或真实数据）
texjepa demo --out-dir outputs/demo
# 或：
python examples/quickstart.py --out-dir outputs/demo
```

默认合成演示在 macOS arm64 实测（CPU，Python 3.12.16，PyTorch 2.16.0）：**内部计时 1.39 s / 墙钟 3.59 s，峰值 RSS 约 479 MB**；输出 `metrics.json`、`evaluation.csv`、`embeddings.npy`、`z_cell_embeddings.npy`、`training_loss.png`、`model_comparison.png`、`summary.html`、`checkpoints/demo_texjepa.pt`。**所有演示数据均为合成数据，不得作为科学结果引用。**

![合成数据演示对比](assets/figures/demo_comparison.png)

*来自合成数据快速开始演示的真实输出（仅合成数据；用于展示流程，不构成科学结论）。*

## 10 安装

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[viz]"
texjepa version
texjepa info
texjepa validate-config configs/demo.json
```

- **Python：** 声明支持 `>=3.10`；验证仅在 Python **3.12.16** 执行（macOS arm64，CPU）。Python 3.10/3.11 未在验证中执行。
- **可选依赖：** `[viz]` Matplotlib；`[data]` anndata+h5py；`[dev]` pytest/ruff/notebooks；`[full]` 全部。
- 不含原始人类数据；见 [docs/datasets.md](docs/datasets.md) 与 [docs/reproducibility.md](docs/reproducibility.md)。

## 11 运行合成数据演示

```bash
texjepa demo --out-dir outputs/demo
python examples/quickstart.py --out-dir outputs/demo --patients 12 --cells-per-patient 40 --genes 120 --epochs 1 --seed 7
```

演示会生成合成患者/细胞/基因，将 16 个 marker 基因排除出输入，在 CPU 上训练小型 Tex-JEPA，提取 `z` 与 `z_cell`，运行按患者分组的线性探针，并与合成 PCA+LogReg、监督 LogReg 比较，最后写出图表与自包含 HTML 摘要。所有输出均明确标注为合成数据。详见 [docs/quickstart.md](docs/quickstart.md)。

## 12 探索结果

- [Notebook 01 — 入门](notebooks/01_quickstart.ipynb)
- [Notebook 02 — 表征几何](notebooks/02_representation_geometry.ipynb)
- [Notebook 03 — 公平基准](notebooks/03_fair_benchmark.ipynb)
- [Notebook 04 — 探索研究结果](notebooks/04_explore_results.ipynb)
- [公开基准表格](benchmarks/README.md) · [统计方法](benchmarks/statistics/statistical_methods.md) · [公开研究报告](docs/research_report_cn.md)（[中文 PDF](docs/reports/research_report_zh.pdf)） · [English report](docs/research_report.md)（[PDF](docs/reports/research_report_en.pdf)）
- [项目网站（本地预览）](website/index.html)

```bash
python scripts/analysis/public_benchmark_summary.py
python scripts/analysis/representation_diagnostics.py --out-dir outputs/representation_diagnostics
python scripts/analysis/frozen_vs_refit_probes.py --out-dir outputs/probe_protocols
```

## 13 复现基准

公开仓库无需私有数据即可复现**公开聚合检查、图表、合成演示、Notebook 与软件测试**。重新运行真实数据训练/评估需要从原始提供方获取 TMEAtlas/GEO 数据集，并按当地授权路径准备数据（不包含在仓库中）。详见 [docs/reproducibility.md](docs/reproducibility.md) 与 [docs/datasets.md](docs/datasets.md)。

```bash
pytest -q
ruff check .
python scripts/visualization/generate_assets.py --repo-root .
```

## 14 数据集

| 资源 | 角色 | 在本仓库中的用途 |
|---|---|---|
| TMEAtlas 修订面板（430,966 细胞、3,015 基因、250 个 `study__sample` 分组、35,595 个 CD8⁺ 目标细胞） | 受控同域研究 | 仅聚合结果；不含原始数据 |
| GSE115978 黑色素瘤（1,759 个 CD8⁺ 目标细胞 / 31 分组） | 外部描述性队列（已被先前查看） | 仅聚合结果；部分独立性 |
| GSE253352（23,223 个 CD8⁺ 目标细胞 / 8 名患者） | 外部描述性队列（已被先前查看） | 仅聚合结果；部分独立性 |
| 合成演示数据 | 软件演示 | 运行时生成；绝不是科学证据 |

原始数据条款受原提供方约束；见 [DATA_USAGE.md](DATA_USAGE.md) 与 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。本仓库不包含原始数据、H5AD 文件、患者标识、克隆编号、模型权重或逐细胞预测。

## 15 仓库结构

```text
tex-jepa/
├── README.md, README_CN.md
├── LICENSE, CITATION.cff, CHANGELOG.md, CONTRIBUTING.md, CODE_OF_CONDUCT.md, SECURITY.md
├── DATA_USAGE.md, MODEL_CARD.md, THIRD_PARTY_NOTICES.md
├── pyproject.toml, requirements.txt, .gitignore, .gitattributes
├── src/texjepa/            # 核心模型、数据、评估（统计、探针、表征诊断）、CLI、演示
├── scripts/                # 训练/评估脚本 + 公开分析与可视化脚本
├── configs/                # 演示、基准与 legacy 参考配置（无私有路径）
├── examples/quickstart.py  # 可运行合成数据快速开始
├── notebooks/              # 01–04 教学 Notebook（已执行、无私有路径）
├── benchmarks/             # 公开聚合结果、协议、统计方法、图表、数据字典
├── assets/                 # 原创 logo、banner、社交预览、架构、时间线与图表
├── docs/                   # 15+ 文档页面 + 中英双语公开研究报告 + PDF
├── website/                # 独立静态项目网站（本地预览，未部署）
├── tests/                  # 公开测试套件
└── .github/                # 本地 CI 工作流模板 + issue/PR 模板（此处未触发）
```

## 16 局限性

- 所有评估队列均**已被先前查看**；不存在独立验证队列（Level 4 不可获得）。
- 耗竭标签是**表达代理评分**，不是功能性耗竭。
- `study__sample` 分组是代理，不等于经证明的独立患者；测试集仅 26 个分组。
- 外部队列仅具部分独立性，标签为队列内相对定义，缺失基因用训练均值填补。
- TME 分支的容量/结构混杂无法完全消除；匹配对照仍存在 predictor 输入宽度与计算图差异。
- 冻结探针与重拟合探针结果可不同；结论依协议而定。
- 单种子/有限种子基线（AE、MLP、容量对照）、有限选择网格、共享硬件计时噪声。
- 不构成临床、因果、监管或商业声明；数据许可/再分发仍受原提供方约束。

详细讨论见 [docs/limitations.md](docs/limitations.md) 与 [docs/research_report_cn.md](docs/research_report_cn.md)。

## 17 路线图

见 [docs/roadmap.md](docs/roadmap.md)。优先事项：独立、预先设定的外部验证队列；更强的方差/协方差正则 JEPA 目标；更好的容量/结构匹配；更丰富的几何诊断与社区基准标准。

## 18 贡献指南

见 [CONTRIBUTING.md](CONTRIBUTING.md) 与 [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md)。欢迎独立复现、公平基线、表征诊断、统计评估改进、文档与 CPU 合成测试贡献。切勿提交原始/患者数据、权重、凭据或私有日志。

## 19 引用

引用元数据见 [CITATION.cff](CITATION.cff)。尚无已发表论文或 DOI；在主维护者正式宣布前，请勿引用任何 DOI、会议/期刊或发表记录。候选版本：`1.0.0rc1`（研究迭代 RC4）。

## 20 许可证

原创代码与文档以 [MIT License](LICENSE) 发布（Copyright © 2026 lhn0821）。MIT 许可证**不**延伸至第三方数据集、患者来源材料或外部内容。见 [DATA_USAGE.md](DATA_USAGE.md) 与 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。

## 21 参考文献

完整列表见 [docs/references.md](docs/references.md)。关键资源：

- LeCun Y. A Path Towards Autonomous Machine Intelligence. 2022.
- Assran M. et al. Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture. CVPR 2023. arXiv:2301.08243.
- Bardes A., Ponce J., LeCun Y. VICReg. ICLR 2022. arXiv:2105.04906.
- Kornblith S. et al. Similarity of Neural Network Representations Revisited. ICML 2019.
- Roy O., Vetterli M. The effective rank. EUSIPCO 2007.
- Wang T., Isola P. Alignment and Uniformity on the Hypersphere. ICML 2020.
- Jerby-Arnon L. et al. Cell 175:984–997 (2018). GSE115978.
- Steffin D. et al. Nature (2025). GSE253352（细节请到原始来源核实）。
- Januszyk M. et al. Nature (2026). TMEAtlas；Zenodo 10.5281/zenodo.23029384（条款请到原始来源核实）。

---

*本地 Research Preview 候选版本 —— 未部署、未推送 GitHub、未经同行评审。完整分析请阅读 [docs/research_report_cn.md](docs/research_report_cn.md) / [中文 PDF](docs/reports/research_report_zh.pdf) 或 [docs/research_report.md](docs/research_report.md) / [English PDF](docs/reports/research_report_en.pdf)。*
