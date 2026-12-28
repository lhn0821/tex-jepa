/* Public aggregate data for the Tex-JEPA Research Preview website.
 * Every number below is copied from benchmarks/results/*.csv in this repository.
 * No raw human data, patient-level rows or fabricated values are included.
 * Revised test and external cohorts were previously inspected; no Level 4 claim.
 */
window.TEXJEPA_DATA = {
  meta: {
    version: "1.0.0rc1",
    researchIteration: "RC4",
    cohortStatus: "previously inspected",
    primaryEndpoint: "revised test, full input, frozen train-fit probe",
    primaryDelta: -0.020097,
    primaryCI: [-0.045313, -0.015727],
    primaryP: 0.001998,
    primaryEvidence: "L0",
    fairPcaAuroc: 0.830948,
    selectedJepaAuroc: 0.810851,
    selectedJepaSd: 0.003745
  },

  methods: [
    {
      key: "pca_fair", nameEn: "Fairly selected PCA", nameZh: "公平选择的 PCA",
      shortEn: "Fair PCA (n=200, C=0.01)", shortZh: "公平 PCA（n=200, C=0.01）",
      auroc: 0.830948, sd: null, auprc: 0.769573, delta: 0, ciLow: 0, ciHigh: 0, p: 1,
      evidence: "Reference", nSeeds: 1, params: 603201, group: "baseline", reference: true,
      noteEn: "Validation-selected n_components=200, C=0.01; deterministic closed-form PCA + logistic probe.",
      noteZh: "验证集选出 n_components=200、C=0.01；确定性闭式 PCA + 逻辑回归探针。"
    },
    {
      key: "selected_jepa", nameEn: "Selected JEPA (random+TME, z_cell)", nameZh: "入选 JEPA（random+TME, z_cell）",
      shortEn: "Selected JEPA (z_cell, 5 seeds)", shortZh: "入选 JEPA（z_cell，5 种子）",
      auroc: 0.810851, sd: 0.003745, auprc: 0.731715, delta: -0.020097, ciLow: -0.045313, ciHigh: -0.015727, p: 0.001998,
      evidence: "L0 (primary)", nSeeds: 5, params: 6884010, group: "jepa",
      noteEn: "Validation-only selected family/readout; 5 pre-registered seeds 42/1/2/3/4; primary contrast is negative vs fair PCA.",
      noteZh: "验证集唯一选择家族/读出；5 个预注册种子 42/1/2/3/4；主要对比相对公平 PCA 为负。"
    },
    {
      key: "pca_hist", nameEn: "Historical PCA(50), C=1", nameZh: "历史固定 PCA(50), C=1",
      shortEn: "Fixed PCA(50), C=1", shortZh: "固定 PCA(50), C=1",
      auroc: 0.813106, sd: null, auprc: 0.738730, delta: -0.017842, ciLow: -0.031732, ciHigh: -0.015929, p: 0.001998,
      evidence: "Reference", nSeeds: 1, params: 150801, group: "baseline",
      noteEn: "Historical fixed PCA(50) C=1 reference retained separately; not used as the only PCA baseline.",
      noteZh: "历史固定 PCA(50) C=1 参照单独保留；不作为唯一 PCA 基线。"
    },
    {
      key: "autoencoder", nameEn: "AutoEncoder (seed42 baseline)", nameZh: "AutoEncoder（seed42 基线）",
      shortEn: "AutoEncoder (seed42)", shortZh: "AutoEncoder（seed42）",
      auroc: 0.822947, sd: null, auprc: 0.754937, delta: -0.008001, ciLow: -0.024486, ciHigh: -0.005085, p: 0.011988,
      evidence: "L0", nSeeds: 1, params: 4016853, group: "baseline",
      noteEn: "Single-seed AutoEncoder representation baseline (seed42); input context masking during training.",
      noteZh: "单种子 AutoEncoder 表征基线（seed42）；训练时使用输入上下文掩码。"
    },
    {
      key: "mlp", nameEn: "Supervised MLP (reference)", nameZh: "监督 MLP（参照）",
      shortEn: "Supervised MLP (reference)", shortZh: "监督 MLP（参照）",
      auroc: 0.800464, sd: null, auprc: 0.727921, delta: -0.030484, ciLow: -0.035415, ciHigh: -0.020488, p: 0.001998,
      evidence: "L0 (supervised ref)", nSeeds: 1, params: 1872770, group: "baseline",
      noteEn: "Uses labels during training; not a frozen-probe representation baseline.",
      noteZh: "训练使用标签；不是冻结探针表征基线。"
    },
    {
      key: "noTME_zcell", nameEn: "JEPA no-TME (z_cell)", nameZh: "JEPA 无 TME（z_cell）",
      shortEn: "JEPA no-TME z_cell", shortZh: "JEPA 无 TME z_cell",
      auroc: 0.774299, sd: 0.003917, auprc: 0.677691, delta: -0.056649, ciLow: -0.077224, ciHigh: -0.037300, p: 0.001998,
      evidence: "L0", nSeeds: 3, params: 4939676, group: "jepa",
      noteEn: "Functional-mask JEPA without TME branch; 3 seeds 42/1/2 in capacity-control analysis.",
      noteZh: "无 TME 分支的 functional 掩码 JEPA；容量对照分析中 3 个种子 42/1/2。"
    },
    {
      key: "func_zcell", nameEn: "JEPA functional+TME (z_cell)", nameZh: "JEPA functional+TME（z_cell）",
      shortEn: "Functional+TME z_cell", shortZh: "Functional+TME z_cell",
      auroc: 0.792320, sd: 0.003079, auprc: 0.707594, delta: -0.038628, ciLow: -0.065993, ciHigh: -0.025821, p: 0.001998,
      evidence: "L0", nSeeds: 5, params: 6884010, group: "jepa",
      noteEn: "Functional-module masking + TME, z_cell readout; 5 seeds 42/1/2/3/4.",
      noteZh: "功能性模块掩码 + TME，z_cell 读出；5 个种子 42/1/2/3/4。"
    },
    {
      key: "random_zcell", nameEn: "JEPA random+TME (z_cell)", nameZh: "JEPA random+TME（z_cell）",
      shortEn: "Random+TME z_cell", shortZh: "Random+TME z_cell",
      auroc: 0.810851, sd: 0.003745, auprc: 0.731715, delta: -0.020097, ciLow: -0.045313, ciHigh: -0.015727, p: 0.001998,
      evidence: "L0", nSeeds: 5, params: 6884010, group: "jepa",
      noteEn: "Random masking + TME, z_cell readout; selected JEPA family; 5 seeds 42/1/2/3/4.",
      noteZh: "随机掩码 + TME，z_cell 读出；入选 JEPA 家族；5 个种子 42/1/2/3/4。"
    },
    {
      key: "jepa_cell_encoder", nameEn: "JEPA Cell Encoder (z_cell; readout-level view)", nameZh: "JEPA Cell Encoder（z_cell；读出层视角）",
      shortEn: "Cell Encoder z_cell (same as selected)", shortZh: "Cell Encoder z_cell（同入选）",
      auroc: 0.810851, sd: 0.003745, auprc: 0.731715, delta: -0.020097, ciLow: -0.045313, ciHigh: -0.015727, p: 0.001998,
      evidence: "L0", nSeeds: 5, params: 6884010, group: "jepa",
      noteEn: "Readout-level view of the selected z_cell representation; same values as selected/random z_cell by design.",
      noteZh: "入选 z_cell 表征的读出层视角；按设计数值与 selected/random z_cell 相同。"
    },
    {
      key: "func_z", nameEn: "JEPA functional+TME predictor (z)", nameZh: "JEPA functional+TME predictor（z）",
      shortEn: "Functional+TME predictor z", shortZh: "Functional+TME predictor z",
      auroc: 0.787683, sd: 0.001971, auprc: 0.700290, delta: -0.043266, ciLow: -0.072514, ciHigh: -0.031860, p: 0.001998,
      evidence: "L0", nSeeds: 5, params: 6884010, group: "jepa",
      noteEn: "Functional-module masking + TME, predictor z readout; 5 seeds 42/1/2/3/4.",
      noteZh: "功能性模块掩码 + TME，predictor z 读出；5 个种子 42/1/2/3/4。"
    }
  ],

  seeds: [
    { seed: "42", value: 0.809402 },
    { seed: "1", value: 0.811228 },
    { seed: "2", value: 0.806888 },
    { seed: "3", value: 0.816938 },
    { seed: "4", value: 0.809800 }
  ],

  representationLevel: [
    { id: "pca50", group: "pca", labelEn: "PCA(50)", labelZh: "PCA(50)", dim: 50, valAuroc: 0.7998, frozenAuroc: 0.8136, frozenAuprc: 0.7395, refitAuroc: 0.8052, erank: 13.34 },
    { id: "pca512", group: "pca", labelEn: "PCA(512)", labelZh: "PCA(512)", dim: 512, valAuroc: 0.8143, frozenAuroc: 0.8255, frozenAuprc: 0.7617, refitAuroc: 0.7479, erank: 219.14 },
    { id: "pca_fair", group: "pca", labelEn: "PCA (validation-selected, n=200)", labelZh: "PCA（验证集选择，n=200）", dim: 200, valAuroc: 0.8199, frozenAuroc: 0.8309, frozenAuprc: 0.7696, refitAuroc: 0.7993, erank: 58.89 },
    { id: "rc3_tme_s42_z", group: "jepa", labelEn: "JEPA TME predictor z (seed42)", labelZh: "JEPA TME predictor z（seed42）", dim: 128, valAuroc: 0.7636, frozenAuroc: 0.7851, frozenAuprc: 0.6996, refitAuroc: 0.7802, erank: 4.86 },
    { id: "rc3_tme_s42_zcell", group: "jepa", labelEn: "JEPA TME cell z_cell (seed42)", labelZh: "JEPA TME cell z_cell（seed42）", dim: 128, valAuroc: 0.7719, frozenAuroc: 0.7911, frozenAuprc: 0.7072, refitAuroc: 0.7840, erank: 5.23 },
    { id: "rc3_tme_s42_cellhidden", group: "jepa", labelEn: "JEPA TME cell hidden512 (seed42)", labelZh: "JEPA TME cell hidden512（seed42）", dim: 512, valAuroc: 0.7907, frozenAuroc: 0.8061, frozenAuprc: 0.7266, refitAuroc: 0.7627, erank: 5.92 },
    { id: "rc3_tme_s42_predhidden", group: "jepa", labelEn: "JEPA TME predictor hidden512 (seed42)", labelZh: "JEPA TME predictor hidden512（seed42）", dim: 512, valAuroc: 0.7806, frozenAuroc: 0.7949, frozenAuprc: 0.7088, refitAuroc: 0.7769, erank: 7.16 },
    { id: "rc3_tme_s42_tme", group: "jepa", labelEn: "JEPA TME encoder output (seed42)", labelZh: "JEPA TME 编码器输出（seed42）", dim: 128, valAuroc: 0.4915, frozenAuroc: 0.5481, frozenAuprc: 0.4153, refitAuroc: 0.5543, erank: 6.45 },
    { id: "rc3_tme_s42_concatz", group: "jepa", labelEn: "JEPA TME [z_cell||z] (seed42)", labelZh: "JEPA TME [z_cell||z]（seed42）", dim: 256, valAuroc: 0.7742, frozenAuroc: 0.7930, frozenAuprc: 0.7076, refitAuroc: 0.7863, erank: 5.16 },
    { id: "rc3_tme_s42_concatztme", group: "jepa", labelEn: "JEPA TME [z_cell||z_tme] (seed42)", labelZh: "JEPA TME [z_cell||z_tme]（seed42）", dim: 256, valAuroc: 0.7720, frozenAuroc: 0.7901, frozenAuprc: 0.7111, refitAuroc: 0.7814, erank: 6.91 },
    { id: "rc3_noTME_s42_z", group: "jepa", labelEn: "JEPA no-TME predictor z (seed42)", labelZh: "JEPA 无 TME predictor z（seed42）", dim: 128, valAuroc: 0.7538, frozenAuroc: 0.7716, frozenAuprc: 0.6807, refitAuroc: 0.7641, erank: 5.62 },
    { id: "rc3_noTME_s42_zcell", group: "jepa", labelEn: "JEPA no-TME cell z_cell (seed42)", labelZh: "JEPA 无 TME cell z_cell（seed42）", dim: 128, valAuroc: 0.7523, frozenAuroc: 0.7729, frozenAuprc: 0.6853, refitAuroc: 0.7710, erank: 6.29 },
    { id: "rc3_noTME_s42_cellhidden", group: "jepa", labelEn: "JEPA no-TME cell hidden512 (seed42)", labelZh: "JEPA 无 TME cell hidden512（seed42）", dim: 512, valAuroc: 0.7632, frozenAuroc: 0.7784, frozenAuprc: 0.6891, refitAuroc: 0.7446, erank: 9.12 },
    { id: "rc3_noTME_s42_predhidden", group: "jepa", labelEn: "JEPA no-TME predictor hidden512 (seed42)", labelZh: "JEPA 无 TME predictor hidden512（seed42）", dim: 512, valAuroc: 0.7596, frozenAuroc: 0.7768, frozenAuprc: 0.6831, refitAuroc: 0.7663, erank: 9.51 },
    { id: "rc3_noTME_s42_concatz", group: "jepa", labelEn: "JEPA no-TME [z_cell||z] (seed42)", labelZh: "JEPA 无 TME [z_cell||z]（seed42）", dim: 256, valAuroc: 0.7563, frozenAuroc: 0.7740, frozenAuprc: 0.6840, refitAuroc: 0.7715, erank: 6.09 },
    { id: "rc3_random_s42_z", group: "jepa", labelEn: "JEPA random+TME predictor z (seed42)", labelZh: "JEPA random+TME predictor z（seed42）", dim: 128, valAuroc: 0.7819, frozenAuroc: 0.8013, frozenAuprc: 0.7166, refitAuroc: 0.7861, erank: 4.74 },
    { id: "rc3_random_s42_zcell", group: "jepa", labelEn: "JEPA random+TME cell z_cell (seed42)", labelZh: "JEPA random+TME cell z_cell（seed42）", dim: 128, valAuroc: 0.7897, frozenAuroc: 0.8094, frozenAuprc: 0.7283, refitAuroc: 0.7948, erank: 5.22 },
    { id: "ae_seed42", group: "ae", labelEn: "AutoEncoder representation (seed42)", labelZh: "AutoEncoder 表征（seed42）", dim: 128, valAuroc: 0.8114, frozenAuroc: 0.8229, frozenAuprc: 0.7549, refitAuroc: 0.8165, erank: 36.27 }
  ],

  geometry: [
    { id: "pca50", label: "PCA(50)", group: "baseline", dim: 50, erank: 13.34, top10: 0.8354, cosine: 0.697, corr: 0.191 },
    { id: "pca512", label: "PCA(512)", group: "baseline", dim: 512, erank: 219.14, top10: 0.3222, cosine: 0.427, corr: 0.028 },
    { id: "ae", labelEn: "AutoEncoder latent (128-d)", labelZh: "AutoEncoder latent（128 维）", group: "baseline", dim: 128, erank: 36.27, top10: null, cosine: 0.709, corr: 0.170 },
    { id: "jepa_fn_z", labelEn: "JEPA functional+TME z (128-d)", labelZh: "JEPA functional+TME z（128 维）", group: "jepa", dim: 128, erank: 4.86, top10: 0.9950, cosine: 0.709, corr: 0.391 },
    { id: "jepa_fn_zcell", labelEn: "JEPA functional+TME z_cell (128-d)", labelZh: "JEPA functional+TME z_cell（128 维）", group: "jepa", dim: 128, erank: 5.23, top10: 0.9884, cosine: 0.684, corr: 0.384 },
    { id: "jepa_rand_zcell", labelEn: "JEPA random+TME z_cell (128-d)", labelZh: "JEPA random+TME z_cell（128 维）", group: "jepa", dim: 128, erank: 5.22, top10: 0.9883, cosine: 0.582, corr: 0.395 }
  ],

  capacity: {
    tme: { total: 6884010, trainable: 4742812, tmeParams: 1878542, predictorParams: 723072, predictorInput: 256, flops: 9.45, storageMb: 26.26 },
    noTme: { total: 4939676, trainable: 2798478, tmeParams: 0, predictorParams: 657280, predictorInput: 128, flops: 5.58, storageMb: 18.84 },
    controls: [
      { key: "noTME_h512", labelEn: "No-TME hidden512 (3 seeds)", labelZh: "无 TME hidden512（3 种子）", auroc: 0.774299, delta: 0.017624, ci: [0.003542, 0.020562] },
      { key: "noTME_h736", labelEn: "No-TME hidden736 (trainable-matched, 3 seeds)", labelZh: "无 TME hidden736（可训练参数匹配，3 种子）", auroc: 0.779459, delta: 0.012465, ci: [0.000506, 0.016971] },
      { key: "noTME_h656", labelEn: "No-TME hidden656 (total-matched, 3 seeds)", labelZh: "无 TME hidden656（总参数匹配，3 种子）", auroc: 0.781585, delta: 0.010339, ci: [0.001329, 0.019150] }
    ],
    tmeReference: 0.791923
  },

  probes: [
    { readout: "z", condition: "full_input", frozen: 0.785054, refitC1: 0.780192, refitSelected: 0.784747 },
    { readout: "z", condition: "tme_shuffled", frozen: 0.786722, refitC1: 0.781592, refitSelected: 0.784728 },
    { readout: "z", condition: "tme_zero", frozen: 0.707489, refitC1: 0.783424, refitSelected: 0.785493 },
    { readout: "z", condition: "shared_random_mask50", frozen: 0.778293, refitC1: 0.774659, refitSelected: 0.776013 },
    { readout: "z", condition: "shared_functional_mask50", frozen: 0.783773, refitC1: 0.778841, refitSelected: 0.781296 },
    { readout: "z_cell", condition: "full_input", frozen: 0.791064, refitC1: 0.784035, refitSelected: 0.787143 },
    { readout: "z_cell", condition: "tme_shuffled", frozen: 0.791064, refitC1: 0.784035, refitSelected: 0.787143 },
    { readout: "z_cell", condition: "tme_zero", frozen: 0.791064, refitC1: 0.784035, refitSelected: 0.787143 },
    { readout: "z_cell", condition: "shared_random_mask50", frozen: 0.780032, refitC1: 0.775408, refitSelected: 0.775851 },
    { readout: "z_cell", condition: "shared_functional_mask50", frozen: 0.785323, refitC1: 0.780876, refitSelected: 0.780630 }
  ],

  masking: {
    randomVisibleMean: 0.5000, randomVisibleSd: 0.0090,
    functionalVisibleMean: 0.4882, functionalVisibleSd: 0.0502,
    frozenRandomDelta: -0.0034, frozenRandomCI: [-0.0265, 0.0012],
    frozenFunctionalDelta: -0.0056, frozenFunctionalCI: [-0.0272, -0.0016],
    refitRandomDelta: 0.0249, refitRandomP: 0.48,
    refitFunctionalDelta: 0.0204, refitFunctionalP: 0.51
  },

  external: [
    { cohort: "GSE115978", diseaseEn: "Melanoma (Smart-seq2)", diseaseZh: "黑色素瘤（Smart-seq2）", cells: 1759, groups: 31,
      pcaFrozen: 0.8822, pcaRefit: 0.8559, jepaFrozen: 0.7577, jepaRefit: 0.7444 },
    { cohort: "GSE253352", diseaseEn: "CAR-T biopsies (10x)", diseaseZh: "CAR-T 活检（10x）", cells: 23223, groups: 8,
      pcaFrozen: 0.8114, pcaRefit: 0.8276, jepaFrozen: 0.7075, jepaRefit: 0.7017 }
  ],

  cost: {
    jepaTrainMeanSec: 599.8, jepaTrainSd: 11.8, jepaTrainRange: [583.7, 614.5],
    totalGpuHours: 2.34,
    cpu: [
      { labelEn: "TME functional hidden512", labelZh: "TME functional hidden512", msBatch: 17.289, msCell: 0.03377 },
      { labelEn: "Random+TME hidden512", labelZh: "Random+TME hidden512", msBatch: 17.891, msCell: 0.03494 },
      { labelEn: "No-TME hidden512", labelZh: "无 TME hidden512", msBatch: 9.129, msCell: 0.01783 },
      { labelEn: "PCA(512) linear transform", labelZh: "PCA(512) 线性变换", msBatch: 4.588, msCell: 0.00896 }
    ]
  }
};
