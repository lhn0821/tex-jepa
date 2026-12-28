/* Tex-JEPA Research Preview — interactive results and bilingual UI.
 * Vanilla JS only; no external libraries, trackers or network calls.
 * All chart values come from window.TEXJEPA_DATA, copied from public aggregate CSVs.
 */
(function () {
  "use strict";

  var DATA = window.TEXJEPA_DATA;
  if (!DATA) { return; }

  var state = {
    lang: "en",
    metric: "auroc",
    filter: "all",
    selectedMethod: "selected_jepa",
    repMetric: "frozenAuroc",
    selectedRep: "pca_fair",
    cohort: "all",
    geoMetric: "erank",
    probeReadout: "z",
    probeCondition: "full_input"
  };

  var I18N = {
    en: {
      allMethods: "All methods", uniqueReadouts: "Unique readouts", jepaOnly: "JEPA only", baselines: "Baselines & PCA",
      fullInput: "Full input", tmeShuffled: "TME shuffled", tmeZero: "TME zero",
      sharedRandom: "Shared random mask 50%", sharedFunctional: "Shared functional mask 50%",
      auroc: "AUROC", auprc: "AUPRC", delta: "Δ vs fair PCA", ci: "95% CI", pBoot: "p (bootstrap)",
      seeds: "Seeds", params: "Parameters", evidence: "Evidence", cohortStatus: "Cohort status",
      inspected: "Previously inspected evaluation cohort", note: "Note", reference: "Reference",
      l0Primary: "L0 (primary)", l0Supervised: "L0 (supervised reference)",
      meanSd: "Mean ± SD", deltaLabel: "Δ vs fair PCA [95% CI]",
      seedLabel: "Seed", deltaMean: "Δ vs mean", value: "Value",
      frozenProbe: "Frozen train-fit probe", refitC1: "Refit GroupKFold (C=1)", refitSelected: "Refit GroupKFold (C selected)",
      frozenDelta: "Frozen Δ vs full input", refitDelta: "Refit C-selected Δ vs full input",
      condition: "Condition", readout: "Readout", probeNoteTitle: "Protocol note",
      geoEffectiveRank: "Effective rank", geoTop10: "Top-10 energy", geoCosine: "Mean pairwise cosine", geoCorr: "Mean |off-diagonal correlation|",
      geoErankNote: "Higher effective rank means variance is spread over more dimensions. Effective rank is an entropy-based continuous summary — not a literal count of genes or biological dimensions — and does not prove complete collapse or a causal mechanism. PCA(512) 219.14/512 vs JEPA ~4.9–5.2/128 vs AutoEncoder 36.27/128.",
      geoTop10Note: "Fraction of squared spectral energy captured by the top 10 components. JEPA 128-d readouts are ~0.97–0.996; PCA(512) is 0.322; AutoEncoder top-10 energy is not in the public aggregate table (n/a).",
      geoCosNote: "Mean pairwise cosine similarity after row normalization. Higher values indicate more clustered/anisotropic directions. Across measured JEPA 128-d readouts values are ~0.58–0.74 (functional+TME seed42: 0.709 z / 0.684 z_cell; random+TME seed42 z_cell: 0.582).",
      geoCorrNote: "Mean absolute off-diagonal Pearson correlation between embedding dimensions. Higher values indicate linear redundancy. JEPA 128-d readouts are ~0.34–0.41; PCA(512) is 0.028.",
      externalTitle: "External cohort comparison (descriptive; previously inspected)",
      externalPCA: "Fair PCA", externalJEPA: "Selected JEPA (5-seed mean)", externalFrozen: "Frozen train-fit probe", externalRefit: "Within-cohort refit (C=1)",
      externalGap: "PCA − JEPA gap", externalCells: "CD8⁺ cells", externalGroups: "Groups",
      externalCaveat: "Descriptive only: previously inspected cohort, partial independence, cohort-relative expression-proxy labels, missing-genes training-mean imputation. No confirmatory or Level 4 claim.",
      probesFull: "Full input: frozen and refit probes are compared on identical representations.",
      probesZeroZ: "TME zero: for predictor z the frozen probe drops from 0.7851 to 0.7075 while refit recovers to 0.7834–0.7855 — refitting largely masks the dependence on TME inputs.",
      probesZeroZcell: "TME zero: selected z_cell has no TME input by construction, so the zero-TME delta is 0 — expected, not evidence about predictor z.",
      probesShuffleZ: "TME shuffled: predictor z frozen probe remains 0.7867 (close to full input 0.7851), while z_cell is invariant by construction.",
      probesShuffleZcell: "TME shuffled: z_cell has no TME input by construction, so values equal the full-input condition.",
      probesMask: "Shared mask: every method sees identical per-cell visible genes. Visible fraction is 0.5000 ± 0.0090 (random) or 0.4882 ± 0.0502 (functional). Refit probes are secondary/transductive and can absorb condition-specific changes.",
      copied: "Commands copied to clipboard.", copyFallback: "Copy failed — select the code block and copy manually.",
      readoutLevelNote: "Readout-level comparison; for z_cell the selected/random JEPA and readout-level view share values by design.",
      refitSecondary: "Refit probes are secondary within-cohort protocols and are transductive; use frozen probes for primary claims.",
      cohortBoth: "Both cohorts", allRows: "All 18 representations",
      yes: "Yes", no: "No"
    },
    zh: {
      allMethods: "所有方法", uniqueReadouts: "唯一读出", jepaOnly: "仅 JEPA", baselines: "基线与 PCA",
      fullInput: "完整输入", tmeShuffled: "TME 打乱", tmeZero: "TME 置零",
      sharedRandom: "共享随机掩码 50%", sharedFunctional: "共享功能性掩码 50%",
      auroc: "AUROC", auprc: "AUPRC", delta: "相对公平 PCA 的 Δ", ci: "95% CI", pBoot: "p 值（bootstrap）",
      seeds: "种子数", params: "参数量", evidence: "证据等级", cohortStatus: "队列状态",
      inspected: "先前查看过的评估队列", note: "备注", reference: "参照",
      l0Primary: "L0（主要）", l0Supervised: "L0（监督参照）",
      meanSd: "均值 ± 标准差", deltaLabel: "相对公平 PCA 的 Δ [95% CI]",
      seedLabel: "种子", deltaMean: "相对均值", value: "数值",
      frozenProbe: "冻结训练集拟合探针", refitC1: "重拟合 GroupKFold（C=1）", refitSelected: "重拟合 GroupKFold（选择 C）",
      frozenDelta: "冻结探针相对完整输入 Δ", refitDelta: "重拟合（选择 C）相对完整输入 Δ",
      condition: "条件", readout: "读出", probeNoteTitle: "协议说明",
      geoEffectiveRank: "有效秩", geoTop10: "Top-10 能量占比", geoCosine: "平均成对余弦", geoCorr: "平均非对角绝对相关",
      geoErankNote: "有效秩越高表示方差分布在更多维度上。有效秩是基于熵的连续汇总——不是基因数量或生物学维度的字面计数——也不能证明完全坍缩或因果机制。PCA(512) 219.14/512 vs JEPA 约 4.9–5.2/128 vs AutoEncoder 36.27/128。",
      geoTop10Note: "前 10 个成分占平方谱能量的比例。JEPA 128 维读出约 0.97–0.996；PCA(512) 为 0.322；公开聚合表未提供 AutoEncoder 的 top-10 能量（n/a）。",
      geoCosNote: "行归一化后的平均成对余弦相似度。数值越高表示方向越聚集/各向异性。已测量的 JEPA 128 维读出约 0.58–0.74（functional+TME seed42：z 0.709 / z_cell 0.684；random+TME seed42 z_cell 0.582）。",
      geoCorrNote: "嵌入各维之间非对角 Pearson 绝对相关均值。数值越高表示线性冗余越高。JEPA 128 维读出约 0.34–0.41；PCA(512) 为 0.028。",
      externalTitle: "外部队列比较（描述性；先前已查看）",
      externalPCA: "公平 PCA", externalJEPA: "入选 JEPA（5 种子均值）", externalFrozen: "冻结训练集拟合探针", externalRefit: "队列内重拟合（C=1）",
      externalGap: "PCA − JEPA 差距", externalCells: "CD8⁺ 细胞", externalGroups: "分组",
      externalCaveat: "仅为描述性：队列先前已查看，独立性仅部分成立，标签为队列内相对表达代理，缺失基因用训练均值填补。不作确认性或 Level 4 声明。",
      probesFull: "完整输入：在相同表征上比较冻结探针与重拟合探针。",
      probesZeroZ: "TME 置零：对 predictor z，冻结探针从 0.7851 降至 0.7075，而重拟合恢复到 0.7834–0.7855——重拟合基本掩盖了对 TME 输入的依赖。",
      probesZeroZcell: "TME 置零：入选 z_cell 按构造不输入 TME，因此零 TME 差值为 0——这是预期行为，不能作为 predictor z 的证据。",
      probesShuffleZ: "TME 打乱：predictor z 冻结探针仍为 0.7867（接近完整输入 0.7851），而 z_cell 按构造不变。",
      probesShuffleZcell: "TME 打乱：z_cell 按构造不输入 TME，因此数值等于完整输入条件。",
      probesMask: "共享掩码：每个方法看到完全相同的逐细胞可见基因。可见比例为 0.5000 ± 0.0090（随机）或 0.4882 ± 0.0502（功能性）。重拟合探针是次要/直推式的，可吸收条件相关变化。",
      copied: "命令已复制到剪贴板。", copyFallback: "复制失败——请选择代码块手动复制。",
      readoutLevelNote: "读出层比较；对 z_cell，入选/random JEPA 与读出层视角按设计数值相同。",
      refitSecondary: "重拟合探针是次要的队列内协议且为直推式；主要声明请使用冻结探针。",
      cohortBoth: "两个队列", allRows: "全部 18 个表征",
      yes: "是", no: "否"
    }
  };

  function L() { return I18N[state.lang] || I18N.en; }
  function txt(en, zh) { return state.lang === "zh" ? zh : en; }
  function fmt(x, d) { d = (d === undefined) ? 4 : d; return Number(x).toFixed(d); }
  function signed(x, d) { d = (d === undefined) ? 4 : d; return (x >= 0 ? "+" : "") + Number(x).toFixed(d); }
  function pct(x) { return (Number(x) * 100).toFixed(1) + "%"; }
  function esc(s) {
    return String(s).replace(/[&<>"']/g, function (c) {
      return { "&": "&amp;", "<": "&lt;", ">": "&gt;", "\"": "&quot;", "'": "&#39;" }[c];
    });
  }
  function byId(id) { return document.getElementById(id); }
  function evLabel(ev) {
    var s = String(ev || "");
    if (state.lang === "zh") {
      if (s.indexOf("Reference") === 0) return L().reference;
      if (s.indexOf("L0 (primary)") === 0) return L().l0Primary;
      if (s.indexOf("L0 (supervised") === 0) return L().l0Supervised;
    }
    return s;
  }
  function methodName(m) { return state.lang === "zh" ? (m.nameZh || m.nameEn) : m.nameEn; }
  function methodShort(m) { return state.lang === "zh" ? (m.shortZh || m.nameZh || m.nameEn) : (m.shortEn || m.nameEn); }
  function repName(r) { return state.lang === "zh" ? (r.labelZh || r.labelEn) : r.labelEn; }
  function geoName(g) { return state.lang === "zh" ? (g.labelZh || g.labelEn || g.label) : (g.labelEn || g.label); }

  /* ---------- language ---------- */
  function setLang(lang) {
    state.lang = lang === "zh" ? "zh" : "en";
    document.body.className = "lang-" + state.lang;
    document.documentElement.lang = state.lang === "zh" ? "zh-CN" : "en";
    var be = byId("lang-en"), bz = byId("lang-zh");
    if (be) be.setAttribute("aria-pressed", state.lang === "en" ? "true" : "false");
    if (bz) bz.setAttribute("aria-pressed", state.lang === "zh" ? "true" : "false");
    syncSelectOptions();
    renderAll();
  }
  function syncSelectOptions() {
    var filter = byId("method-filter");
    if (filter) {
      var vals = ["all", "unique", "jepa", "baseline"];
      var labels = [L().allMethods, L().uniqueReadouts, L().jepaOnly, L().baselines];
      for (var i = 0; i < filter.options.length; i++) {
        var idx = vals.indexOf(filter.options[i].value);
        if (idx >= 0) filter.options[i].textContent = labels[idx];
      }
      filter.value = state.filter;
    }
    var cond = byId("probe-condition");
    if (cond) {
      var cvals = ["full_input", "tme_shuffled", "tme_zero", "shared_random_mask50", "shared_functional_mask50"];
      var clabels = [L().fullInput, L().tmeShuffled, L().tmeZero, L().sharedRandom, L().sharedFunctional];
      for (var j = 0; j < cond.options.length; j++) {
        var ci = cvals.indexOf(cond.options[j].value);
        if (ci >= 0) cond.options[j].textContent = clabels[ci];
      }
      cond.value = state.probeCondition;
    }
  }

  /* ---------- primary benchmark ---------- */
  function methodValue(m, metric) {
    if (metric === "auprc") return m.auprc;
    if (metric === "delta") return m.delta;
    return m.auroc;
  }
  function filteredMethods() {
    var ms = DATA.methods.slice();
    if (state.filter === "unique") {
      ms = ms.filter(function (m) { return m.key !== "jepa_cell_encoder"; });
    } else if (state.filter === "jepa") {
      ms = ms.filter(function (m) { return m.group === "jepa" && m.key !== "jepa_cell_encoder"; });
    } else if (state.filter === "baseline") {
      ms = ms.filter(function (m) { return m.group === "baseline"; });
    }
    return ms;
  }
  function primaryDomain(metric) {
    return metric === "auprc" ? { min: 0.60, max: 0.80 } : { min: 0.70, max: 0.85 };
  }
  function renderPrimary() {
    var chart = byId("primary-chart");
    if (!chart) return;
    var metric = state.metric;
    var domain = primaryDomain(metric);
    var ms = filteredMethods();
    if (!ms.some(function (m) { return m.key === state.selectedMethod; })) {
      state.selectedMethod = ms.length ? ms[0].key : "selected_jepa";
    }
    var html = "";
    ms.forEach(function (m) {
      var v = methodValue(m, metric);
      var w = Math.max(3, Math.min(100, ((v - domain.min) / (domain.max - domain.min)) * 100));
      var cls = m.key === "selected_jepa" || m.key === "jepa_cell_encoder" || m.key === "random_zcell" ? "jepa" : (m.key === "pca_fair" || m.key === "pca_hist" ? "pca" : "baseline");
      var active = m.key === state.selectedMethod ? " active" : "";
      var sub = m.nSeeds + " seed" + (m.nSeeds > 1 ? "s" : "") + " · " + evLabel(m.evidence);
      html += '<button type="button" class="bar-row ' + cls + active + '" data-method="' + esc(m.key) + '" aria-pressed="' + (m.key === state.selectedMethod ? "true" : "false") + '">' +
        '<span class="bar-label">' + esc(methodShort(m)) + '<small>' + esc(sub) + '</small></span>' +
        '<span class="bar-track"><span class="bar-fill" style="width:' + w.toFixed(2) + '%"></span></span>' +
        '<span class="bar-value">' + fmt(v) + '</span></button>';
    });
    chart.innerHTML = html;
    var a = byId("primary-axis-min"), b = byId("primary-axis-mid"), c = byId("primary-axis-max");
    if (a) { a.textContent = fmt(domain.min, 2); b.textContent = fmt((domain.min + domain.max) / 2, 3); c.textContent = fmt(domain.max, 2); }
    chart.querySelectorAll("[data-method]").forEach(function (btn) {
      btn.addEventListener("click", function () {
        state.selectedMethod = btn.getAttribute("data-method");
        renderPrimary();
      });
    });
    var sel = DATA.methods.filter(function (m) { return m.key === state.selectedMethod; })[0];
    var detail = byId("primary-detail");
    if (sel && detail) {
      var ciTxt = fmt(sel.ciLow) + ", " + fmt(sel.ciHigh);
      var meanTxt = sel.sd ? fmt(sel.auroc) + " ± " + fmt(sel.sd) : fmt(sel.auroc);
      detail.innerHTML = '<h4>' + esc(methodName(sel)) + '</h4>' +
        '<div class="detail-grid">' +
        '<div class="detail-stat"><div class="v">' + meanTxt + '</div><div class="k">AUROC (' + esc(L().meanSd) + ')</div></div>' +
        '<div class="detail-stat"><div class="v">' + fmt(sel.auprc) + '</div><div class="k">AUPRC</div></div>' +
        '<div class="detail-stat"><div class="v">' + signed(sel.delta) + '</div><div class="k">' + esc(L().delta) + ' [' + ciTxt + ']</div></div>' +
        '<div class="detail-stat"><div class="v">' + sel.nSeeds + '</div><div class="k">' + esc(L().seeds) + ' · ' + fmt(sel.params, 0) + ' ' + esc(L().params) + '</div></div>' +
        '</div>' +
        '<p class="detail-note">' + esc(state.lang === "zh" ? sel.noteZh : sel.noteEn) + '</p>' +
        '<div class="detail-meta"><span class="pill ' + (sel.reference ? "ref" : "l0") + '">' + esc(evLabel(sel.evidence)) + '</span>' +
        '<span class="pill warn">' + esc(L().inspected) + '</span>' +
        '<span class="pill l0">p=' + fmt(sel.p, 4) + '</span>' +
        (sel.key === "selected_jepa" ? '<span class="pill coral">0 / 5 seeds positive · ' + esc(L().delta) + '</span>' : '') +
        '</div>';
    }
    renderPrimaryTable();
  }
  function renderPrimaryTable() {
    var table = byId("primary-table");
    if (!table) return;
    var tbody = table.querySelector("tbody");
    var html = "";
    DATA.methods.forEach(function (m) {
      var cls = [];
      if (m.key === state.selectedMethod) cls.push("highlight");
      if (m.key === "pca_fair") cls.push("ref-row");
      var ci = m.reference ? "0 (reference)" : signed(m.delta) + " [" + fmt(m.ciLow) + ", " + fmt(m.ciHigh) + "]";
      var au = m.sd ? fmt(m.auroc) + " ± " + fmt(m.sd) : fmt(m.auroc);
      html += '<tr class="' + cls.join(" ") + '" data-row="' + esc(m.key) + '">' +
        '<td><span class="method-name">' + esc(methodName(m)) + '</span></td>' +
        '<td class="num">' + au + '</td>' +
        '<td class="num">' + fmt(m.auprc) + '</td>' +
        '<td class="num">' + ci + '</td>' +
        '<td class="num">' + m.nSeeds + '</td>' +
        '<td><span class="pill ' + (m.reference ? "ref" : "l0") + '">' + esc(evLabel(m.evidence)) + '</span></td></tr>';
    });
    tbody.innerHTML = html;
    tbody.querySelectorAll("tr").forEach(function (tr) {
      tr.addEventListener("click", function () {
        state.selectedMethod = tr.getAttribute("data-row");
        renderPrimary();
      });
    });
  }

  /* ---------- representation-level ---------- */
  function repValue(r, metric) {
    if (metric === "frozenAuprc") return r.frozenAuprc;
    if (metric === "refitAuroc") return r.refitAuroc;
    return r.frozenAuroc;
  }
  function repDomain(metric) {
    if (metric === "frozenAuprc") return { min: 0.38, max: 0.80 };
    return { min: 0.48, max: 0.85 };
  }
  function renderRepresentations() {
    var chart = byId("rep-chart");
    if (!chart) return;
    var metric = state.repMetric;
    var domain = repDomain(metric);
    var rows = DATA.representationLevel;
    var html = "";
    rows.forEach(function (r) {
      var v = repValue(r, metric);
      var w = Math.max(2, Math.min(100, ((v - domain.min) / (domain.max - domain.min)) * 100));
      var cls = r.group === "pca" ? "pca" : (r.group === "ae" ? "baseline" : "jepa");
      var active = r.id === state.selectedRep ? " active" : "";
      html += '<button type="button" class="bar-row ' + cls + active + '" data-rep="' + esc(r.id) + '" aria-pressed="' + (r.id === state.selectedRep ? "true" : "false") + '">' +
        '<span class="bar-label">' + esc(repName(r)) + '<small>' + r.dim + '-d · effective rank ' + fmt(r.erank, 2) + '</small></span>' +
        '<span class="bar-track"><span class="bar-fill" style="width:' + w.toFixed(2) + '%"></span></span>' +
        '<span class="bar-value">' + fmt(v) + '</span></button>';
    });
    chart.innerHTML = html;
    var a = byId("rep-axis-min"), b = byId("rep-axis-mid"), c = byId("rep-axis-max");
    if (a) { a.textContent = fmt(domain.min, 2); b.textContent = fmt((domain.min + domain.max) / 2, 3); c.textContent = fmt(domain.max, 2); }
    chart.querySelectorAll("[data-rep]").forEach(function (btn) {
      btn.addEventListener("click", function () {
        state.selectedRep = btn.getAttribute("data-rep");
        renderRepresentations();
      });
    });
    var r = rows.filter(function (x) { return x.id === state.selectedRep; })[0] || rows[2];
    var detail = byId("rep-detail");
    if (detail && r) {
      detail.innerHTML = '<h4>' + esc(repName(r)) + '</h4>' +
        '<div class="detail-grid">' +
        '<div class="detail-stat"><div class="v">' + fmt(r.frozenAuroc) + '</div><div class="k">Frozen AUROC</div></div>' +
        '<div class="detail-stat"><div class="v">' + fmt(r.frozenAuprc) + '</div><div class="k">Frozen AUPRC</div></div>' +
        '<div class="detail-stat"><div class="v">' + fmt(r.refitAuroc) + '</div><div class="k">Refit C=1 AUROC</div></div>' +
        '<div class="detail-stat"><div class="v">' + fmt(r.erank, 2) + ' / ' + r.dim + '</div><div class="k">Effective rank</div></div>' +
        '</div>' +
        '<p class="detail-note">' + txt("Validation AUROC: " + fmt(r.valAuroc) + " · dimension " + r.dim + " · seed42/deterministic · full input on the previously inspected test split. ", "验证 AUROC：" + fmt(r.valAuroc) + " · 维度 " + r.dim + " · seed42/确定性 · 先前查看过的测试集完整输入。") + esc(L().refitSecondary) + '</p>';
    }
  }

  /* ---------- external ---------- */
  function renderExternal() {
    var chart = byId("external-chart");
    if (!chart) return;
    var cohorts = DATA.external.filter(function (c) { return state.cohort === "all" || c.cohort === state.cohort; });
    var domain = { min: 0.65, max: 0.90 };
    var html = "";
    cohorts.forEach(function (c) {
      var items = [
        { label: c.cohort + " · " + L().externalPCA + " (" + L().externalFrozen + ")", v: c.pcaFrozen, cls: "pca" },
        { label: c.cohort + " · " + L().externalPCA + " (" + L().externalRefit + ")", v: c.pcaRefit, cls: "pca" },
        { label: c.cohort + " · " + L().externalJEPA + " (" + L().externalFrozen + ")", v: c.jepaFrozen, cls: "jepa" },
        { label: c.cohort + " · " + L().externalJEPA + " (" + L().externalRefit + ")", v: c.jepaRefit, cls: "jepa" }
      ];
      items.forEach(function (it) {
        var w = Math.max(2, Math.min(100, ((it.v - domain.min) / (domain.max - domain.min)) * 100));
        html += '<div class="bar-row ' + it.cls + '" style="cursor:default">' +
          '<span class="bar-label">' + esc(it.label) + '</span>' +
          '<span class="bar-track"><span class="bar-fill" style="width:' + w.toFixed(2) + '%"></span></span>' +
          '<span class="bar-value">' + fmt(it.v) + '</span></div>';
      });
    });
    chart.innerHTML = html;
    var summary = byId("external-summary");
    if (summary) {
      var cards = "";
      cohorts.forEach(function (c) {
        var dF = c.pcaFrozen - c.jepaFrozen;
        var dR = c.pcaRefit - c.jepaRefit;
        cards += '<div class="card">' +
          '<h3>' + esc(c.cohort) + ' <span class="muted small">· ' + esc(state.lang === "zh" ? c.diseaseZh : c.diseaseEn) + '</span></h3>' +
          '<p class="small muted">' + esc(L().externalCells) + ': ' + c.cells.toLocaleString() + ' · ' + esc(L().externalGroups) + ': ' + c.groups + '</p>' +
          '<div class="detail-grid">' +
          '<div class="detail-stat"><div class="v">' + fmt(c.pcaFrozen) + '</div><div class="k">PCA · frozen</div></div>' +
          '<div class="detail-stat"><div class="v">' + fmt(c.jepaFrozen) + '</div><div class="k">JEPA · frozen</div></div>' +
          '<div class="detail-stat"><div class="v">' + signed(dF) + '</div><div class="k">' + esc(L().externalGap) + ' (frozen)</div></div>' +
          '<div class="detail-stat"><div class="v">' + signed(dR) + '</div><div class="k">' + esc(L().externalGap) + ' (refit)</div></div>' +
          '</div>' +
          '<div class="detail-meta"><span class="pill warn">' + esc(L().inspected) + '</span><span class="pill l0">L0</span></div></div>';
      });
      summary.innerHTML = '<div class="callout warn" style="grid-column:1/-1"><p><strong>' + esc(L().externalTitle) + '.</strong> ' + esc(L().externalCaveat) + '</p></div>' + cards;
    }
  }

  /* ---------- five seeds ---------- */
  function renderSeeds() {
    var chart = byId("seed-chart");
    if (!chart) return;
    var vals = DATA.seeds.map(function (s) { return s.value; });
    var mean = vals.reduce(function (a, b) { return a + b; }, 0) / vals.length;
    var sd = Math.sqrt(vals.reduce(function (a, b) { return a + (b - mean) * (b - mean); }, 0) / (vals.length - 1));
    var fair = DATA.meta.fairPcaAuroc;
    var yMin = 0.800, yMax = 0.835;
    var W = 520, H = 220, padL = 46, padR = 16, padT = 18, padB = 36;
    function x(i) { return padL + (i + 0.5) * ((W - padL - padR) / DATA.seeds.length); }
    function y(v) { return padT + (1 - (v - yMin) / (yMax - yMin)) * (H - padT - padB); }
    var svg = '<svg class="seed-svg" viewBox="0 0 ' + W + ' ' + H + '" role="img" aria-label="Selected JEPA per-seed AUROC versus fair PCA">';
    // grid and y ticks
    [0.80, 0.81, 0.82, 0.83].forEach(function (t) {
      var yy = y(t);
      svg += '<line x1="' + padL + '" y1="' + yy.toFixed(1) + '" x2="' + (W - padR) + '" y2="' + yy.toFixed(1) + '" stroke="#dce8ee" stroke-width="1"/>';
      svg += '<text x="' + (padL - 7) + '" y="' + (yy + 3).toFixed(1) + '" text-anchor="end" font-size="9.5" fill="#5b7180">' + t.toFixed(2) + '</text>';
    });
    // SD band
    var yHi = y(mean + sd), yLo = y(mean - sd);
    svg += '<rect x="' + padL + '" y="' + yHi.toFixed(1) + '" width="' + (W - padL - padR) + '" height="' + Math.max(1, yLo - yHi).toFixed(1) + '" fill="#9fb3bf" opacity="0.18"/>';
    // mean line
    svg += '<line x1="' + padL + '" y1="' + y(mean).toFixed(1) + '" x2="' + (W - padR) + '" y2="' + y(mean).toFixed(1) + '" stroke="#d17f0a" stroke-width="1.8" stroke-dasharray="5 4"/>';
    svg += '<text x="' + (W - padR) + '" y="' + (y(mean) - 5).toFixed(1) + '" text-anchor="end" font-size="9" fill="#a35f05">' + txt("JEPA mean ", "JEPA 均值 ") + fmt(mean) + '</text>';
    // fair PCA line
    svg += '<line x1="' + padL + '" y1="' + y(fair).toFixed(1) + '" x2="' + (W - padR) + '" y2="' + y(fair).toFixed(1) + '" stroke="#0b3c5d" stroke-width="1.8"/>';
    svg += '<text x="' + padL + '" y="' + (y(fair) - 5).toFixed(1) + '" font-size="9" fill="#0b3c5d">' + txt("Fair PCA ", "公平 PCA ") + fmt(fair) + '</text>';
    // points
    DATA.seeds.forEach(function (s, i) {
      var cx = x(i), cy = y(s.value);
      svg += '<line x1="' + cx.toFixed(1) + '" y1="' + cy.toFixed(1) + '" x2="' + cx.toFixed(1) + '" y2="' + (H - padB).toFixed(1) + '" stroke="#e3edf1" stroke-width="1"/>';
      svg += '<circle cx="' + cx.toFixed(1) + '" cy="' + cy.toFixed(1) + '" r="5.5" fill="#d17f0a" stroke="#fff" stroke-width="1.4"><title>Seed ' + esc(s.seed) + ': ' + fmt(s.value) + '</title></circle>';
      svg += '<text x="' + cx.toFixed(1) + '" y="' + (cy - 11).toFixed(1) + '" text-anchor="middle" font-size="9.5" font-weight="700" fill="#8a5205">' + fmt(s.value) + '</text>';
      svg += '<text x="' + cx.toFixed(1) + '" y="' + (H - 12) + '" text-anchor="middle" font-size="10" fill="#36515f">seed ' + esc(s.seed) + '</text>';
    });
    svg += '</svg>';
    chart.innerHTML = svg;
    var tbody = byId("seed-table-body");
    if (tbody) {
      var rows = "";
      DATA.seeds.forEach(function (s) {
        rows += '<tr><td>seed ' + esc(s.seed) + '</td><td class="num">' + fmt(s.value) + '</td><td class="num">' + signed(s.value - DATA.meta.selectedJepaAuroc) + '</td></tr>';
      });
      tbody.innerHTML = rows;
    }
  }

  /* ---------- probes ---------- */
  function findProbe(readout, condition) {
    return DATA.probes.filter(function (p) { return p.readout === readout && p.condition === condition; })[0];
  }
  function renderProbes() {
    var chart = byId("probe-chart");
    var detail = byId("probe-detail");
    var note = byId("probe-note");
    if (!chart) return;
    var cur = findProbe(state.probeReadout, state.probeCondition);
    var full = findProbe(state.probeReadout, "full_input");
    if (!cur) return;
    var condLabel = state.probeCondition === "full_input" ? L().fullInput : state.probeCondition === "tme_shuffled" ? L().tmeShuffled : state.probeCondition === "tme_zero" ? L().tmeZero : state.probeCondition === "shared_random_mask50" ? L().sharedRandom : L().sharedFunctional;
    var readoutLabel = state.probeReadout === "z" ? "Predictor z" : "Cell z_cell";
    var domain = { min: 0.65, max: 0.85 };
    var items = [
      { label: L().frozenProbe, v: cur.frozen, cls: "" },
      { label: L().refitC1, v: cur.refitC1, cls: " refit" },
      { label: L().refitSelected, v: cur.refitSelected, cls: " refit-sel" }
    ];
    var lines = "";
    items.forEach(function (it) {
      var w = Math.max(2, Math.min(100, ((it.v - domain.min) / (domain.max - domain.min)) * 100));
      lines += '<div class="probe-line"><span class="pl">' + esc(it.label) + '</span>' +
        '<span class="probe-track"><span class="probe-fill' + it.cls + '" style="width:' + w.toFixed(2) + '%"></span></span>' +
        '<span class="pv">' + fmt(it.v) + '</span></div>';
    });
    chart.innerHTML = '<div class="probe-group"><div class="p-title"><span>' + esc(readoutLabel) + ' · ' + esc(condLabel) + '</span><span class="muted small">frozen vs refit</span></div>' + lines + '</div>';
    if (detail) {
      detail.innerHTML = '<h4>' + esc(readoutLabel) + ' · ' + esc(condLabel) + '</h4>' +
        '<div class="detail-grid">' +
        '<div class="detail-stat"><div class="v">' + fmt(cur.frozen) + '</div><div class="k">' + esc(L().frozenProbe) + '</div></div>' +
        '<div class="detail-stat"><div class="v">' + fmt(cur.refitC1) + '</div><div class="k">' + esc(L().refitC1) + '</div></div>' +
        '<div class="detail-stat"><div class="v">' + fmt(cur.refitSelected) + '</div><div class="k">' + esc(L().refitSelected) + '</div></div>' +
        '<div class="detail-stat"><div class="v">' + signed(cur.frozen - full.frozen) + '</div><div class="k">' + esc(L().frozenDelta) + '</div></div>' +
        '</div>' +
        '<p class="detail-note">' + esc(state.lang === "zh" ? "当前读出：seed42 functional+TME JEPA；测试集完整输入参照冻结 AUROC 为 " + fmt(full.frozen) + "。重拟合探针是次要/直推式协议，可吸收条件相关变化。" : "Current seed42 functional+TME JEPA readout; full-input frozen AUROC is " + fmt(full.frozen) + ". Refit probes are secondary/transductive protocols that can absorb condition-specific changes.") + '</p>';
    }
    var noteText = "";
    if (state.probeCondition === "full_input") noteText = L().probesFull;
    else if (state.probeCondition === "tme_zero") noteText = state.probeReadout === "z" ? L().probesZeroZ : L().probesZeroZcell;
    else if (state.probeCondition === "tme_shuffled") noteText = state.probeReadout === "z" ? L().probesShuffleZ : L().probesShuffleZcell;
    else noteText = L().probesMask;
    if (note) note.textContent = noteText;
  }

  /* ---------- geometry + capacity ---------- */
  function geoValue(g, metric) {
    if (metric === "top10") return g.top10;
    if (metric === "cosine") return g.cosine;
    if (metric === "corr") return g.corr;
    return g.erank;
  }
  function geoDomain(metric) {
    if (metric === "erank") return { max: 230, label: "effective rank" };
    if (metric === "top10") return { max: 1, label: "top-10 energy" };
    if (metric === "cosine") return { max: 1, label: "mean pairwise cosine" };
    return { max: 0.5, label: "mean |r|" };
  }
  function renderGeometry() {
    var chart = byId("geo-chart");
    if (!chart) return;
    var metric = state.geoMetric;
    var domain = geoDomain(metric);
    var html = "";
    DATA.geometry.forEach(function (g) {
      var v = geoValue(g, metric);
      var w = (v === null || v === undefined) ? 0 : Math.max(2, Math.min(100, (v / domain.max) * 100));
      var cls = g.group === "pca" ? "pca" : (g.group === "ae" ? "ae" : "");
      var valTxt = (v === null || v === undefined) ? "n/a" : fmt(v, metric === "erank" ? 2 : 3);
      html += '<div class="geo-row ' + cls + '">' +
        '<span class="geo-label">' + esc(geoName(g)) + '<small>' + g.dim + '-d</small></span>' +
        '<span class="geo-track"><span class="geo-fill" style="width:' + w.toFixed(2) + '%"></span></span>' +
        '<span class="geo-value">' + valTxt + '</span></div>';
    });
    chart.innerHTML = html;
    var detail = byId("geo-detail");
    if (detail) {
      var msg = metric === "erank" ? L().geoErankNote : metric === "top10" ? L().geoTop10Note : metric === "cosine" ? L().geoCosNote : L().geoCorrNote;
      detail.textContent = msg;
    }
  }
  function renderCapacityControls() {
    var box = byId("capacity-controls");
    if (!box) return;
    var html = "";
    DATA.capacity.controls.forEach(function (c) {
      var label = state.lang === "zh" ? c.labelZh : c.labelEn;
      html += '<div class="cap-row"><span>' + esc(label) + '<span class="ci">AUROC ' + fmt(c.auroc) + ' · Δ ' + signed(c.delta) + ' [' + fmt(c.ci[0]) + ', ' + fmt(c.ci[1]) + ']</span></span>' +
        '<span class="val">' + fmt(c.auroc) + '</span></div>';
    });
    box.innerHTML = html;
  }

  /* ---------- tabs and events ---------- */
  function activateTab(name) {
    document.querySelectorAll(".tab-btn").forEach(function (btn) {
      var on = btn.getAttribute("data-tab") === name;
      btn.setAttribute("aria-selected", on ? "true" : "false");
      btn.setAttribute("tabindex", on ? "0" : "-1");
    });
    document.querySelectorAll(".tab-panel").forEach(function (panel) {
      var on = panel.id === "panel-" + name;
      panel.hidden = !on;
    });
    if (name === "primary") renderPrimary();
    if (name === "representations") renderRepresentations();
    if (name === "external") renderExternal();
    if (name === "seeds") renderSeeds();
    if (name === "probes") renderProbes();
  }
  function wireEvents() {
    var be = byId("lang-en"), bz = byId("lang-zh");
    if (be) be.addEventListener("click", function () { setLang("en"); });
    if (bz) bz.addEventListener("click", function () { setLang("zh"); });

    document.querySelectorAll(".tab-btn").forEach(function (btn) {
      btn.addEventListener("click", function () { activateTab(btn.getAttribute("data-tab")); });
      btn.addEventListener("keydown", function (e) {
        if (e.key !== "ArrowRight" && e.key !== "ArrowLeft") return;
        var tabs = Array.prototype.slice.call(document.querySelectorAll(".tab-btn"));
        var i = tabs.indexOf(btn);
        var next = tabs[(i + (e.key === "ArrowRight" ? 1 : tabs.length - 1)) % tabs.length];
        activateTab(next.getAttribute("data-tab"));
        next.focus();
        e.preventDefault();
      });
    });

    var metricBtns = document.querySelectorAll("[data-metric]");
    metricBtns.forEach(function (btn) {
      btn.addEventListener("click", function () {
        state.metric = btn.getAttribute("data-metric");
        metricBtns.forEach(function (b) { b.setAttribute("aria-pressed", b === btn ? "true" : "false"); });
        renderPrimary();
      });
    });
    var filter = byId("method-filter");
    if (filter) filter.addEventListener("change", function () { state.filter = filter.value; renderPrimary(); });

    var repBtns = document.querySelectorAll("[data-repmetric]");
    repBtns.forEach(function (btn) {
      btn.addEventListener("click", function () {
        state.repMetric = btn.getAttribute("data-repmetric");
        repBtns.forEach(function (b) { b.setAttribute("aria-pressed", b === btn ? "true" : "false"); });
        renderRepresentations();
      });
    });

    var cohortBtns = document.querySelectorAll("[data-cohort]");
    cohortBtns.forEach(function (btn) {
      btn.addEventListener("click", function () {
        state.cohort = btn.getAttribute("data-cohort");
        cohortBtns.forEach(function (b) { b.setAttribute("aria-pressed", b === btn ? "true" : "false"); });
        renderExternal();
      });
    });

    var probeReadBtns = document.querySelectorAll("[data-probe-readout]");
    probeReadBtns.forEach(function (btn) {
      btn.addEventListener("click", function () {
        state.probeReadout = btn.getAttribute("data-probe-readout");
        probeReadBtns.forEach(function (b) { b.setAttribute("aria-pressed", b === btn ? "true" : "false"); });
        renderProbes();
      });
    });
    var cond = byId("probe-condition");
    if (cond) cond.addEventListener("change", function () { state.probeCondition = cond.value; renderProbes(); });

    var geoBtns = document.querySelectorAll("[data-geo]");
    geoBtns.forEach(function (btn) {
      btn.addEventListener("click", function () {
        state.geoMetric = btn.getAttribute("data-geo");
        geoBtns.forEach(function (b) { b.setAttribute("aria-pressed", b === btn ? "true" : "false"); });
        renderGeometry();
      });
    });

    var gotoProbes = byId("goto-probes");
    if (gotoProbes) gotoProbes.addEventListener("click", function () {
      activateTab("probes");
      var sec = byId("results");
      if (sec) sec.scrollIntoView({ behavior: "smooth", block: "start" });
      var tab = byId("tab-probes");
      if (tab) tab.focus();
    });

    var copyBtn = byId("copy-commands");
    if (copyBtn) copyBtn.addEventListener("click", function () {
      var code = byId("quick-commands");
      var status = byId("copy-status");
      if (!code) return;
      var text = code.textContent;
      function done(ok) { if (status) status.textContent = ok ? L().copied : L().copyFallback; }
      if (navigator.clipboard && navigator.clipboard.writeText) {
        navigator.clipboard.writeText(text).then(function () { done(true); }).catch(function () { done(false); });
      } else { done(false); }
    });
  }

  function renderAll() {
    renderPrimary();
    renderCapacityControls();
    renderGeometry();
    renderProbes();
    renderSeeds();
    renderRepresentations();
    renderExternal();
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", function () { wireEvents(); setLang("en"); });
  } else {
    wireEvents();
    setLang("en");
  }
})();
