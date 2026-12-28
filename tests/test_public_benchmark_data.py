"""Traceability and integrity tests for public aggregate benchmark tables."""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "benchmarks" / "results"

EXPECTED_CSVS = {
    "capacity_control_pairs.csv",
    "capacity_control_summary.csv",
    "cohort_independence.csv",
    "evidence_levels.csv",
    "external_validation.csv",
    "inference_cost_cpu.csv",
    "inference_cost_gpu.csv",
    "masking_robustness.csv",
    "model_capacity_audit.csv",
    "model_comparison.csv",
    "model_selection_audit.csv",
    "paired_comparisons.csv",
    "probe_protocol_comparison.csv",
    "rc3_reproduction.csv",
    "representation_cka_matrix.csv",
    "representation_level_benchmark.csv",
    "representation_metrics.csv",
    "supervised_mlp_reference.csv",
    "training_dynamics.csv",
}


def test_all_expected_public_tables_exist_and_parse():
    actual = {p.name for p in RESULTS.glob("*.csv")}
    assert EXPECTED_CSVS <= actual, f"missing aggregate tables: {sorted(EXPECTED_CSVS - actual)}"
    for name in sorted(EXPECTED_CSVS):
        df = pd.read_csv(RESULTS / name)
        assert len(df) > 0, f"{name} is empty"
        assert len(df.columns) >= 2, f"{name} has too few columns"


def test_primary_model_comparison_values_are_traceable():
    m = pd.read_csv(RESULTS / "model_comparison.csv").set_index("method_key")
    assert len(m) == 10
    fair = m.loc["pca_fair"]
    assert fair["rc4_auroc_mean"] == pytest.approx(0.830948, abs=1e-6)
    assert fair["auprc_mean"] == pytest.approx(0.769573, abs=1e-6)
    assert fair["n_seeds"] == 1
    sel = m.loc["selected_jepa"]
    assert sel["n_seeds"] == 5
    assert sel["rc4_auroc_mean"] == pytest.approx(0.810851, abs=1e-6)
    assert sel["rc4_auroc_sd"] == pytest.approx(0.003745, abs=1e-6)
    assert sel["auprc_mean"] == pytest.approx(0.731715, abs=1e-6)
    assert sel["delta_vs_fair_pca"] == pytest.approx(-0.020097, abs=1e-6)
    assert sel["ci_low"] == pytest.approx(-0.045313, abs=1e-6)
    assert sel["ci_high"] == pytest.approx(-0.015727, abs=1e-6)
    assert sel["p_boot"] == pytest.approx(0.001998, abs=1e-6)
    assert "L0" in sel["evidence_level"]
    seeds = dict(part.split("=") for part in str(sel["auroc_per_seed_values"]).split(";"))
    assert set(seeds) == {"s42", "s1", "s2", "s3", "s4"}
    assert float(seeds["s42"]) == pytest.approx(0.809402, abs=1e-6)
    assert float(seeds["s1"]) == pytest.approx(0.811228, abs=1e-6)
    assert float(seeds["s2"]) == pytest.approx(0.806888, abs=1e-6)
    assert float(seeds["s3"]) == pytest.approx(0.816938, abs=1e-6)
    assert float(seeds["s4"]) == pytest.approx(0.809800, abs=1e-6)
    # Baselines retained and not hidden
    assert m.loc["pca_hist", "rc4_auroc_mean"] == pytest.approx(0.813106, abs=1e-6)
    assert m.loc["autoencoder", "rc4_auroc_mean"] == pytest.approx(0.822947, abs=1e-6)
    assert m.loc["mlp", "rc4_auroc_mean"] == pytest.approx(0.800464, abs=1e-6)
    assert m.loc["noTME_zcell", "rc4_auroc_mean"] == pytest.approx(0.774299, abs=1e-6)
    assert m.loc["func_zcell", "rc4_auroc_mean"] == pytest.approx(0.792320, abs=1e-6)
    assert m.loc["func_z", "rc4_auroc_mean"] == pytest.approx(0.787683, abs=1e-6)
    assert m.loc["random_zcell", "rc4_auroc_mean"] == pytest.approx(0.810851, abs=1e-6)


def test_geometry_capacity_and_evidence_tables_agree_on_main_claims():
    rm = pd.read_csv(RESULTS / "representation_metrics.csv").set_index(["model_id", "readout"])
    assert rm.loc[("pca512", "pca_scores"), "effective_rank"] == pytest.approx(219.143685, abs=1e-4)
    assert rm.loc[("pca50", "pca_scores"), "effective_rank"] == pytest.approx(13.335879, abs=1e-4)
    assert rm.loc[("rc3_tme_s42", "z"), "effective_rank"] == pytest.approx(4.863480, abs=1e-4)
    assert rm.loc[("rc3_tme_s42", "z_cell"), "effective_rank"] == pytest.approx(5.227468, abs=1e-4)
    assert rm.loc[("rc3_tme_s42", "z"), "top10_energy_ratio"] == pytest.approx(0.994978, abs=1e-6)
    assert rm.loc[("rc3_random_s42", "z_cell"), "effective_rank"] == pytest.approx(5.224831, abs=1e-4)
    lvl = pd.read_csv(RESULTS / "representation_level_benchmark.csv").set_index(["model_id", "readout"])
    assert lvl.loc[("pca_fair", "pca_fair"), "test_frozen_auroc"] == pytest.approx(0.830948, abs=1e-6)
    assert lvl.loc[("ae_seed42", "ae_latent"), "test_frozen_auroc"] == pytest.approx(0.822947, abs=1e-6)
    assert lvl.loc[("rc3_random_s42", "z_cell"), "test_frozen_auroc"] == pytest.approx(0.809402, abs=1e-6)
    cap = pd.read_csv(RESULTS / "model_capacity_audit.csv").set_index("model_id")
    assert cap.loc["rc3_tme_s42", "total_params"] == 6884010
    assert cap.loc["rc3_tme_s42", "trainable_params_online"] == 4742812
    assert cap.loc["rc3_tme_s42", "tme_encoder_params"] == 1878542
    assert cap.loc["rc3_tme_s42", "predictor_input_dim"] == 256
    assert cap.loc["rc3_noTME_s42", "total_params"] == 4939676
    assert cap.loc["rc3_noTME_s42", "predictor_input_dim"] == 128
    ev = pd.read_csv(RESULTS / "evidence_levels.csv")
    primary = ev[ev["comparison_id"] == "selected_JEPA_vs_fair_PCA_full_input_frozen_train_fit_probe_mean5"].iloc[0]
    assert primary["positive_seeds"] == 0
    assert primary["max_achievable_level"] == 3
    assert primary["independent_confirmatory"] == False or str(primary["independent_confirmatory"]).lower() == "false"  # noqa: E712
    pairs = pd.read_csv(RESULTS / "paired_comparisons.csv")
    primary_pair = pairs[(pairs["comparison_family"] == "primary")
                         & (pairs["metric"] == "auroc")
                         & (pairs["condition"] == "full_input")
                         & (pairs["protocol"] == "frozen_train_fit_probe")]
    assert len(primary_pair) >= 1
    assert primary_pair["observed_diff"].mean() < 0


def test_external_probe_masking_and_cost_tables_present_real_values():
    ext = pd.read_csv(RESULTS / "external_validation.csv")
    frozen = ext[ext["protocol"] == "cross_cohort_frozen_probe_train_fit"]
    pca = frozen[frozen["family"] == "PCA_fair"].set_index("cohort")["auroc"].to_dict()
    assert pca["gse115978"] == pytest.approx(0.882171, abs=1e-5)
    assert pca["gse253352"] == pytest.approx(0.811441, abs=1e-5)
    jepa = frozen[frozen["family"] == "random_tme"].groupby("cohort")["auroc"].mean()
    assert jepa["gse115978"] == pytest.approx(0.757725, abs=1e-4)
    assert jepa["gse253352"] == pytest.approx(0.707470, abs=1e-4)
    assert (pca["gse115978"] > jepa["gse115978"]) and (pca["gse253352"] > jepa["gse253352"])
    probe = pd.read_csv(RESULTS / "probe_protocol_comparison.csv")
    z = probe[(probe["readout"] == "z") & (probe["model_id"] == "rc3_tme_s42")]
    full = z[z["condition"] == "full_input"].set_index("protocol")["auroc"]
    zero = z[z["condition"] == "tme_zero_full_input"].set_index("protocol")["auroc"]
    assert full["frozen_train_fit_probe"] - zero["frozen_train_fit_probe"] > 0.05
    assert abs(full["refit_group_oof_Cselected"] - zero["refit_group_oof_Cselected"]) < 0.01
    mask = pd.read_csv(RESULTS / "masking_robustness.csv")
    full_mask = mask[mask["condition"] == "full_input"]
    masked = mask[mask["condition"] != "full_input"]
    assert len(full_mask) > 0 and len(masked) > 0
    assert full_mask["visible_fraction_mean"].between(0.999, 1.001).all()
    assert masked["visible_fraction_mean"].between(0.35, 0.6).all()
    cpu = pd.read_csv(RESULTS / "inference_cost_cpu.csv")
    gpu = pd.read_csv(RESULTS / "inference_cost_gpu.csv")
    assert len(cpu) > 0 and len(gpu) > 0
    for cost in (cpu, gpu):
        jepa_rows = cost[cost["model_id"].astype(str).str.contains("rc3|rc4")]
        pca_rows = cost[cost["model_id"].astype(str).str.contains("pca", case=False)]
        assert len(jepa_rows) > 0 and (jepa_rows["params_total"] > 0).all()
        assert len(pca_rows) > 0 and (pca_rows["params_total"] == 0).all()


def test_public_tables_contain_no_private_paths_or_chinese_internal_notes():
    forbidden_substrings = ["/data/users", "/Users/", "srv01", "ssh://", "git@", "password"]
    forbidden_tokens = ["patient_id", "clone_id"]
    for p in sorted(RESULTS.glob("*.csv")):
        text = p.read_text(encoding="utf-8")
        for needle in forbidden_substrings:
            assert needle.lower() not in text.lower(), f"{needle!r} found in {p.name}"
        for token in forbidden_tokens:
            assert not re.search(rf"\b{token}\b", text, flags=re.I), f"{token!r} found in {p.name}"
        assert not any("\u4e00" <= ch <= "\u9fff" for ch in text), f"CJK text found in {p.name}"
