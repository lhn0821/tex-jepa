"""Evaluation helpers: group-level uncertainty, probes, and representation diagnostics."""

from .probes import (
    DEFAULT_C_GRID,
    evaluate_frozen_probe,
    evaluate_refit_probe,
    fit_logistic,
    frozen_probe_predict,
    refit_group_oof_probe,
    select_c_on_validation,
)
from .representation import (
    correlation_metrics,
    cosine_uniformity_metrics,
    linear_cka,
    spectrum_metrics,
    summarize_representation,
    variance_metrics,
)
from .statistics import (
    bh_fdr,
    bootstrap_metric_ci,
    paired_bootstrap_diff,
    summarize_seeds,
)

__all__ = [
    "DEFAULT_C_GRID",
    "bh_fdr",
    "bootstrap_metric_ci",
    "correlation_metrics",
    "cosine_uniformity_metrics",
    "evaluate_frozen_probe",
    "evaluate_refit_probe",
    "fit_logistic",
    "frozen_probe_predict",
    "linear_cka",
    "paired_bootstrap_diff",
    "refit_group_oof_probe",
    "select_c_on_validation",
    "spectrum_metrics",
    "summarize_representation",
    "summarize_seeds",
    "variance_metrics",
]
