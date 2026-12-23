"""
Módulo evaluation.
"""

from .diagnostics import (
    audit_radiomics_table_diagnostics,
    detect_volume_columns,
    evaluate_calibration_cost_summary,
    evaluate_volume_baseline_and_confounding,
    run_label_permutation_audit,
)
from .metrics import (
    ConcatenatedOOFAggregator,
    FoldAwareOOFAggregator,
    SecondaryCalibrationOOFAggregator,
    compute_brier_skill_score,
    compute_calibration_intercept_and_slope,
    compute_expected_calibration_error,
    compute_fold_aware_oof_metrics,
    compute_fold_aware_ranking_metrics,
    compute_metrics,
    compute_oof_bootstrap_cis,
    compute_paired_oof_bootstrap_delta,
    compute_stratos_ridge_calibration_slope,
    expected_random_average_precision,
    require_identical_baseline_digests,
)
from .tost import perform_tost_equivalence

__all__ = [
    "audit_radiomics_table_diagnostics",
    "detect_volume_columns",
    "evaluate_calibration_cost_summary",
    "evaluate_volume_baseline_and_confounding",
    "run_label_permutation_audit",
    "compute_metrics",
    "compute_fold_aware_ranking_metrics",
    "compute_fold_aware_oof_metrics",
    "compute_brier_skill_score",
    "compute_calibration_intercept_and_slope",
    "compute_stratos_ridge_calibration_slope",
    "compute_expected_calibration_error",
    "compute_oof_bootstrap_cis",
    "compute_paired_oof_bootstrap_delta",
    "expected_random_average_precision",
    "ConcatenatedOOFAggregator",
    "FoldAwareOOFAggregator",
    "SecondaryCalibrationOOFAggregator",
    "require_identical_baseline_digests",
    "perform_tost_equivalence",
]
