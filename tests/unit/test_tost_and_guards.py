"""
Pruebas unitarias para validar las protecciones metodológicas críticas de radiomics_resampling:
1. Pruebas TOST e intervalos de equivalencia.
2. Prohibición de Isotonic con n_pos < 30.
3. Cero tolerancia al fallback silencioso (No Silent ROS Fallback).
4. Agregación OOF concatenada para AUPRC.
"""

import pytest
import numpy as np
from radiomics_resampling.evaluation import (
    ConcatenatedOOFAggregator,
    perform_tost_equivalence,
    require_identical_baseline_digests,
)
from radiomics_resampling.calibration import PostScoreCalibrator
from radiomics_resampling.samplers import ResamplingEngine
from radiomics_resampling.models import ClassifierFactory
from radiomics_resampling.utils import GeometricResamplingError, IsotonicForbiddenError
from sklearn.model_selection import StratifiedKFold

def test_tost_equivalence_pass_and_fail():
    # 1. Caso claramente equivalente: deltas muy cercanos a 0 con poca varianza
    deltas_eq = [0.001, -0.001, 0.002, 0.000, -0.002]
    res_eq = perform_tost_equivalence(deltas_eq, margin=0.01, alpha=0.05)
    assert res_eq["is_equivalent"] is True
    assert res_eq["ci_lower"] >= -0.01 and res_eq["ci_upper"] <= 0.01

    # 2. Caso no equivalente: delta medio supera el margen de 0.01
    deltas_neq = [0.03, 0.04, 0.035, 0.032, 0.038]
    res_neq = perform_tost_equivalence(deltas_neq, margin=0.01, alpha=0.05)
    assert res_neq["is_equivalent"] is False
    assert res_neq["mean_delta"] > 0.01


@pytest.mark.parametrize(
    "deltas, margin, alpha",
    [
        ([0.0, np.nan], 0.01, 0.05),
        ([0.0, np.inf], 0.01, 0.05),
        ([0.0, 0.0], 0.0, 0.05),
        ([0.0, 0.0], 0.01, 0.5),
        ([0.0], 0.01, 0.05),
    ],
)
def test_tost_rejects_invalid_input(deltas, margin, alpha):
    with pytest.raises(ValueError):
        perform_tost_equivalence(deltas, margin=margin, alpha=alpha)


def test_tost_zero_variance_boundary_is_not_equivalent():
    result = perform_tost_equivalence([0.01, 0.01], margin=0.01, alpha=0.05)
    assert result["is_equivalent"] is False
    assert result["p_value_tost"] == 1.0


def test_isotonic_forbidden_guard():
    # Probar que si el pliegue tiene menos de 30 positivos, PostScoreCalibrator con ISOTONIC lanza IsotonicForbiddenError
    scores = np.random.randn(50)
    y = np.zeros(50, dtype=int)
    y[:15] = 1  # n_pos = 15 (< 30)

    cal = PostScoreCalibrator(method="ISOTONIC")
    splits = list(StratifiedKFold(3, shuffle=True, random_state=1).split(scores, y))
    with pytest.raises(IsotonicForbiddenError):
        cal.fit_scores(scores, y, splits)


def test_isotonic_guard_uses_actual_calibration_subset():
    rng = np.random.default_rng(7)
    scores = rng.normal(size=62)
    y = np.array([1] * 31 + [0] * 31)

    cal = PostScoreCalibrator(method="ISOTONIC", cv_splits=3)
    splits = list(StratifiedKFold(3, shuffle=True, random_state=1).split(scores, y))
    with pytest.raises(IsotonicForbiddenError):
        cal.fit_scores(scores, y, splits)


def test_no_silent_ros_fallback():
    # Probar que si un remuestreador geométrico (SMOTE) falla por condiciones degeneradas (ej. n_minority <= 1 o 1 vecino),
    # lanza GeometricResamplingError en vez de camuflarse o devolver un resampled falso.
    X = np.random.randn(20, 5)
    y = np.zeros(20, dtype=int)
    y[0] = 1  # n_minority = 1 (imposible para SMOTE)

    engine = ResamplingEngine(method="SMOTE", k_neighbors_default=5)
    with pytest.raises(GeometricResamplingError):
        engine.fit_resample(X, y)
    assert engine.last_hpc_metrics["status"] == "FAILED_GEOMETRIC_UNSUITABLE"


def test_rus_does_not_apply_geometric_neighbor_guard():
    X = np.random.default_rng(3).normal(size=(20, 5))
    y = np.zeros(20, dtype=int)
    y[0] = 1

    _, y_resampled, metrics = ResamplingEngine(method="RUS").fit_resample(X, y)
    assert np.bincount(y_resampled).tolist() == [1, 1]
    assert metrics["status"] == "SUCCESS"


def test_ros_is_an_explicit_resampler_not_a_geometric_fallback():
    X = np.random.default_rng(7).normal(size=(20, 5))
    y = np.zeros(20, dtype=int)
    y[0] = 1

    with pytest.raises(ValueError, match="allow_explicit_ros"):
        ResamplingEngine(method="ROS")

    _, y_resampled, metrics = ResamplingEngine(
        method="ROS", allow_explicit_ros=True
    ).fit_resample(X, y)

    assert np.bincount(y_resampled).tolist() == [19, 19]
    assert metrics["status"] == "SUCCESS"
    assert metrics["k_neighbors_used"] is None
    assert metrics["sampler_requested_explicitly"] is True


def test_xgb_class_weight_is_blocked_until_fold_local_weighting_exists():
    with pytest.raises(NotImplementedError, match="scale_pos_weight"):
        ClassifierFactory.get_classifier("XGB", class_weight_mode=True)


def test_concatenated_oof_aggregator():
    agg = ConcatenatedOOFAggregator(n_repeats=1, n_samples=20)
    # Simular 2 pliegues que completan el dataset N=20
    idx_f1 = np.arange(0, 10)
    idx_f2 = np.arange(10, 20)
    y_f1 = np.array([1, 0, 1, 0, 0, 0, 0, 0, 0, 0])
    y_f2 = np.array([0, 1, 0, 0, 0, 0, 0, 0, 0, 0])

    scores_e1_f1 = np.linspace(0.1, 0.9, 10)
    scores_e1_f2 = np.linspace(0.2, 0.8, 10)

    scores_e2_f1 = np.linspace(0.15, 0.95, 10)
    scores_e2_f2 = np.linspace(0.25, 0.85, 10)

    agg.add_fold_prediction("E1", 0, idx_f1, y_f1, scores_e1_f1, outer_fold=0)
    agg.add_fold_prediction("E1", 0, idx_f2, y_f2, scores_e1_f2, outer_fold=1)

    agg.add_fold_prediction("E2", 0, idx_f1, y_f1, scores_e2_f1, outer_fold=0)
    agg.add_fold_prediction("E2", 0, idx_f2, y_f2, scores_e2_f2, outer_fold=1)

    deltas = agg.compute_paired_deltas()
    assert "mean_delta_auprc" in deltas
    assert deltas["calibration_mode"] == "CALIBRATION_FREE"
    assert len(deltas["deltas_auprc_per_repeat"]) == 1


def test_four_route_oof_is_4x_n_paired_and_emits_all_descriptive_contrasts():
    routes = ("R0_NONE", "R0_CW", "E1", "E2")
    agg = ConcatenatedOOFAggregator(1, 6, routes=routes)
    indices = np.arange(6)
    labels = np.array([0, 1, 0, 1, 0, 1])
    ids = np.array([f"s{i}" for i in indices])
    route_scores = {
        "R0_NONE": np.array([0.1, 0.8, 0.2, 0.7, 0.3, 0.6]),
        "R0_CW": np.array([0.1, 0.9, 0.2, 0.8, 0.3, 0.7]),
        "E1": np.array([0.2, 0.7, 0.3, 0.6, 0.4, 0.5]),
        "E2": np.array([0.1, 0.95, 0.15, 0.85, 0.25, 0.75]),
    }
    for route, scores in route_scores.items():
        agg.add_fold_prediction(route, 0, indices, labels, scores, ids, 0)
    result = agg.compute_paired_deltas()
    assert set(result["route_metrics"]) == set(routes)
    assert set(result["descriptive_contrasts"]) == {
        "E2-E1", "E1-NONE", "E2-NONE", "CW-NONE", "E1-CW", "E2-CW"
    }
    assert result["Delta_AUPRC"] == pytest.approx(
        result["route_metrics"]["E2"]["auprc_precal"]
        - result["route_metrics"]["E1"]["auprc_precal"]
    )
    digest = result["baseline_digest_sha256"]
    assert require_identical_baseline_digests(
        [{"baseline_digest_sha256": digest}, {"baseline_digest_sha256": digest}]
    ) == digest
    with pytest.raises(ValueError, match="no tienen resultados R0 idénticos"):
        require_identical_baseline_digests(
            [{"baseline_digest_sha256": digest}, {"baseline_digest_sha256": "0" * 64}]
        )


def test_oof_aggregator_rejects_incomplete_route():
    agg = ConcatenatedOOFAggregator(n_repeats=1, n_samples=4)
    full_idx = np.arange(4)
    full_y = np.array([0, 1, 0, 1])
    full_scores = np.array([0.1, 0.9, 0.2, 0.8])
    partial_idx = np.arange(2)

    agg.add_fold_prediction("E1", 0, full_idx, full_y, full_scores, outer_fold=0)
    agg.add_fold_prediction("E2", 0, partial_idx, full_y[:2], full_scores[:2], outer_fold=0)

    with pytest.raises(ValueError, match="Cobertura OOF incompleta"):
        agg.compute_paired_deltas()


def test_oof_aggregator_rejects_duplicate_prediction():
    agg = ConcatenatedOOFAggregator(n_repeats=1, n_samples=4)
    idx = np.array([0, 1])
    y = np.array([0, 1])
    scores = np.array([0.1, 0.9])
    agg.add_fold_prediction("E1", 0, idx, y, scores, outer_fold=0)

    with pytest.raises(ValueError, match="duplicadas"):
        agg.add_fold_prediction("E1", 0, idx, y, scores, outer_fold=0)


def test_oof_aggregator_rejects_route_label_mismatch():
    agg = ConcatenatedOOFAggregator(n_repeats=1, n_samples=4)
    idx = np.arange(4)
    y = np.array([0, 1, 0, 1])
    scores = np.array([0.1, 0.9, 0.2, 0.8])
    agg.add_fold_prediction("E1", 0, idx, y, scores, outer_fold=0)
    agg.add_fold_prediction("E2", 0, idx, 1 - y, scores, outer_fold=0)

    with pytest.raises(ValueError, match="identificadores, índices"):
        agg.compute_paired_deltas()


def test_oof_aggregator_rejects_subject_pairing_mismatch():
    agg = ConcatenatedOOFAggregator(n_repeats=1, n_samples=4)
    idx = np.arange(4)
    y = np.array([0, 1, 0, 1])
    scores = np.array([0.1, 0.9, 0.2, 0.8])
    agg.add_fold_prediction("E1", 0, idx, y, scores, np.array(["a", "b", "c", "d"]), 0)
    agg.add_fold_prediction("E2", 0, idx, y, scores, np.array(["a", "b", "c", "x"]), 0)
    with pytest.raises(ValueError, match="identificadores"):
        agg.compute_paired_deltas()


def test_oof_aggregator_rejects_outer_fold_pairing_mismatch():
    agg = ConcatenatedOOFAggregator(n_repeats=1, n_samples=4)
    idx = np.arange(4)
    y = np.array([0, 1, 0, 1])
    scores = np.array([0.1, 0.9, 0.2, 0.8])
    ids = np.array(["a", "b", "c", "d"])
    agg.add_fold_prediction("E1", 0, idx, y, scores, ids, 0)
    agg.add_fold_prediction("E2", 0, idx, y, scores, ids, 1)
    with pytest.raises(ValueError, match="folds"):
        agg.compute_paired_deltas()
