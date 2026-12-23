"""Regression tests for methodological ML fixes (C1-C3, M1-M6, and Minor controls)."""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold

from radiomics_resampling.analysis import (
    ConfirmatoryInferenceError,
    MixedModelFitError,
    aggregate_h1_context_effects,
    evaluate_completion_bias,
    fit_prespecified_mixed_model,
    h1_provenance,
    run_dataset_level_tost,
    run_h1_dataset_level_inference,
)
from radiomics_resampling.calibration import PostScoreCalibrator
from radiomics_resampling.configuration import (
    confirmatory_configuration_issues,
    load_experiment_config,
)
from radiomics_resampling.evaluation import (
    ConcatenatedOOFAggregator,
    compute_brier_skill_score,
    compute_calibration_intercept_and_slope,
    compute_expected_calibration_error,
    compute_fold_aware_oof_metrics,
    compute_fold_aware_ranking_metrics,
    compute_metrics,
)
from radiomics_resampling.evaluation.metrics import _aggregate_route_repeats
from radiomics_resampling.loaders import DatasetLoader, DatasetValidationError
from radiomics_resampling.models import ClassifierFactory
from radiomics_resampling.scientific_contract import H1_INCLUDED_SELECTORS
from radiomics_resampling.preprocessing import (
    FeatureSelector,
    PreprocessingValidationError,
    RadiomicsPreprocessor,
)
from radiomics_resampling.training import RouteAwareNestedEstimator, build_inner_splits
from radiomics_resampling.training.nested_routes_v4 import _derive_component_seeds
from tests.unit.test_h1_provenance import native_execution


def test_c1_oof_aggregator_invariant_to_per_fold_raw_rescaling():
    rng = np.random.default_rng(101)
    y = np.tile([0, 0, 0, 1], 10)
    idx_f0 = np.arange(0, 20)
    idx_f1 = np.arange(20, 40)
    raw_e1_f0 = rng.normal(loc=y[idx_f0] * 0.8, scale=0.4)
    raw_e1_f1 = rng.normal(loc=y[idx_f1] * 0.8, scale=0.4)
    raw_e2_f0 = rng.normal(loc=y[idx_f0] * 1.1, scale=0.4)
    raw_e2_f1 = rng.normal(loc=y[idx_f1] * 1.1, scale=0.4)

    agg_base = ConcatenatedOOFAggregator(n_repeats=1, n_samples=40)
    agg_scaled = ConcatenatedOOFAggregator(n_repeats=1, n_samples=40)
    for route, f0, f1 in (("E1", raw_e1_f0, raw_e1_f1), ("E2", raw_e2_f0, raw_e2_f1)):
        agg_base.add_fold_prediction(route, 0, idx_f0, y[idx_f0], f0, outer_fold=0)
        agg_base.add_fold_prediction(route, 0, idx_f1, y[idx_f1], f1, outer_fold=1)
        agg_scaled.add_fold_prediction(route, 0, idx_f0, y[idx_f0], f0, outer_fold=0)
        agg_scaled.add_fold_prediction(
            route, 0, idx_f1, y[idx_f1], f1 * 100.0 + 50.0, outer_fold=1
        )

    res_base = agg_base.compute_paired_deltas()
    res_scaled = agg_scaled.compute_paired_deltas()
    assert res_base["primary_endpoint"] == "AUPRC_PRECAL_FOLD_WEIGHTED_OOF"
    assert res_base["calibration_mode"] == "CALIBRATION_FREE"
    assert res_base["Delta_AUPRC"] == pytest.approx(res_scaled["Delta_AUPRC"], abs=1e-12)
    assert res_base["route_metrics"]["E1"]["auprc_precal"] == pytest.approx(
        res_scaled["route_metrics"]["E1"]["auprc_precal"], abs=1e-12
    )
    assert res_base["route_metrics"]["E2"]["rocauc_precal"] == pytest.approx(
        res_scaled["route_metrics"]["E2"]["rocauc_precal"], abs=1e-12
    )


def test_c1_h1_provenance_invariant_to_per_fold_raw_rescaling(tmp_path):
    fixture = native_execution(tmp_path)
    frame = fixture.oof.copy()
    mask = frame["outer_fold"].eq(1)
    frame.loc[mask, "raw_prediction"] = frame.loc[mask, "raw_prediction"] * 100.0 + 50.0
    frame.to_csv(fixture.oof_path, sep="\t", index=False)
    fixture.summary["Delta_AUPRC"] = 0.5
    fixture.refresh()
    effect = fixture.validate()
    assert effect is not None
    assert effect["Delta_AUPRC"] == pytest.approx(0.5, abs=1e-12)


def test_c1_inner_cv_selects_by_fold_weighted_auprc_without_scale_bias(monkeypatch):
    rng = np.random.default_rng(7)
    y = np.tile([0, 0, 0, 1], 6)
    X = pd.DataFrame(rng.normal(size=(24, 6)), columns=[f"f{i}" for i in range(6)])
    ids = np.array([f"S{i:02d}" for i in range(24)])
    splits = [
        (np.arange(8, 24), np.arange(0, 8)),
        (np.concatenate([np.arange(0, 8), np.arange(16, 24)]), np.arange(8, 16)),
        (np.arange(0, 16), np.arange(16, 24)),
    ]

    def fake_score(self, fitted, X_val):
        c_val = fitted.classifier.get_params()["C"]
        n_val = len(X_val)
        idx = X_val.index.to_numpy()
        y_val = y[idx]
        if c_val == 0.01:
            # Perfect ranking in every fold, but wildly different scales across folds
            scale = 100.0 if 8 in idx else 0.1
            return np.where(y_val == 1, 2.0 * scale, -2.0 * scale)
        # Worse ranking inside folds, uniform scale
        return np.where(y_val == 1, 0.5, -0.5) - np.linspace(0.0, 2.0, n_val) * (1 - y_val)

    monkeypatch.setattr(RouteAwareNestedEstimator, "_transform_and_score", fake_score)
    est = RouteAwareNestedEstimator(
        "R0_NONE", "ANOVA", 4, "NONE", "LR", 42, {"C": [0.01, 10.0]}
    ).fit(X, y, None, splits, ids)
    assert est.best_params_["C"] == 0.01
    assert est.best_inner_auprc_ == pytest.approx(1.0)


def test_c2_lasso_path_no_warnings_no_zero_padding_and_permutation_invariant():
    rng = np.random.default_rng(42)
    X = rng.normal(size=(80, 300))
    y = np.array([0] * 64 + [1] * 16)
    X[y == 1, 250:255] += 1.6

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        selector = FeatureSelector("LASSO", k=32, random_state=42).fit(X, y)
    assert not [w for w in caught if issubclass(w.category, (FutureWarning, UserWarning))]
    selected = selector.get_selected_indices()
    assert 5 <= len(selected) <= 32
    assert len(selected) == min(32, selector.n_nonzero_candidates_)
    assert all(col in selected for col in range(250, 255))
    assert all(abs(selector.selector_.coef_.ravel()[col]) > 1e-12 for col in selected)

    perm = rng.permutation(300)
    selector_perm = FeatureSelector("LASSO", k=32, random_state=42).fit(X[:, perm], y)
    assert sorted(perm[selector_perm.get_selected_indices()].tolist()) == selected

    sel_16 = FeatureSelector("LASSO", k=16, random_state=42).fit(X, y)
    selected_16 = sel_16.get_selected_indices()
    assert len(selected_16) == 16
    assert all(col in selected_16 for col in range(250, 255))
    assert all(abs(sel_16.selector_.coef_.ravel()[col]) > 1e-12 for col in selected_16)
    sel_16_perm = FeatureSelector("LASSO", k=16, random_state=42).fit(X[:, perm], y)
    assert sorted(perm[sel_16_perm.get_selected_indices()].tolist()) == selected_16

    # Under RUS small sample (n=32, k=64 > n): never pad with zero-coef columns by index
    X_rus = np.vstack([X[:16], X[64:80]])
    y_rus = np.concatenate([y[:16], y[64:80]])
    selector_rus = FeatureSelector("LASSO", k=64, random_state=42).fit(X_rus, y_rus)
    rus_selected = selector_rus.get_selected_indices()
    assert len(rus_selected) < 64
    assert len(rus_selected) == selector_rus.n_nonzero_candidates_
    assert all(abs(selector_rus.selector_.coef_.ravel()[col]) > 1e-12 for col in rus_selected)


def test_c3_platt_scale_invariant_and_high_bss_on_rf_probabilities():
    rng = np.random.default_rng(7)
    y_tr = np.array([0] * 64 + [1] * 16)
    s_tr = np.where(y_tr == 1, rng.uniform(0.55, 0.85, len(y_tr)), rng.uniform(0.15, 0.45, len(y_tr)))
    y_te = np.array([0] * 80 + [1] * 20)
    s_te = np.where(y_te == 1, rng.uniform(0.55, 0.85, len(y_te)), rng.uniform(0.15, 0.45, len(y_te)))
    splits = list(StratifiedKFold(3, shuffle=True, random_state=42).split(s_tr.reshape(-1, 1), y_tr))

    cal_raw = PostScoreCalibrator("PLATT", cv_splits=3).fit_scores(s_tr, y_tr, splits)
    cal_scaled = PostScoreCalibrator("PLATT", cv_splits=3).fit_scores(s_tr * 10.0 + 3.5, y_tr, splits)
    p_raw = cal_raw.predict(s_te)
    p_scaled = cal_scaled.predict(s_te * 10.0 + 3.5)
    np.testing.assert_allclose(p_raw, p_scaled, atol=1e-6)
    assert compute_brier_skill_score(y_te, p_raw) > 0.90

    cal_prob = PostScoreCalibrator("PLATT", cv_splits=3, input_is_probability=True).fit_scores(
        s_tr, y_tr, splits
    )
    p_prob = cal_prob.predict(s_te)
    assert compute_brier_skill_score(y_te, p_prob) > 0.95

    cal_const = PostScoreCalibrator("PLATT", cv_splits=3).fit_scores(np.zeros(len(y_tr)), y_tr, splits)
    p_const = cal_const.predict(np.zeros(len(y_te)))
    np.testing.assert_allclose(p_const, (16.0 + 1.0) / (80.0 + 2.0), atol=1e-12)


def test_m1_nested_estimator_uses_inner_ensemble_for_calibration():
    rng = np.random.default_rng(21)
    y = np.array([0] * 45 + [1] * 15)
    X = pd.DataFrame(rng.normal(size=(60, 8)), columns=[f"f{i}" for i in range(8)])
    X.loc[y == 1, "f0"] += 1.5
    ids = np.array([f"S{i:02d}" for i in range(60)])
    splits = build_inner_splits(y[:48], None, n_splits=3, random_state=42)

    est = RouteAwareNestedEstimator(
        "R0_NONE", "ANOVA", 4, "NONE", "LR", 42, {"C": [1.0]},
        retain_inner_models=True, cache_inner_fold_prep=True, track_memory=False,
    ).fit(X.iloc[:48], y[:48], None, splits, ids[:48])
    assert est.n_inner_splits_ == 3
    assert len(est.best_inner_models_) == 3
    scores = est.predict_scores(X.iloc[48:])
    assert np.all(np.isfinite(scores))
    expected_scores = est._transform_and_score(est.fitted_route_, X.iloc[48:])
    np.testing.assert_allclose(scores, expected_scores, atol=1e-12)
    assert average_precision_score(y[48:], scores) >= 0.5


def test_m2_preprocessor_allows_all_nan_in_transform_only_and_completion_bias():
    X_tr = pd.DataFrame({"f0": [1.0, 2.0, np.nan, 4.0], "f1": [1.0, 2.0, 3.0, 4.0]})
    X_val = pd.DataFrame({"f0": [np.nan, np.nan], "f1": [2.5, 3.5]})
    prep = RadiomicsPreprocessor().fit(X_tr)
    transformed = prep.transform(X_val)
    assert transformed.shape == (2, 2)
    assert np.all(np.isfinite(transformed))
    imputed_train = np.array([1.0, 2.0, 2.0, 4.0])
    expected_f0 = (2.0 - imputed_train.mean()) / imputed_train.std()
    np.testing.assert_allclose(transformed[:, 0], expected_f0, atol=1e-12)

    with pytest.raises(PreprocessingValidationError, match="completamente ausentes"):
        RadiomicsPreprocessor().fit(X_val)

    ok = evaluate_completion_bias(0.012, 0.010, 0.030, scenario="regular")
    assert ok["compliant"] is True and ok["action"] == "PASS"
    bad = evaluate_completion_bias(0.020, 0.010, 0.030, scenario="regular")
    assert bad["compliant"] is False and bad["action"] == "BLOCK_AND_REDESIGN_BEFORE_FREEZE"
    with pytest.raises(ConfirmatoryInferenceError, match="BLOCK_AND_REDESIGN_BEFORE_FREEZE"):
        evaluate_completion_bias(0.020, 0.010, 0.030, scenario="regular", strict=True)


def test_m3_constant_nzv_policies_remapping_anova_and_harmonization_block():
    X_tr = pd.DataFrame(
        {
            "const_tr": [5.0, 5.0, 5.0, 5.0, 5.0, 5.0],
            "var_1": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            "nzv_tr": [1.0, 1.0, 1.0, 1.0, 1.0, 1.0 + 1e-6],
            "var_2": [6.0, 5.0, 4.0, 3.0, 2.0, 1.0],
        }
    )
    X_te = pd.DataFrame(
        {
            "const_tr": [1.0, 9.0],
            "var_1": [2.0, 2.0],
            "nzv_tr": [1.0, 2.0],
            "var_2": [4.0, 4.0],
        }
    )
    prep = RadiomicsPreprocessor(
        constant_feature_policy="DROP_INNER_TRAIN_ONLY",
        near_zero_variance_policy="DROP_INNER_TRAIN_ONLY",
        near_zero_variance_threshold=1e-5,
    ).fit(X_tr)
    assert prep.dropped_constant_indices_ == [0]
    assert prep.dropped_nzv_indices_ == [2]
    assert prep.kept_feature_indices_.tolist() == [1, 3]
    out_te = prep.transform(X_te)
    assert out_te.shape == (2, 2) and np.all(np.isfinite(out_te))

    with pytest.raises(PreprocessingValidationError, match="constantes"):
        RadiomicsPreprocessor(constant_feature_policy="FAIL_DATASET").fit(X_tr)
    with pytest.raises(PreprocessingValidationError, match="varianza casi nula"):
        RadiomicsPreprocessor(
            constant_feature_policy="DROP_INNER_TRAIN_ONLY",
            near_zero_variance_policy="FAIL_DATASET",
            near_zero_variance_threshold=1e-5,
        ).fit(X_tr)

    # ANOVA without warnings on kept constant columns
    rng = np.random.default_rng(11)
    X_c = np.column_stack([np.ones(40), np.ones(40), rng.normal(size=(40, 4))])
    y_c = np.array([0] * 30 + [1] * 10)
    X_c[y_c == 1, 2] += 2.0
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        sel = FeatureSelector("ANOVA", k=4, random_state=42).fit(X_c, y_c)
    assert not caught
    assert set(sel.get_selected_indices()) == {2, 3, 4, 5}

    # Remapping selected_indices_ back to original columns in RouteAwareNestedEstimator
    y_full = np.array([0] * 24 + [1] * 12)
    X_full = pd.DataFrame(
        {
            "c0": np.ones(36),
            "sig1": y_full * 2.0 + rng.normal(0, 0.2, 36),
            "c2": np.zeros(36),
            "sig2": -y_full * 2.0 + rng.normal(0, 0.2, 36),
            "noise": rng.normal(size=36),
        }
    )
    ids = np.array([f"ID{i:02d}" for i in range(36)])
    splits = build_inner_splits(y_full, None, 3, 42)
    est = RouteAwareNestedEstimator(
        "R0_NONE", "ANOVA", 2, "NONE", "LR", 42, {"C": [1.0]}
    ).fit(X_full, y_full, None, splits, ids)
    assert set(est.selected_indices_) == {1, 3}

    cfg = load_experiment_config("configs/confirmatory_experiment.yaml")
    cfg["preprocessing"]["harmonization_policy"] = "INNER_TRAIN_ONLY"
    issues = confirmatory_configuration_issues(cfg, ".")
    assert any("harmonization_policy=INNER_TRAIN_ONLY" in item for item in issues)


def test_m4_real_statsmodels_mixed_model_h1_clustering_and_tost_n40():
    rng = np.random.default_rng(2026)
    # 1. Reject unidentifiable 1-to-1 cohort_family & dataset_id
    rows_1to1 = [
        {
            "dataset_id": f"D{d:02d}",
            "cohort_family": f"F{d:02d}",
            "sampler": s,
            "Delta_AUPRC": float(rng.normal(0, 0.02)),
            "status": "SUCCESS",
            "phase": "confirmatory",
            "experimental_unit": "dataset",
        }
        for d in range(20)
        for s in ("SMOTE", "ADASYN", "ROS", "RUS")
    ]
    spec = {
        "scientific_approval": "APPROVED",
        "convergence_failure_policy": "FAIL_ANALYSIS",
        "singularity_policy": "FAIL_ANALYSIS",
        "warning_policy": "FAIL_ANALYSIS",
        "variance_threshold": 1e-10,
        "estimation_method": "REML_LBFGS",
        "formula": "Delta_AUPRC ~ sampler",
        "group_column": "cohort_family",
        "dataset_id_column": "dataset_id",
        "dataset_random_effect_policy": "VARIANCE_COMPONENT",
        "dataset_variance_component_justification": "Repeated contexts per dataset.",
    }
    with pytest.raises(MixedModelFitError, match="no es identificable"):
        fit_prespecified_mixed_model(pd.DataFrame(rows_1to1), spec)

    # 2. Real statsmodels convergence (NO mock) on nested families (10 families x 3 datasets x 4 samplers)
    rows_nested = []
    for fam in range(10):
        fam_eff = rng.normal(0, 0.05)
        for ds_in_fam in range(3):
            ds_id = f"D{fam:02d}_{ds_in_fam}"
            ds_eff = rng.normal(0, 0.04)
            for s, shift in (("SMOTE", 0.01), ("ADASYN", 0.005), ("ROS", 0.0), ("RUS", -0.01)):
                rows_nested.append(
                    {
                        "dataset_id": ds_id,
                        "cohort_family": f"F{fam:02d}",
                        "sampler": s,
                        "Delta_AUPRC": float(fam_eff + ds_eff + shift + rng.normal(0, 0.02)),
                        "status": "SUCCESS",
                        "phase": "confirmatory",
                        "experimental_unit": "dataset",
                    }
                )
    report = fit_prespecified_mixed_model(pd.DataFrame(rows_nested), spec)
    assert report["converged"] is True
    assert report["singular"] is False
    assert report["warnings"] == []
    assert report["n_cohort_families"] == 10
    assert report["n_datasets"] == 30

    spec_none = dict(spec, dataset_random_effect_policy="NONE")
    report_none = fit_prespecified_mixed_model(pd.DataFrame(rows_nested), spec_none)
    assert report_none["converged"] is True
    assert report_none["warnings"] == []

    # True boundary / singularity below variance_threshold still fails closed
    spec_strict_thresh = dict(spec, variance_threshold=0.01)
    with pytest.raises(MixedModelFitError, match="singular"):
        fit_prespecified_mixed_model(pd.DataFrame(rows_nested), spec_strict_thresh)

    # Non-boundary ConvergenceWarning (e.g., non-positive-definite Hessian) still fails closed
    import statsmodels.formula.api as smf
    from statsmodels.tools.sm_exceptions import ConvergenceWarning

    orig_mixedlm = smf.mixedlm

    class WarningWrapper:
        def __init__(self, inner):
            self._inner = inner
            self.exog = inner.exog

        def fit(self, **kwargs):
            warnings.warn(
                "The Hessian matrix at the estimated parameter values is not positive definite.",
                ConvergenceWarning,
            )
            return self._inner.fit(**kwargs)

    smf.mixedlm = lambda *a, **kw: WarningWrapper(orig_mixedlm(*a, **kw))
    try:
        with pytest.raises(MixedModelFitError, match="no convergente"):
            fit_prespecified_mixed_model(pd.DataFrame(rows_nested), spec)
    finally:
        smf.mixedlm = orig_mixedlm

    # 3. H1 clustering & alpha != 0.05 & zero-tie stability
    h1_rows = []
    for d in range(40):
        fam = f"FAM{d // 2:02d}"
        for s, shift in (("SMOTE", 0.004), ("ADASYN", 0.003), ("ROS", -0.001), ("RUS", -0.004)):
            for sel in H1_INCLUDED_SELECTORS:
                for k in (2, 4, 8, 16):
                    for clf in ("LR", "RF", "SVM"):
                        h1_rows.append(
                            {
                                "dataset_id": f"D{d:02d}",
                                "cohort_family": fam,
                                "sampler": s,
                                "selector": sel,
                                "k": k,
                                "classifier": clf,
                                "Delta_AUPRC": float(shift + rng.normal(0, 0.004)),
                                "status": "SUCCESS",
                                "experimental_unit": "dataset",
                            }
                        )
    agg = aggregate_h1_context_effects(pd.DataFrame(h1_rows))
    assert "cohort_family" in agg.columns
    with pytest.raises(ConfirmatoryInferenceError, match="cluster_by_cohort_family"):
        run_h1_dataset_level_inference(agg, bootstrap_draws=999)

    clustered = run_h1_dataset_level_inference(
        agg, alpha=0.01, bootstrap_draws=999, cluster_by_cohort_family=True
    )
    assert clustered["clustering_mode"] == "COHORT_FAMILY_CLUSTER"
    assert clustered["n_datasets"] == 40
    assert clustered["n_clusters"] == 20
    assert clustered["global"]["degrees_of_freedom"] == 19
    assert clustered["global"]["confidence_level"] == pytest.approx(0.99)
    assert "marginal_ci" in clustered["global"]
    assert "marginal_ci95" not in clustered["global"]

    # 4. TOST N=40
    tost_df = pd.DataFrame(
        {
            "dataset_id": [f"D{i:02d}" for i in range(40)],
            "phase": ["confirmatory"] * 40,
            "cohort_family": [f"F{i:02d}" for i in range(40)],
            "Delta_AUPRC": np.linspace(-0.002, 0.002, 40),
            "status": ["SUCCESS"] * 40,
            "experimental_unit": ["dataset"] * 40,
        }
    )
    tost_res = run_dataset_level_tost(tost_df, margin=0.01, alpha=0.05, design_size=40)
    assert tost_res["n_observations"] == 40
    assert tost_res["is_equivalent"] is True


def test_m5_calibration_metrics_bss_citl_slope_and_quantile_ece():
    y = np.array([0] * 40 + [1] * 10)
    probs = np.where(y == 1, 0.70, 0.15).astype(float)
    probs[:4] = 0.65
    probs[-2:] = 0.20
    raw = probs.copy()
    metrics = compute_metrics(y, raw, probs)
    expected_brier = float(np.mean((probs - y) ** 2))
    expected_bss = 1.0 - expected_brier / (0.2 * 0.8)
    assert metrics["bss_postcal"] == pytest.approx(expected_bss, abs=1e-12)
    assert metrics["ece_quantile_postcal"] == pytest.approx(
        compute_expected_calibration_error(y, probs, n_bins=5, strategy="quantile"), abs=1e-12
    )
    assert metrics["cal_slope_status"] == "VALID"
    citl, slope = compute_calibration_intercept_and_slope(y, probs)
    assert metrics["citl_postcal"] == pytest.approx(citl, abs=1e-12)
    assert metrics["cal_slope_postcal"] == pytest.approx(slope, abs=1e-12)
    assert np.isfinite(citl) and np.isfinite(slope) and slope > 1.0


def test_m5_calibration_missing_diagnostics_never_fake_zero_and_stay_strict_json(monkeypatch):
    y = np.array([0] * 40 + [1] * 10)

    # 1. Constant predictions -> NaN in direct call, None (not 0.0) in compute_metrics
    const_probs = np.full(len(y), 0.2)
    citl_c, slope_c, diag_c = compute_calibration_intercept_and_slope(
        y, const_probs, return_diagnostics=True
    )
    assert np.isfinite(citl_c)
    assert np.isnan(slope_c)
    assert diag_c["cal_slope_status"] == "CONSTANT_PREDICTIONS"
    m_const = compute_metrics(y, const_probs, const_probs)
    assert m_const["cal_slope_postcal"] is None
    assert m_const["cal_slope_status"] == "CONSTANT_PREDICTIONS"
    assert np.isfinite(m_const["auprc_precal"]) and np.isfinite(m_const["brier_postcal"])

    # 2. Bound-saturated separation -> NaN in direct call, None + SEPARATION_BOUND_SATURATED in metrics
    sep_probs = np.where(y == 1, 0.55, 0.45)
    _, slope_s, diag_s = compute_calibration_intercept_and_slope(
        y, sep_probs, return_diagnostics=True
    )
    assert np.isnan(slope_s)
    assert diag_s["slope_bound_saturated"] is True
    assert diag_s["cal_slope_status"] == "SEPARATION_BOUND_SATURATED"
    m_sep = compute_metrics(y, sep_probs, sep_probs)
    assert m_sep["cal_slope_postcal"] is None
    assert m_sep["cal_slope_status"] == "SEPARATION_BOUND_SATURATED"

    # 3. Non-convergent optimizer -> NON_CONVERGENT + None (not 0.0)
    from types import SimpleNamespace

    monkeypatch.setattr(
        "radiomics_resampling.evaluation.metrics.minimize",
        lambda *args, **kwargs: SimpleNamespace(success=False, x=np.array([0.0, 0.0])),
    )
    valid_probs = np.where(y == 1, 0.70, 0.15).astype(float)
    valid_probs[:4] = 0.65
    valid_probs[-2:] = 0.20
    _, slope_nc, diag_nc = compute_calibration_intercept_and_slope(
        y, valid_probs, return_diagnostics=True
    )
    assert np.isnan(slope_nc)
    assert diag_nc["cal_slope_status"] == "NON_CONVERGENT"
    monkeypatch.undo()

    # 4. Standalone repeat aggregation preserves calibration missingness cleanly across repeats
    folds_vec = np.arange(len(y)) % 2
    r_valid = compute_fold_aware_oof_metrics(y, valid_probs, valid_probs, folds_vec)
    r_const = compute_fold_aware_oof_metrics(y, valid_probs, const_probs, folds_vec)
    _, valid_slope = compute_calibration_intercept_and_slope(y, valid_probs)
    agg_partial = _aggregate_route_repeats([r_valid, r_const])
    json.dumps(agg_partial, allow_nan=False)
    assert agg_partial["cal_slope_status"] == "PARTIAL_VALID"
    assert agg_partial["cal_slope_valid_repeats"] == 1
    assert agg_partial["cal_slope_missing_repeats"] == 1
    assert agg_partial["cal_slope_total_repeats"] == 2
    assert agg_partial["cal_slope_invalid_reasons"] == {"CONSTANT_PREDICTIONS": 1}
    assert agg_partial["cal_slope_postcal"] == pytest.approx(valid_slope, abs=1e-12)
    assert np.isfinite(agg_partial["auprc_precal"])

    # 5. All repeats invalid -> cal_slope_postcal is None + ALL_REPEATS_INVALID + strict JSON
    agg_all_bad = _aggregate_route_repeats([r_const, r_const])
    json.dumps(agg_all_bad, allow_nan=False)
    assert agg_all_bad["cal_slope_postcal"] is None
    assert agg_all_bad["cal_slope_status"] == "ALL_REPEATS_INVALID"
    assert agg_all_bad["cal_slope_valid_repeats"] == 0
    assert agg_all_bad["cal_slope_missing_repeats"] == 2
    assert agg_all_bad["cal_slope_invalid_reasons"] == {"CONSTANT_PREDICTIONS": 2}

    # 6. ConcatenatedOOFAggregator runs 100% calibration-free without secondary_calibration_metrics
    agg_cf = ConcatenatedOOFAggregator(n_repeats=2, n_samples=len(y), routes=("E1", "E2"))
    folds = [np.arange(0, 50, 2), np.arange(1, 50, 2)]
    for rep in range(2):
        for fold_id, idx in enumerate(folds):
            for route in ("E1", "E2"):
                raw_val = valid_probs[idx] + (0.05 if route == "E2" else 0.0)
                agg_cf.add_fold_prediction(route, rep, idx, y[idx], raw_val, outer_fold=fold_id)
    paired_cf = agg_cf.compute_paired_deltas()
    json.dumps(paired_cf, allow_nan=False)
    assert paired_cf["calibration_mode"] == "CALIBRATION_FREE"
    assert "secondary_calibration_metrics" not in paired_cf
    assert np.isfinite(paired_cf["Delta_AUPRC"])


def test_m6_route_guards_and_patient_id_strip(tmp_path):
    for invalid_sampler in ("NONE", "CW", "CLASS_WEIGHT"):
        with pytest.raises(ValueError, match="remuestreador real"):
            RouteAwareNestedEstimator(
                "E1", "ANOVA", 4, invalid_sampler, "LR", 42, {"C": [1.0]}
            )
        with pytest.raises(ValueError, match="remuestreador real"):
            RouteAwareNestedEstimator(
                "E2", "ANOVA", 4, invalid_sampler, "LR", 42, {"C": [1.0]}
            )

    cache = tmp_path / "cache"
    cache.mkdir()
    pd.DataFrame(
        {
            "patient_id": ["P1", " P1 ", "P2", "P3"],
            "f0": [0.1, 0.2, 0.3, 0.4],
            "target": [0, 0, 1, 1],
        }
    ).to_csv(cache / "example.csv", index=False)
    manifest = tmp_path / "manifest.csv"
    pd.DataFrame(
        [
            {
                "dataset_id": "example",
                "patient_id_column": "patient_id",
                "requires_group_kfold": "TRUE",
                "sha256_checksum": "0" * 64,
            }
        ]
    ).to_csv(manifest, index=False)
    loader = DatasetLoader(str(manifest), str(cache))
    _, _, groups = loader.load_dataset("example")
    assert groups.tolist() == ["P1", "P1", "P2", "P3"]

    pd.DataFrame(
        [
            {
                "dataset_id": "example",
                "patient_id_column": "patient_id",
                "requires_group_kfold": "FALSE",
                "sha256_checksum": "0" * 64,
            }
        ]
    ).to_csv(manifest, index=False)
    with pytest.raises(DatasetValidationError, match="patient_id repetidos"):
        DatasetLoader(str(manifest), str(cache)).load_dataset("example")


def test_minor_seeds_xgboost_warning_and_label_permutation_null():
    seeds = {_derive_component_seeds(42, stage, fold) for stage in (1, 2) for fold in range(5)}
    flat = [s for tup in seeds for s in tup]
    assert len(flat) == len(set(flat))

    import importlib.util

    if importlib.util.find_spec("xgboost") is not None:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            clf = ClassifierFactory.get_classifier("XGB")
            clf.fit(np.random.default_rng(0).normal(size=(20, 4)), np.array([0, 1] * 10))
        assert not [w for w in caught if "use_label_encoder" in str(w.message)]

    # End-to-end label-shuffling negative control (RAD-DIM-06)
    rng = np.random.default_rng(1234)
    n, p = 60, 80
    X = pd.DataFrame(rng.normal(size=(n, p)), columns=[f"f{i}" for i in range(p)])
    y_base = np.array([0] * 45 + [1] * 15)
    ids = np.array([f"S{i:02d}" for i in range(n)])
    null_aucs = []
    null_deltas = []
    for perm_idx in range(6):
        y_perm = rng.permutation(y_base)
        skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=300 + perm_idx)
        agg = ConcatenatedOOFAggregator(n_repeats=1, n_samples=n)
        for fold, (tr, te) in enumerate(skf.split(X, y_perm)):
            inner = build_inner_splits(y_perm[tr], None, n_splits=2, random_state=400 + fold)
            for route in ("E1", "E2"):
                est = RouteAwareNestedEstimator(
                    route, "ANOVA", 8, "SMOTE", "LR", 500 + fold, {"C": [0.1, 1.0]}
                ).fit(X.iloc[tr], y_perm[tr], None, inner, ids[tr])
                raw = est.predict_scores(X.iloc[te])
                agg.add_fold_prediction(route, 0, te, y_perm[te], raw, ids[te], fold)
        deltas = agg.compute_paired_deltas()
        null_aucs.append(deltas["route_metrics"]["E1"]["rocauc_precal"])
        null_deltas.append(deltas["Delta_AUPRC"])

    assert abs(float(np.mean(null_aucs)) - 0.50) < 0.08
    assert abs(float(np.mean(null_deltas))) < 0.08
