"""Regression tests covering the radiomics ML audit remediation items."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from radiomics_resampling.analysis import run_h1_dataset_level_inference
from radiomics_resampling.analysis.confirmatory import H1_SAMPLERS
from radiomics_resampling.calibration import PostScoreCalibrator
from radiomics_resampling.configuration import get_model_grid, load_experiment_config
from radiomics_resampling.evaluation import (
    ConcatenatedOOFAggregator,
    audit_radiomics_table_diagnostics,
    compute_fold_aware_oof_metrics,
    compute_fold_aware_ranking_metrics,
    compute_metrics,
    compute_oof_bootstrap_cis,
    compute_paired_oof_bootstrap_delta,
    detect_volume_columns,
    evaluate_volume_baseline_and_confounding,
)
from radiomics_resampling.evaluation.metrics import _fast_binary_ap_and_auc
from radiomics_resampling.loaders import DatasetLoader, canonicalize_minority_target
from radiomics_resampling.training import RouteAwareNestedEstimator, build_inner_splits
from scripts import run_pilot_engineering, run_smoke_test


def test_calibration_slope_not_compressed_and_rank_consistent():
    rng = np.random.default_rng(2026)
    n_samples = 160
    n_pos = 40
    y = np.array([0] * (n_samples - n_pos) + [1] * n_pos, dtype=int)
    perm = rng.permutation(n_samples)
    y = y[perm]
    X_arr = rng.normal(0.0, 1.0, size=(n_samples, 16))
    X_arr[y == 1, :4] += 0.85
    X = pd.DataFrame(X_arr, columns=[f"rad_{i}" for i in range(16)])
    sample_ids = np.array([f"S_{i:03d}" for i in range(n_samples)])

    grids = {
        "LR": {"C": [0.1, 1.0]},
        "RF": {"n_estimators": [50], "max_depth": [3]},
        "SVM": {"C": [0.1, 1.0]},
    }
    outer_cv = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=42).split(X, y))

    for clf_name, grid in grids.items():
        y_oof_parts: List[np.ndarray] = []
        raw_oof_parts: List[np.ndarray] = []
        cal_oof_parts: List[np.ndarray] = []
        fold_oof_parts: List[np.ndarray] = []

        for fold_idx, (train_idx, test_idx) in enumerate(outer_cv):
            inner_splits = build_inner_splits(
                y[train_idx], None, n_splits=3, random_state=100 + fold_idx
            )
            est = RouteAwareNestedEstimator(
                route="R0_NONE",
                selector="ANOVA",
                k=6,
                sampler="NONE",
                classifier=clf_name,
                random_state=42 + fold_idx,
                param_grid=grid,
                cache_inner_fold_prep=True,
                track_memory=False,
            ).fit(X.iloc[train_idx], y[train_idx], None, inner_splits, sample_ids[train_idx])

            raw_te = est.predict_scores(X.iloc[test_idx])
            assert np.all(np.isfinite(raw_te))

            # Standalone PostScoreCalibrator backward-compatibility check on inner scores
            raw_tr = est.predict_scores(X.iloc[train_idx])
            cal_obj = PostScoreCalibrator(
                method="PLATT",
                cv_splits=3,
                input_is_probability=(clf_name == "RF"),
            ).fit_scores(raw_tr, y[train_idx], inner_splits, sample_ids=sample_ids[train_idx])
            cal_te = cal_obj.predict(raw_te)
            ap_raw = float(average_precision_score(y[test_idx], raw_te))
            ap_cal = float(average_precision_score(y[test_idx], cal_te))
            assert abs(ap_raw - ap_cal) <= 1e-12

            y_oof_parts.append(y[test_idx])
            raw_oof_parts.append(raw_te)
            cal_oof_parts.append(cal_te)
            fold_oof_parts.append(np.full(len(test_idx), fold_idx, dtype=int))

        y_cat = np.concatenate(y_oof_parts)
        raw_cat = np.concatenate(raw_oof_parts)
        folds_cat = np.concatenate(fold_oof_parts)
        rank_metrics = compute_fold_aware_ranking_metrics(y_cat, raw_cat, folds_cat)
        assert np.isfinite(rank_metrics["auprc_precal"]) and np.isfinite(rank_metrics["rocauc_precal"])
        boot_cal_free = compute_oof_bootstrap_cis(
            y_cat, raw_cat, outer_folds=folds_cat, n_bootstrap=100, seed=42
        )
        assert "auprc_precal" in boot_cal_free["metrics"] and "brier_postcal" not in boot_cal_free["metrics"]

        cal_metrics = compute_fold_aware_oof_metrics(
            y_cat,
            raw_cat,
            np.concatenate(cal_oof_parts),
            folds_cat,
        )
        slope = cal_metrics["cal_slope_postcal"]
        citl = cal_metrics["citl_postcal"]
        assert slope is not None and np.isfinite(slope)
        assert 0.3 <= float(slope) <= 2.5
        assert citl is not None and abs(float(citl)) < 0.75


def test_minority_polarity_canonicalization_and_auprc_lift():
    y_maj1 = np.array([1] * 75 + [0] * 25, dtype=int)
    y_canon, meta_maj = canonicalize_minority_target(y_maj1)
    assert meta_maj["policy"] == "CANONICALIZE_MINORITY_AS_CLASS_1"
    assert meta_maj["target_polarity_inverted"] is True
    assert meta_maj["original_positive_class_rate"] == pytest.approx(0.75)
    assert meta_maj["canonical_positive_class_rate"] == pytest.approx(0.25)
    assert int(np.sum(y_canon == 1)) == 25
    assert int(np.sum(y_canon == 0)) == 75

    y_min1 = np.array([0] * 75 + [1] * 25, dtype=int)
    y_unchanged, meta_min = canonicalize_minority_target(y_min1)
    assert meta_min["target_polarity_inverted"] is False
    assert np.array_equal(y_unchanged, y_min1)

    rng = np.random.default_rng(7)
    raw = rng.normal(0.0, 1.0, size=100) + 1.2 * y_min1
    cal = np.clip(1.0 / (1.0 + np.exp(-raw)), 1e-4, 1.0 - 1e-4)
    folds = np.repeat(np.arange(5, dtype=int), 20)
    # Shuffle so every fold has both classes
    perm = rng.permutation(100)
    y_shuf, raw_shuf, cal_shuf = y_min1[perm], raw[perm], cal[perm]

    m_point = compute_metrics(y_shuf, raw_shuf, cal_shuf)
    assert m_point["positive_is_minority"] is True
    assert m_point["minority_prevalence"] == pytest.approx(0.25)
    assert m_point["auprc_precal_lift"] == pytest.approx(
        m_point["auprc_precal"] / m_point["prevalence"]
    )
    assert m_point["auprc_minority_precal"] == pytest.approx(m_point["auprc_precal"])

    m_oof = compute_fold_aware_oof_metrics(y_shuf, raw_shuf, cal_shuf, folds)
    assert m_oof["positive_is_minority"] is True
    assert m_oof["minority_prevalence"] == pytest.approx(0.25)
    assert m_oof["auprc_precal_lift"] == pytest.approx(
        m_oof["auprc_precal"] / m_oof["prevalence"]
    )
    assert m_oof["auprc_precal_minus_cal"] == pytest.approx(
        m_oof["auprc_precal"] - m_oof["auprc_cal_concatenated"]
    )

    # Inverted y (75% positives): minority metric tracks class 0 precision-recall
    m_inv = compute_metrics(1 - y_shuf, -raw_shuf, 1.0 - cal_shuf)
    assert m_inv["positive_is_minority"] is False
    assert m_inv["minority_prevalence"] == pytest.approx(0.25)
    assert m_inv["auprc_minority_precal"] == pytest.approx(m_point["auprc_precal"])


def test_pilot_engineering_peeking_guard_and_id_stripping(tmp_path):
    rng = np.random.default_rng(13)
    n = 40
    # 70% class-1 (28 ones, 12 zeros) to also verify post-canonicalization audit counts
    y_raw = np.array([1] * 28 + [0] * 12, dtype=int)
    rng.shuffle(y_raw)
    data: Dict[str, Any] = {
        "ID": [f"PAT_{i:03d}" for i in range(n)],
        "nodule_id": np.arange(1000, 1000 + n),
        "study_id": np.arange(2000, 2000 + n),
        "Target": y_raw,
    }
    for j in range(10):
        col = rng.normal(size=n)
        if j < 3:
            col = col + 1.1 * (1 - y_raw)
        data[f"rad_f{j}"] = col
    csv_path = tmp_path / "pilot_ids.csv"
    pd.DataFrame(data).to_csv(csv_path, index=False)

    redacted_dir = tmp_path / "redacted_run"
    rc = run_pilot_engineering.main(
        [
            "--dataset",
            "Zhang2023",
            "--input-csv",
            str(csv_path),
            "--redact-outcomes",
            "--output-dir",
            str(redacted_dir),
            "--selectors",
            "ANOVA",
            "--k-values",
            "5",
            "--samplers",
            "RUS",
            "--classifiers",
            "LR",
            "--outer-splits",
            "2",
            "--outer-repeats",
            "1",
            "--inner-splits",
            "2",
            "--compact-grid",
        ]
    )
    assert rc == 0
    rep = json.loads((redacted_dir / "engineering_report.json").read_text(encoding="utf-8"))
    md_text = (redacted_dir / "ENGINEERING_SUMMARY.md").read_text(encoding="utf-8")
    assert rep["outcome_metrics_redacted"] is True
    assert rep["calibration_mode"] == "CALIBRATION_FREE"
    assert set(rep["table_audit"]["excluded_id_columns"]) == {"ID", "nodule_id", "study_id"}
    assert rep["table_audit"]["n_features"] == 10
    assert rep["table_audit"]["target_polarity"]["target_polarity_inverted"] is True
    assert rep["table_audit"]["n_positives"] == 12
    assert rep["contexts"][0]["Delta_AUPRC"] is None
    assert rep["contexts"][0]["e1_auprc_precal"] is None
    assert rep["contexts"][0]["e2_auprc_precal"] is None
    assert rep["contexts"][0]["e1_rocauc_precal"] is None
    assert rep["contexts"][0]["e2_rocauc_precal"] is None
    assert "REDACTED" in md_text
    assert "table_diagnostics" in rep["table_audit"]
    assert "volume_baseline_safeguard" in rep["table_audit"]

    exposed_dir = tmp_path / "exposed_run"
    rc2 = run_pilot_engineering.main(
        [
            "--dataset",
            "Zhang2023",
            "--input-csv",
            str(csv_path),
            "--output-dir",
            str(exposed_dir),
            "--selectors",
            "ANOVA",
            "--k-values",
            "5",
            "--samplers",
            "RUS",
            "--classifiers",
            "LR",
            "--outer-splits",
            "2",
            "--outer-repeats",
            "1",
            "--inner-splits",
            "2",
            "--compact-grid",
        ]
    )
    assert rc2 == 0
    rep_exp = json.loads((exposed_dir / "engineering_report.json").read_text(encoding="utf-8"))
    assert rep_exp["outcome_metrics_redacted"] is False
    assert rep_exp["contexts"][0]["Delta_AUPRC"] is not None
    assert rep_exp["contexts"][0]["e1_auprc_precal"] is not None
    assert rep_exp["contexts"][0]["e1_rocauc_precal"] is not None


def test_h1_single_primary_and_oof_bootstrap_cis():
    rng = np.random.default_rng(101)
    rows: List[Dict[str, Any]] = []
    for ds_idx in range(40):
        for s_idx, sampler in enumerate(H1_SAMPLERS):
            rows.append(
                {
                    "dataset_id": f"DS_{ds_idx:03d}",
                    "cohort_family": f"FAM_{ds_idx // 2:02d}",
                    "sampler": sampler,
                    "Delta_AUPRC": 0.02 + 0.004 * (3 - s_idx) + float(rng.normal(0.0, 0.015)),
                    "status": "SUCCESS",
                    "experimental_unit": "dataset",
                }
            )
    effects_df = pd.DataFrame(rows)
    h1 = run_h1_dataset_level_inference(
        effects_df,
        multiplicity_policy="NONE_SINGLE_PRIMARY",
        cluster_by_cohort_family=True,
        bootstrap_draws=999,
        seed=42,
    )
    assert h1["bootstrap_method"] == "PAIRED_CLUSTER_PERCENTILE_BOOTSTRAP"
    for key in ("bootstrap_ci", "bootstrap_ci95"):
        lo, hi = h1["global"][key]
        assert np.isfinite(lo) and np.isfinite(hi) and lo <= hi
    for sampler in H1_SAMPLERS:
        for key in ("bootstrap_ci", "bootstrap_ci95"):
            lo, hi = h1["per_sampler"][sampler][key]
            assert np.isfinite(lo) and np.isfinite(hi) and lo <= hi

    # Fast exact AP/AUC with ties + ungrouped and patient-cluster OOF bootstrap CIs
    n = 60
    y_oof = np.array([0] * 42 + [1] * 18, dtype=int)
    perm = rng.permutation(n)
    y_oof = y_oof[perm]
    raw_a = rng.normal(loc=0.9 * y_oof, scale=1.0)
    raw_a[:5] = raw_a[0]
    raw_a[15:19] = raw_a[15]
    raw_b = raw_a + rng.normal(0.15 * y_oof, 0.25)
    cal_a = np.clip(1.0 / (1.0 + np.exp(-raw_a)), 1e-4, 1.0 - 1e-4)
    cal_b = np.clip(1.0 / (1.0 + np.exp(-raw_b)), 1e-4, 1.0 - 1e-4)
    folds = np.arange(n, dtype=int) % 5

    ap_fast, auc_fast = _fast_binary_ap_and_auc(y_oof, raw_a)
    assert ap_fast == pytest.approx(float(average_precision_score(y_oof, raw_a)), abs=1e-12)
    assert auc_fast == pytest.approx(float(roc_auc_score(y_oof, raw_a)), abs=1e-12)

    strat_ci = compute_oof_bootstrap_cis(
        y_oof, raw_a, cal_a, outer_folds=folds, groups=None, n_bootstrap=150, seed=42
    )
    assert strat_ci["method"] == "stratified_bootstrap"
    for metric_name in ("auprc_precal", "rocauc_precal", "brier_postcal", "cal_slope_postcal"):
        ci = strat_ci["metrics"][metric_name]["ci"]
        assert ci is not None and len(ci) == 2 and ci[0] <= ci[1]

    # Pure patient clusters (pairs sharing class label)
    y_cl = np.repeat(np.array([0] * 14 + [1] * 6, dtype=int), 2)
    grp_cl = np.repeat(np.array([f"P_{i:02d}" for i in range(20)]), 2)
    raw_cl_a = rng.normal(loc=0.8 * y_cl, scale=1.0)
    raw_cl_b = raw_cl_a + 0.2 * y_cl
    cal_cl_a = np.clip(1.0 / (1.0 + np.exp(-raw_cl_a)), 1e-4, 1.0 - 1e-4)
    cal_cl_b = np.clip(1.0 / (1.0 + np.exp(-raw_cl_b)), 1e-4, 1.0 - 1e-4)
    folds_cl = np.repeat(np.arange(20) % 5, 2)

    cl_ci = compute_oof_bootstrap_cis(
        y_cl, raw_cl_a, cal_cl_a, outer_folds=folds_cl, groups=grp_cl, n_bootstrap=150, seed=42
    )
    assert cl_ci["method"] == "stratified_patient_cluster_bootstrap"
    paired_cl = compute_paired_oof_bootstrap_delta(
        y_cl,
        raw_cl_a,
        raw_cl_b,
        cal_cl_a,
        cal_cl_b,
        outer_folds=folds_cl,
        groups=grp_cl,
        n_bootstrap=150,
        seed=42,
    )
    assert paired_cl["method"] == "stratified_patient_cluster_bootstrap"
    d_ap_ci = paired_cl["deltas"]["delta_auprc_precal"]["ci"]
    assert d_ap_ci is not None and len(d_ap_ci) == 2 and d_ap_ci[0] <= d_ap_ci[1]


def test_welch_volume_baseline_and_table_diagnostics():
    cols = [
        "f1",
        "original_shape_VoxelVolume",
        "original_shape_SurfaceVolumeRatio",
        "tumor_volume_ml",
        "ratio_volume",
    ]
    assert detect_volume_columns(cols) == ["original_shape_VoxelVolume", "tumor_volume_ml"]

    rng = np.random.default_rng(77)
    n = 80
    vol = rng.lognormal(mean=2.0, sigma=0.8, size=n)
    y = (vol > np.median(vol)).astype(int)
    # Flip 4 labels so volume gives high but non-degenerate separation
    flip = rng.choice(n, size=4, replace=False)
    y[flip] = 1 - y[flip]

    df = pd.DataFrame(
        {
            "original_shape_VoxelVolume": vol,
            "original_shape_SurfaceVolumeRatio": rng.normal(size=n),
            "corr_with_volume": vol * 1.5 + rng.normal(0.0, 0.05, size=n),
            "noise_a": rng.normal(size=n),
            "noise_b": rng.normal(size=n),
        }
    )
    diag = audit_radiomics_table_diagnostics(
        df, y, k_values=(1, 2, 4, 8, 16, 32), outer_splits=5, inner_splits=3
    )
    assert "epv_by_k" in diag and "32" in diag["epv_by_k"]
    assert isinstance(diag["riley_min_n_5_predictors"], int) and diag["riley_min_n_5_predictors"] > 0
    assert diag["collinearity_pairs_gt_90"] >= 1
    assert diag["adasyn_inner_minority_risk_flagged"] is False

    # Small minority cohort (n_minority = 9 -> expected_inner = 4.8 < 6.0)
    y_small = np.array([0] * 31 + [1] * 9, dtype=int)
    small_diag = audit_radiomics_table_diagnostics(df.iloc[:40], y_small)
    assert small_diag["adasyn_inner_minority_risk_flagged"] is True

    splits = list(DatasetLoader.get_outer_cv_splits(df, y, n_splits=4, n_repeats=1, random_state=42))
    vol_res = evaluate_volume_baseline_and_confounding(df, y, splits, selected_indices=[0, 2])
    assert vol_res["status"] == "EVALUATED"
    assert vol_res["primary_volume_column"] == "original_shape_VoxelVolume"
    assert vol_res["volume_baseline_auprc"] > 0.70
    assert vol_res["max_abs_spearman_all_features"] > 0.85


def test_smoke_runner_forwards_config_policies(tmp_path, monkeypatch):
    base_cfg = load_experiment_config("configs/confirmatory_experiment.yaml")
    custom_cfg = copy.deepcopy(base_cfg)
    custom_cfg["smoke_test_profile"]["sampler"] = "ROS"
    custom_cfg["search_space"]["k_neighbors_default"] = 3
    custom_cfg["preprocessing"]["constant_feature_policy"] = "DROP_INNER_TRAIN_ONLY"
    custom_cfg["preprocessing"]["near_zero_variance_policy"] = "DROP_INNER_TRAIN_ONLY"

    monkeypatch.setattr(run_smoke_test, "load_experiment_config", lambda _p: copy.deepcopy(custom_cfg))

    captured_kwargs: List[Dict[str, Any]] = []
    real_cls = RouteAwareNestedEstimator

    class _CapturingEstimator(real_cls):
        def __init__(self, *args, **kwargs):
            captured_kwargs.append(dict(kwargs))
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(run_smoke_test, "RouteAwareNestedEstimator", _CapturingEstimator)

    res = run_smoke_test.run_smoke_pipeline(
        config_path=Path("configs/confirmatory_experiment.yaml"),
        output_root=tmp_path / "smoke_policy_fwd",
        allow_non_slurm=True,
    )
    assert res["config_id"].startswith("smoke_test_smoke_ANOVA_k5_ROS_LR_")
    assert len(captured_kwargs) > 0
    for kw in captured_kwargs:
        assert kw["allow_explicit_ros"] is True
        assert kw["k_neighbors_default"] == 3
        assert kw["constant_feature_policy"] == "DROP_INNER_TRAIN_ONLY"
        assert kw["near_zero_variance_policy"] == "DROP_INNER_TRAIN_ONLY"
