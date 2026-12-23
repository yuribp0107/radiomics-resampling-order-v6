"""Unit tests for Problem 3 remediation: secondary metrics, Holm contrasts, and prior-shift calibration."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from sklearn.metrics import average_precision_score, roc_auc_score

from radiomics_resampling.analysis import (
    apply_holm_to_summary_dict,
    run_h1_dataset_level_inference,
    summarize_dataset_level_effects,
)
from radiomics_resampling.calibration import apply_prior_shift_calibration
from radiomics_resampling.configuration import load_experiment_config
from radiomics_resampling.evaluation import SecondaryCalibrationOOFAggregator
from radiomics_resampling.training import RouteAwareNestedEstimator, build_inner_splits
from scripts import colab_workbench, run_benchmark


REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = REPO_ROOT / "configs" / "confirmatory_experiment.yaml"
CONTRACT_PATH = REPO_ROOT / "configs" / "scientific_contract.yaml"


def _make_imbalanced_radiomics_df(
    rng: np.random.Generator,
    *,
    n_neg: int = 85,
    n_pos: int = 15,
    n_features: int = 12,
    signal_shift: float = 1.2,
    include_volume: bool = True,
) -> tuple[pd.DataFrame, np.ndarray]:
    n = n_neg + n_pos
    y = np.array([0] * n_neg + [1] * n_pos, dtype=int)
    rng.shuffle(y)
    data: dict[str, np.ndarray] = {}
    if include_volume:
        vol = rng.lognormal(mean=2.0, sigma=0.4, size=n)
        vol[y == 1] *= 1.35
        data["original_shape_VoxelVolume"] = vol
    for j in range(n_features):
        col = rng.normal(0.0, 1.0, size=n)
        if include_volume and j < 3:
            col = 0.7 * (data["original_shape_VoxelVolume"] - np.mean(data["original_shape_VoxelVolume"])) / np.std(data["original_shape_VoxelVolume"]) + 0.5 * col
        if j < 3:
            col[y == 1] += signal_shift
        data[f"rad_feat_{j:02d}"] = col
    return pd.DataFrame(data), y


def test_predict_proba_positive_and_pi_train_effective_across_routes():
    rng = np.random.default_rng(101)
    X, y = _make_imbalanced_radiomics_df(rng, n_neg=64, n_pos=16, include_volume=False)
    train_idx = np.arange(0, 60)
    test_idx = np.arange(60, 80)
    ids = np.array([f"S_{i:03d}" for i in range(len(y))])
    inner = build_inner_splits(y[train_idx], None, n_splits=2, random_state=42, dataset_id="t1")

    # LR and RF expose predict_proba; SVM exposes None
    for clf_name, expect_probs in (("LR", True), ("RF", True), ("SVM", False)):
        for route, sampler in (("R0_NONE", "NONE"), ("R0_CW", "NONE"), ("E1", "SMOTE"), ("E2", "RUS")):
            grid = {"C": [1.0]} if clf_name != "RF" else {"n_estimators": [20], "max_depth": [3], "min_samples_leaf": [2]}
            est = RouteAwareNestedEstimator(
                route=route,
                selector="ANOVA",
                k=4,
                sampler=sampler,
                classifier=clf_name,
                random_state=42,
                param_grid=grid,
                dataset_id="t1",
            ).fit(X.iloc[train_idx], y[train_idx], None, inner, ids[train_idx])
            probs = est.predict_proba_positive(X.iloc[test_idx])
            pi_orig = float(np.mean(y[train_idx] == 1))
            assert est.sampler_metrics_["pi_original_train"] == pytest.approx(pi_orig)
            if route == "R0_NONE":
                assert est.sampler_metrics_["pi_train_effective"] == pytest.approx(pi_orig)
            else:
                assert est.sampler_metrics_["pi_train_effective"] == pytest.approx(0.5)
            if expect_probs:
                assert probs is not None
                assert probs.shape == (len(test_idx),)
                assert np.all(np.isfinite(probs))
                assert np.all((probs >= 0.0) & (probs <= 1.0))
            else:
                assert probs is None


def test_fold_local_prior_shift_preserves_ranking_and_improves_citl_brier():
    rng = np.random.default_rng(2026)
    X, y = _make_imbalanced_radiomics_df(rng, n_neg=170, n_pos=30, n_features=8, signal_shift=1.8, include_volume=False)
    ids = np.array([f"S_{i:03d}" for i in range(len(y))])

    # 2-fold outer CV for speed
    from radiomics_resampling.loaders import DatasetLoader
    splits = list(DatasetLoader.get_outer_cv_splits(X, y, n_splits=2, n_repeats=1, random_state=42, dataset_id="ps_test"))
    cal_agg = SecondaryCalibrationOOFAggregator(n_repeats=1, n_samples=len(y), routes=("R0_NONE", "E1"))

    for rep, fold, tr, te in splits:
        inner = build_inner_splits(y[tr], None, n_splits=2, random_state=42, dataset_id="ps_test", repeat=rep, outer_fold=fold)
        pi_real_fold = float(np.mean(y[tr] == 1))
        for route, samp in (("R0_NONE", "NONE"), ("E1", "SMOTE")):
            est = RouteAwareNestedEstimator(
                route=route,
                selector="ANOVA",
                k=4,
                sampler=samp,
                classifier="LR",
                random_state=42,
                param_grid={"C": [1.0]},
                dataset_id="ps_test",
                repeat_idx=rep,
                outer_fold_idx=fold,
            ).fit(X.iloc[tr], y[tr], None, inner, ids[tr])
            p_raw = est.predict_proba_positive(X.iloc[te])
            assert p_raw is not None
            pi_train = float(est.sampler_metrics_["pi_train_effective"])
            p_ps = p_raw.copy() if route == "R0_NONE" else apply_prior_shift_calibration(p_raw, pi_train, pi_real_fold)
            # Rank invariance within each fold
            assert roc_auc_score(y[te], p_ps) == pytest.approx(roc_auc_score(y[te], p_raw), abs=1e-12)
            assert average_precision_score(y[te], p_ps) == pytest.approx(average_precision_score(y[te], p_raw), abs=1e-12)
            cal_agg.add_fold_probabilities(route, rep, te, y[te], p_raw, p_ps)

    summary = cal_agg.compute_summary()
    e1_info = summary["routes"]["E1"]
    # Prior-shift reduces |CITL|, improves BSS / Brier, and leaves Calibration Slope invariant
    assert abs(e1_info["prior_shift"]["citl"]) < abs(e1_info["raw"]["citl"])
    assert e1_info["recalibration_gain_bss"] > 0.0
    assert e1_info["recalibration_gain_brier"] > 0.0
    assert e1_info["prior_shift"]["cal_slope"] == pytest.approx(e1_info["raw"]["cal_slope"], abs=1e-4)

    # Constant predictions in SecondaryCalibrationOOFAggregator must yield None slope without silent 0
    deg_agg = SecondaryCalibrationOOFAggregator(n_repeats=1, n_samples=10, routes=("R0_NONE",))
    deg_agg.add_fold_probabilities("R0_NONE", 0, np.arange(5), np.array([0, 0, 0, 1, 0]), np.full(5, 0.2), np.full(5, 0.2))
    deg_agg.add_fold_probabilities("R0_NONE", 0, np.arange(5, 10), np.array([0, 0, 1, 0, 0]), np.full(5, 0.2), np.full(5, 0.2))
    deg_sum = deg_agg.compute_summary()
    assert deg_sum["routes"]["R0_NONE"]["raw"]["cal_slope"] is None
    assert deg_sum["routes"]["R0_NONE"]["raw"]["cal_slope_status"] == "ALL_REPEATS_INVALID"


def test_confirmatory_named_contrasts_order_invariant_and_sign_cancellation_rescue():
    rng = np.random.default_rng(77)
    rows = []
    # Opposite signs: SMOTE=+0.03, ROS=+0.01, RUS=-0.04 => global mean near 0, OVERSAMPLING_MINUS_RUS = +0.06
    for ds_idx in range(12):
        noise = rng.normal(0.0, 0.004)
        for sampler, shift in (("SMOTE", 0.03), ("ROS", 0.01), ("RUS", -0.04)):
            rows.append(
                {
                    "dataset_id": f"D{ds_idx:02d}",
                    "cohort_family": f"F{ds_idx:02d}",
                    "sampler": sampler,
                    "Delta_AUPRC": shift + noise + float(rng.normal(0.0, 0.002)),
                    "status": "SUCCESS",
                    "experimental_unit": "dataset",
                }
            )
    df = pd.DataFrame(rows)
    res_std = run_h1_dataset_level_inference(
        df,
        samplers=("SMOTE", "ROS", "RUS"),
        bootstrap_draws=999,
        seed=42,
        multiplicity_policy="HOLM_FOUR_RAW_PVALUES",
    )
    res_perm = run_h1_dataset_level_inference(
        df,
        samplers=("RUS", "SMOTE", "ROS"),
        bootstrap_draws=999,
        seed=42,
        multiplicity_policy="HOLM_FOUR_RAW_PVALUES",
    )
    assert res_std["multiplicity_policy"] == "HOLM_THREE_RAW_PVALUES"
    assert res_std["global"]["estimate"] == pytest.approx(res_perm["global"]["estimate"], abs=1e-12)
    assert res_std["contrasts"]["OVERSAMPLING_MINUS_RUS"]["estimate"] == pytest.approx(
        res_perm["contrasts"]["OVERSAMPLING_MINUS_RUS"]["estimate"], abs=1e-12
    )
    # Global cancels near zero, while OVERSAMPLING_MINUS_RUS detects heterogeneity cleanly
    assert res_std["global"]["raw_p"] > 0.20
    assert res_std["contrasts"]["OVERSAMPLING_MINUS_RUS"]["holm_p"] < 0.01
    assert res_std["sampler_heterogeneity_confirmed"] is True
    # Separate marginal Holm family on per_sampler
    assert "holm_p" in res_std["per_sampler"]["RUS"]
    assert res_std["per_sampler"]["RUS"]["multiplicity_family"] == "PER_SAMPLER_MARGINAL_HOLM_3"
    assert len(res_std["global"]["bootstrap_ci"]) == 2
    assert len(res_std["per_sampler"]["SMOTE"]["bootstrap_ci"]) == 2

    # 2-sampler subset ("SMOTE", "RUS") must also run cleanly
    df2 = df.loc[df["sampler"].isin(["SMOTE", "RUS"])].copy()
    res2 = run_h1_dataset_level_inference(
        df2,
        samplers=("SMOTE", "RUS"),
        bootstrap_draws=999,
        seed=42,
        multiplicity_policy="HOLM_FOUR_RAW_PVALUES",
    )
    assert res2["multiplicity_policy"] == "HOLM_2_RAW_PVALUES"
    assert set(res2["contrasts"]) == {"OVERSAMPLING_MINUS_RUS"}


def _write_compact_config(tmp_path: Path) -> Path:
    cfg = copy.deepcopy(load_experiment_config(str(CONFIG_PATH)))
    cfg["models"]["LR"]["grid"] = {"C": [1.0]}
    cfg["models"]["RF"]["grid"] = {"n_estimators": [20], "max_depth": [3], "min_samples_leaf": [2]}
    cfg["models"]["SVM"]["grid"] = {"C": [1.0], "gamma": ["scale"]}
    cfg["scientific_contract"]["sha256"] = hashlib.sha256(CONTRACT_PATH.read_bytes()).hexdigest()
    out_cfg = tmp_path / "compact_config.yaml"
    out_cfg.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8", newline="\n")
    return out_cfg


def test_run_benchmark_problem3_full_outputs_and_deduplication(tmp_path):
    csv_dir = tmp_path / "csv_datasets"
    csv_dir.mkdir(parents=True, exist_ok=True)
    out_dir = tmp_path / "bench_out"
    compact_cfg = _write_compact_config(tmp_path)

    rng = np.random.default_rng(31415)
    for ds_id, shift in (("DS_A", 0.5), ("DS_B", 0.7), ("DS_C", 0.9), ("DS_D", 7.5)):
        w_std = 0.2 if ds_id == "DS_D" else 1.0
        n_neg, n_pos = 45, 15
        y = np.array([0] * n_neg + [1] * n_pos, dtype=int)
        rng.shuffle(y)
        vol = rng.lognormal(2.0, 0.3, size=len(y))
        vol[y == 1] *= 1.3
        cols = {"original_shape_VoxelVolume": vol}
        for j in range(10):
            col = rng.normal(0.0, w_std, size=len(y))
            if j < 3:
                col[y == 1] += shift
            cols[f"rad_f{j:02d}"] = col
        df_ds = pd.DataFrame(cols)
        df_ds.insert(0, "target", y)
        df_ds.insert(1, "cohort_family", f"FAM_{ds_id}")
        df_ds.to_csv(csv_dir / f"{ds_id}.csv", index=False, lineterminator="\n")

    rc = run_benchmark.main(
        [
            "--config", str(compact_cfg),
            "--project-root", str(REPO_ROOT),
            "--datasets-dir", str(csv_dir),
            "--output-dir", str(out_dir),
            "--selectors", "ANOVA", "ELASTICNET",
            "--k-values", "2", "4",
            "--samplers", "SMOTE", "ROS", "RUS", "ADASYN",
            "--classifiers", "LR", "RF", "SVM",
            "--outer-splits", "2",
            "--outer-repeats", "1",
            "--inner-splits", "2",
            "--bootstrap-draws", "999",
            "--workers", "1",
            "--min-minority-count", "6",
            "--min-imbalance-ratio", "1.5",
        ]
    )
    assert rc == 0
    analysis = json.loads((out_dir / "benchmark_analysis.json").read_text(encoding="utf-8"))
    report_md = (out_dir / "BENCHMARK_REPORT.md").read_text(encoding="utf-8")
    effects_df = pd.read_csv(out_dir / "context_effects.tsv", sep="\t")

    # 1. Holm contrast OVERSAMPLING_MINUS_RUS enabled in Core-3
    core_h1 = analysis["core_h1_inference"]
    assert core_h1["multiplicity_policy"] == "HOLM_THREE_RAW_PVALUES"
    assert "OVERSAMPLING_MINUS_RUS" in core_h1["contrasts"]
    assert "holm_p" in core_h1["per_sampler"]["RUS"]

    # 2. Route-0 contrasts + deduplicated R0_CW - R0_NONE (2 selectors * 2 k * 3 clfs = 12)
    r0 = analysis["route0_contrasts"]
    assert r0["r0_cw_vs_r0_none"]["deduplicated_contexts_per_dataset"] == 12
    assert set(r0["core"]) == {"E1_MINUS_R0_NONE", "E2_MINUS_R0_NONE", "E1_MINUS_R0_CW", "E2_MINUS_R0_CW"}

    # 3. Stratified order effects & feature stability
    strat = analysis["stratified_order_effects"]["core"]
    assert set(strat["by_selector"]) == {"ANOVA", "ELASTICNET"}
    assert set(strat["by_k"]) == {"2", "4"}
    assert set(strat["by_classifier"]) == {"LR", "RF", "SVM"}
    stab = analysis["feature_stability_summary"]["core"]
    assert set(stab["by_route_nogueira"]) == {"R0_NONE", "R0_CW", "E1", "E2"}

    # 4. Secondary calibration audit includes LR & RF, excludes SVM explicitly
    cal = analysis["secondary_calibration_audit"]
    assert cal["applicable"] is True
    assert cal["included_classifiers"] == ["LR", "RF"]
    assert cal["excluded_classifiers"] == ["SVM"]
    assert cal["exclusion_reason_non_probabilistic"] == "NOT_APPLICABLE_NON_PROBABILISTIC_SVC"
    assert "R0_NONE" in cal["core"]["by_route"] and "E2" in cal["core"]["by_route"]

    # 5. Cohort diagnostics & Welch volume safeguard
    ds_diag = analysis["dataset_diagnostics_summary"]
    assert ds_diag["n_volume_evaluated"] == 4
    assert ds_diag["n_no_volume_column_detected"] == 0

    # 6. TSV & Markdown completeness
    for col in (
        "Delta_AUPRC_norm",
        "Delta_ROC_AUC",
        "e1_minus_r0_none_auprc",
        "e2_minus_r0_cw_rocauc",
        "e1_nogueira",
        "e2_nogueira",
        "e1_raw_bss",
        "e1_ps_bss",
    ):
        assert col in effects_df.columns
    for heading in (
        "## 5. Resampling & Class-Weighting vs. Baseline",
        "## 6. Stratified Order Effects",
        "## 7. Feature Selection Stability",
        "## 8. Secondary Probabilistic Calibration Audit",
        "### 8.2 Classifier Calibration Breakdown",
        "## 9. Cohort Diagnostics",
    ):
        assert heading in report_md


def test_run_benchmark_small_n_fallback_and_colab_workbench_cli(tmp_path):
    csv_dir = tmp_path / "csv_small"
    csv_dir.mkdir(parents=True, exist_ok=True)
    out_dir = tmp_path / "bench_small"
    compact_cfg = _write_compact_config(tmp_path)

    rng = np.random.default_rng(999)
    for ds_id in ("DS_1", "DS_2"):
        y = np.array([0] * 36 + [1] * 12, dtype=int)
        rng.shuffle(y)
        cols = {f"f{j}": rng.normal(0.0, 1.0, size=len(y)) + (0.7 * y if j < 2 else 0.0) for j in range(6)}
        df_ds = pd.DataFrame(cols)
        df_ds.insert(0, "target", y)
        df_ds.to_csv(csv_dir / f"{ds_id}.csv", index=False, lineterminator="\n")

    rc = run_benchmark.main(
        [
            "--config", str(compact_cfg),
            "--project-root", str(REPO_ROOT),
            "--datasets-dir", str(csv_dir),
            "--output-dir", str(out_dir),
            "--selectors", "ANOVA",
            "--k-values", "2",
            "--samplers", "SMOTE", "ROS", "RUS",
            "--classifiers", "LR",
            "--outer-splits", "2",
            "--outer-repeats", "1",
            "--inner-splits", "2",
            "--bootstrap-draws", "999",
            "--workers", "1",
            "--min-minority-count", "6",
            "--min-imbalance-ratio", "1.5",
        ]
    )
    assert rc == 0
    analysis = json.loads((out_dir / "benchmark_analysis.json").read_text(encoding="utf-8"))
    assert analysis["core_h1_inference"]["multiplicity_policy"] == "NONE_SINGLE_PRIMARY"
    assert "OVERSAMPLING_MINUS_RUS" in analysis["small_n_fallback_contrasts"]
    assert analysis["dataset_diagnostics_summary"]["n_no_volume_column_detected"] == 2

    parser = colab_workbench.build_parser()
    ns = parser.parse_args(
        ["run-benchmark", "--session", "radiomics_p3_real", "--sync", "--with-radmlbench", "--", "--workers", "2"]
    )
    assert ns.command == "run-benchmark"
    assert ns.session == "radiomics_p3_real"
    assert ns.sync is True
    assert ns.with_radmlbench is True
    assert ns.extra == ["--", "--workers", "2"]
