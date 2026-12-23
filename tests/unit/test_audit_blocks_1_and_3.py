"""Regression tests covering Blocks 1 (Priority 0) and 3 (Priority 2) of the ML audit."""

from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats
from scipy.special import expit

import radiomics_resampling
from radiomics_resampling.analysis import (
    audit_observed_dataset_attrition,
    run_h1_dataset_level_inference,
)
from radiomics_resampling.analysis import h1_provenance
from radiomics_resampling.configuration import (
    canonical_config_sha256,
    load_experiment_config,
    validate_experiment_config,
)
from radiomics_resampling.evaluation.metrics import (
    _compute_discrimination_for_sample,
    _fast_calibration_slope,
    compute_calibration_intercept_and_slope,
    compute_oof_bootstrap_cis,
    compute_paired_oof_bootstrap_delta,
)
from radiomics_resampling.loaders import DatasetLoader, derive_outer_repeat_seed
from radiomics_resampling.preprocessing import FeatureSelector
from radiomics_resampling.preprocessing.selectors import _make_l1_logistic
from radiomics_resampling.training import RouteAwareNestedEstimator, build_inner_splits
from radiomics_resampling.utils import compute_sha256
from radiomics_resampling.validation import recommended_min_minority_count, validate_manifest
from radiomics_resampling.validation.manifest import REQUIRED_COLUMN_ORDER

REPO_ROOT = Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------------------
# Block 1.1: LASSO unpenalized intercept + column-permutation invariance
# ---------------------------------------------------------------------------


def test_lasso_unpenalized_intercept_under_imbalance_and_permutation_invariant():
    model = _make_l1_logistic(0.1, 42)
    assert model.intercept_scaling >= 1e4
    assert model.tol <= 1e-6

    rng = np.random.default_rng(7)
    X = rng.normal(size=(80, 300))
    y = np.array([0] * 72 + [1] * 8, dtype=int)
    X[y == 1, 10:13] += 1.8

    # First path step should not shrink the intercept to 0 under 10% prevalence.
    X_c = X - X.mean(axis=0)
    y_c = y - y.mean()
    lam_max = float(np.max(np.abs(X_c.T @ y_c)) / len(y))
    first_step_model = _make_l1_logistic(float(1.0 / (len(y) * lam_max * 0.95)), 42).fit(X, y)
    assert float(first_step_model.intercept_[0]) < -1.5

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        selector = FeatureSelector("LASSO", k=8, random_state=42).fit(X, y)
    assert not caught

    selected = selector.get_selected_indices()
    assert len(selected) == 8
    assert all(col in selected for col in range(10, 13))

    for perm_seed in (101, 202, 303):
        perm = np.random.default_rng(perm_seed).permutation(300)
        sel_perm = FeatureSelector("LASSO", k=8, random_state=42).fit(X[:, perm], y)
        assert sorted(perm[sel_perm.get_selected_indices()].tolist()) == selected


# ---------------------------------------------------------------------------
# Block 1.2: Within-outer-fold OOF bootstrap and no silent pooled AP fallback
# ---------------------------------------------------------------------------


def test_oof_bootstrap_within_fold_prevents_fold_dropping_and_pooled_fallback():
    rng = np.random.default_rng(42)
    # 5 folds, 2 positives + 8 negatives per fold -> global sampling drops ~47% of folds
    y = np.tile(np.array([0] * 8 + [1] * 2, dtype=int), 5)
    folds = np.repeat(np.arange(5, dtype=int), 10)
    raw_a = rng.normal(loc=0.7 * y, scale=1.0)
    raw_b = raw_a + rng.normal(loc=0.25 * y, scale=0.2)

    ci_res = compute_oof_bootstrap_cis(
        y, raw_a, outer_folds=folds, groups=None, n_bootstrap=300, seed=42
    )
    assert ci_res["method"] == "stratified_bootstrap"
    assert ci_res["resampling_scope"] == "within_outer_fold"
    assert ci_res["dropped_fold_draws"] == 0
    assert ci_res["valid_draws"] == 300

    paired_res = compute_paired_oof_bootstrap_delta(
        y, raw_a, raw_b, outer_folds=folds, groups=None, n_bootstrap=300, seed=42
    )
    assert paired_res["method"] == "stratified_bootstrap"
    assert paired_res["resampling_scope"] == "within_outer_fold"
    assert paired_res["dropped_fold_draws"] == 0
    assert paired_res["valid_draws"] == 300

    # Pure patient clusters contained in each fold (2 pos + 6 neg clusters per fold, size 2)
    y_cl = np.tile(np.repeat(np.array([0] * 6 + [1] * 2, dtype=int), 2), 5)
    folds_cl = np.repeat(np.arange(5, dtype=int), 16)
    groups_cl = np.repeat([f"P_{i:02d}" for i in range(40)], 2)
    raw_cl_a = rng.normal(loc=0.6 * y_cl, scale=1.0)
    raw_cl_b = raw_cl_a + 0.2 * y_cl

    cl_res = compute_oof_bootstrap_cis(
        y_cl, raw_cl_a, outer_folds=folds_cl, groups=groups_cl, n_bootstrap=300, seed=42
    )
    assert cl_res["method"] == "stratified_patient_cluster_bootstrap"
    assert cl_res["resampling_scope"] == "within_outer_fold"
    assert cl_res["dropped_fold_draws"] == 0
    assert cl_res["valid_draws"] == 300

    # _compute_discrimination_for_sample must return (nan, nan) when a fold is missing or single-class
    ap_missing, auc_missing = _compute_discrimination_for_sample(
        y[:20], raw_a[:20], np.zeros(20, dtype=int), expected_folds=np.array([0, 1])
    )
    assert np.isnan(ap_missing) and np.isnan(auc_missing)

    y_single_fold1 = np.array([0, 0, 1, 1, 0, 0, 0, 0])
    folds_single = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    ap_single, auc_single = _compute_discrimination_for_sample(
        y_single_fold1,
        np.linspace(0.1, 0.9, 8),
        folds_single,
        expected_folds=np.array([0, 1]),
    )
    assert np.isnan(ap_single) and np.isnan(auc_single)


# ---------------------------------------------------------------------------
# Block 3.6: Newton-Raphson overshoot in _fast_calibration_slope -> L-BFGS-B fallback
# ---------------------------------------------------------------------------


def test_fast_calibration_slope_newton_overshoot_falls_back_to_lbfgsb():
    r = np.random.default_rng(0)
    y = np.array([0] * 40 + [1] * 10, dtype=int)
    probs = expit(-5.0 + 0.15 * ((y - 0.2) + r.normal(0.0, 0.3, size=50)))
    _, lbfgsb_slope = compute_calibration_intercept_and_slope(y, probs)
    fast_slope = _fast_calibration_slope(y, probs)
    assert np.isfinite(lbfgsb_slope)
    assert fast_slope == pytest.approx(lbfgsb_slope, abs=1e-7)


# ---------------------------------------------------------------------------
# Block 1.3: Telemetry symmetry + key mismatch fix + Bates 2024 scope metadata
# ---------------------------------------------------------------------------


def _load_confirmatory_runner_module():
    script_path = REPO_ROOT / "scripts" / "run_confirmatory_experiment.py"
    spec = importlib.util.spec_from_file_location("run_confirmatory_experiment_mod", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_nested_timing_cache_symmetry_and_confirmatory_runner_summary(tmp_path):
    rng = np.random.default_rng(19)
    y = np.tile([0, 0, 0, 1], 12)
    X = pd.DataFrame(rng.normal(size=(48, 8)), columns=[f"f{i}" for i in range(8)])
    X.loc[y == 1, "f0"] += 1.4
    ids = np.array([f"S_{i:02d}" for i in range(48)])
    splits = build_inner_splits(y, None, n_splits=3, random_state=42, dataset_id="SYM", repeat=0, outer_fold=0)

    est_cached = RouteAwareNestedEstimator(
        "E1", "ANOVA", 4, "RUS", "LR", 42, {"C": [0.1, 1.0]},
        dataset_id="SYM", track_memory=False, cache_inner_fold_prep=True,
    ).fit(X, y, None, splits, ids)
    est_uncached = RouteAwareNestedEstimator(
        "E1", "ANOVA", 4, "RUS", "LR", 42, {"C": [0.1, 1.0]},
        dataset_id="SYM", track_memory=False, cache_inner_fold_prep=False,
    ).fit(X, y, None, splits, ids)

    assert est_cached.timing_["inner_classifier_search_ms"] > 0.0
    assert est_uncached.timing_["inner_classifier_search_ms"] > 0.0
    assert "val_score_ms" in est_cached.audit_[0]["timing"]
    assert "val_score_ms" in est_uncached.audit_[0]["timing"]
    np.testing.assert_array_equal(est_cached.predict_scores(X), est_uncached.predict_scores(X))

    # End-to-end check via run_confirmatory_experiment.execute_context_task
    runner = _load_confirmatory_runner_module()
    config = load_experiment_config(str(REPO_ROOT / "configs" / "confirmatory_experiment.yaml"))
    config["validation"] = {
        "outer_splits": 2,
        "outer_repeats": 2,
        "inner_splits": 2,
        "master_seed": 42,
        "seed_derivation": "HIERARCHICAL_SHA256_CRN_V4",
        "require_grouped_inner_when_grouped_outer": True,
        "invalid_split_policy": "FAIL_DATASET",
    }
    config["models"]["LR"]["grid"] = {"C": [0.1, 1.0]}
    config["privacy"]["key_id"] = "SYN_PSEUDO_V1"

    cache_dir = tmp_path / "cache"
    cache_dir.mkdir(parents=True)
    man_dir = tmp_path / "manifests"
    schema_dir = man_dir / "feature_schemas"
    schema_dir.mkdir(parents=True)

    n_rows = 48
    df_ds = X.copy()
    df_ds.insert(0, "patient_id", [f"P_{i:02d}" for i in range(n_rows)])
    df_ds.insert(1, "target", y)
    csv_path = cache_dir / "DS_TEST.csv"
    df_ds.to_csv(csv_path, index=False, lineterminator="\n")
    ds_sha = compute_sha256(str(csv_path))

    sch_path = schema_dir / "DS_TEST.features.csv"
    sch_path.write_text("feature_name\n" + "\n".join(X.columns) + "\n", encoding="utf-8")
    sch_sha = compute_sha256(str(sch_path))

    row = dict.fromkeys(REQUIRED_COLUMN_ORDER, "SYN_CONF")
    row.update(
        dataset_id="DS_TEST",
        cohort_family="FAM_TEST",
        feature_extraction_family="SYN_RAD",
        n_samples=str(n_rows),
        n_subjects=str(n_rows),
        n_features=str(X.shape[1]),
        n_positives=str(int(np.sum(y == 1))),
        p_over_n_ratio=format(X.shape[1] / n_rows, ".12g"),
        imbalance_ratio="3",
        patient_id_column="patient_id",
        requires_group_kfold="TRUE",
        phase="confirmatory",
        sha256_checksum=ds_sha,
        status="READY",
        target_column="target",
        expected_file_path="DS_TEST.csv",
        feature_schema_path="feature_schemas/DS_TEST.features.csv",
        feature_schema_sha256=sch_sha,
        overlap_status="NOT_APPLICABLE",
        artifact_status="PRESENT_VERIFIED",
    )
    manifest_path = man_dir / "manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=REQUIRED_COLUMN_ORDER)
        writer.writeheader()
        writer.writerow(row)

    pseudo_key = hashlib.sha256(b"syn-unit-pseudo-key-v1").digest()
    rev = {
        "git_object_format": "sha1",
        "git_commit": "0" * 40,
        "git_tree_hash": "a" * 40,
        "git_tags_at_head": ["v2.0.0-test"],
        "git_worktree_status": "CLEAN",
        "git_repository_root": str(tmp_path.resolve()),
    }
    preflight = {
        "config": config,
        "config_sha256": canonical_config_sha256(config),
        "manifest_path": manifest_path,
        "manifest_sha256": compute_sha256(str(manifest_path)),
        "cache_dir": cache_dir,
        "source_revision": rev,
        "source_revision_sha256": h1_provenance.source_revision_sha256(rev),
        "pseudonym_key": pseudo_key,
    }
    cid = runner._confirmatory_config_id("DS_TEST", "ANOVA", 4, "RUS", "LR", config["validation"])
    task = {
        "task_index": 0,
        "dataset_id": "DS_TEST",
        "context": {"sampler": "RUS", "selector": "ANOVA", "k": 4, "classifier": "LR"},
        "config_id": cid,
    }
    res = runner.execute_context_task(
        task=task, preflight=preflight, artifacts_root=tmp_path / "artifacts", run_id="run_test"
    )
    assert res["terminal_status"] == "SUCCESS"
    summary = json.loads(Path(res["summary_path"]).read_text(encoding="utf-8"))
    for route in ("R0_NONE", "R0_CW", "E1", "E2"):
        val = summary["pipeline_runtime"]["by_route"][route]["mean_inner_classifier_search_total_ms"]
        assert isinstance(val, float) and np.isfinite(val) and val > 0.0
        assert summary["oof_repeat0_bootstrap_ci"][route]["resampling_scope"] == "within_outer_fold"
        assert summary["oof_repeat0_bootstrap_ci"][route]["dropped_fold_draws"] == 0
    boot_meta = summary["oof_repeat0_bootstrap_ci"]
    assert boot_meta["scope"] == "CONDITIONAL_REPEAT_0_DESCRIPTIVE_ONLY"
    assert "Bates" in boot_meta["estimand_note"]
    assert boot_meta["E2_minus_E1"]["resampling_scope"] == "within_outer_fold"


# ---------------------------------------------------------------------------
# Block 1.4: Cluster-level nonparametric sensitivity + ADASYN MNAR contingency
# ---------------------------------------------------------------------------


def test_confirmatory_nonparametric_sensitivity_clusters_by_family_and_adasyn_contingency():
    # 40 datasets distributed unevenly across 20 cohort families (1 or 3 datasets per family)
    rows = []
    rng = np.random.default_rng(99)
    family_effects = np.linspace(-0.01, 0.04, 20)
    ds_idx = 0
    expected_fam_means = []
    for fam_idx in range(20):
        fam_size = 3 if fam_idx % 2 == 0 else 1
        fam_ds_means = []
        for _ in range(fam_size):
            ds_id = f"D{ds_idx:02d}"
            ds_idx += 1
            base = float(family_effects[fam_idx]) + float(rng.normal(0.0, 0.002))
            sampler_vals = []
            for sampler in ("SMOTE", "ADASYN", "ROS", "RUS"):
                eff = base + float(rng.normal(0.0, 0.001))
                sampler_vals.append(eff)
                rows.append(
                    {
                        "dataset_id": ds_id,
                        "cohort_family": f"FAM_{fam_idx:02d}",
                        "sampler": sampler,
                        "Delta_AUPRC": eff,
                        "status": "SUCCESS",
                        "experimental_unit": "dataset",
                    }
                )
            fam_ds_means.append(float(np.mean(sampler_vals)))
        expected_fam_means.append(float(np.mean(fam_ds_means)))
    assert ds_idx == 40
    df = pd.DataFrame(rows)
    fam_arr = np.asarray(expected_fam_means, dtype=float)
    exp_wilcoxon_p = float(stats.wilcoxon(fam_arr, zero_method="wilcox").pvalue)
    exp_sign_p = float(stats.binomtest(int(np.sum(fam_arr > 0)), int(np.sum(fam_arr != 0)), 0.5).pvalue)

    ds_means = df.groupby("dataset_id")["Delta_AUPRC"].mean().to_numpy(dtype=float)
    unclustered_wilcoxon_p = float(stats.wilcoxon(ds_means, zero_method="wilcox").pvalue)

    for policy in ("NONE_SINGLE_PRIMARY", "HOLM_FOUR_RAW_PVALUES"):
        res = run_h1_dataset_level_inference(
            df,
            bootstrap_draws=999,
            cluster_by_cohort_family=True,
            cluster_weighting="EQUAL_DATASET",
            multiplicity_policy=policy,
        )
        sens = res["sensitivity"]
        assert sens["unit"] == "cohort_family"
        assert sens["n_units"] == 20
        assert sens["global_wilcoxon_p"] == pytest.approx(exp_wilcoxon_p, abs=1e-12)
        assert sens["global_exact_sign_p"] == pytest.approx(exp_sign_p, abs=1e-12)
        assert abs(sens["global_wilcoxon_p"] - unclustered_wilcoxon_p) > 1e-4

    # Pre-specified ADASYN MNAR contingency helper
    meta = pd.DataFrame(
        {
            "dataset_id": ["D1", "D2", "D3"],
            "n_samples": [200.0, 180.0, 40.0],
            "p_over_n": [2.0, 2.5, 20.0],
            "imbalance_ratio": [2.0, 2.5, 9.0],
        }
    )
    res_adasyn = audit_observed_dataset_attrition(
        meta,
        completed_dataset_ids=["D1", "D2"],
        excluded_dataset_ids=["D3"],
        failure_records=pd.DataFrame(
            [
                {"sampler": "ADASYN", "failure_type": "GeometricResamplingError"},
                {"sampler": "ADASYN", "failure_type": "GeometricResamplingError"},
                {"sampler": "SMOTE", "failure_type": "RuntimeError"},
            ]
        ),
    )
    cont_a = res_adasyn["adasyn_contingency"]
    assert cont_a["triggered"] is True
    assert cont_a["recommended_action"] == "RUN_H1_THREE_SAMPLER_SENSITIVITY_WITHOUT_ADASYN"
    assert cont_a["adasyn_failure_count"] == 2
    assert cont_a["total_sampler_failures"] == 3
    assert cont_a["adasyn_failure_share"] == pytest.approx(2.0 / 3.0)

    res_none = audit_observed_dataset_attrition(
        meta, completed_dataset_ids=["D1", "D2", "D3"], excluded_dataset_ids=[]
    )
    assert res_none["adasyn_contingency"]["triggered"] is False
    assert res_none["adasyn_contingency"]["recommended_action"] == "NO_CONTINGENCY_REQUIRED"

    res_smote = audit_observed_dataset_attrition(
        meta,
        completed_dataset_ids=["D1", "D2"],
        excluded_dataset_ids=["D3"],
        failure_records=pd.DataFrame([{"sampler": "SMOTE", "failure_type": "RuntimeError"}]),
    )
    assert res_smote["adasyn_contingency"]["triggered"] is False
    assert res_smote["adasyn_contingency"]["recommended_action"] == "INSPECT_NON_ADASYN_MNAR_ATTRITION"


# ---------------------------------------------------------------------------
# Block 1.5: Pre-freeze min_minority_count check in manifest & configuration
# ---------------------------------------------------------------------------


def test_manifest_min_minority_count_gate_and_configuration_validation(tmp_path):
    assert recommended_min_minority_count(outer_splits=5, inner_splits=3, min_inner_train_minority=6) == 12
    with pytest.raises(ValueError):
        recommended_min_minority_count(outer_splits=1, inner_splits=3, min_inner_train_minority=6)
    with pytest.raises(ValueError):
        recommended_min_minority_count(outer_splits=True, inner_splits=3, min_inner_train_minority=6)  # type: ignore[arg-type]

    data = tmp_path / "synthetic.csv"
    data.write_text("id,target,x\nA,0,0\nB,1,1\n", encoding="utf-8")
    schema = tmp_path / "features.csv"
    schema.write_text("feature_name\nx\n", encoding="utf-8")
    data_sha = hashlib.sha256(data.read_bytes()).hexdigest()
    sch_sha = hashlib.sha256(schema.read_bytes()).hexdigest()

    rows = []
    for i in range(40):
        row = dict.fromkeys(REQUIRED_COLUMN_ORDER, "SYN")
        n_pos = 8 if i == 0 else (42 if i == 1 else 20)
        row.update(
            dataset_id=f"D{i:03d}",
            cohort_family=f"F{i:03d}",
            n_samples="50",
            n_subjects="50",
            n_features="1",
            n_positives=str(n_pos),
            p_over_n_ratio="0.02",
            imbalance_ratio="1",
            patient_id_column="id",
            requires_group_kfold="FALSE",
            phase="confirmatory",
            status="READY",
            artifact_status="PRESENT_VERIFIED",
            overlap_status="NOT_APPLICABLE",
            expected_file_path=data.name,
            sha256_checksum=data_sha,
            feature_schema_path=schema.name,
            feature_schema_sha256=sch_sha,
        )
        rows.append(row)
    manifest_path = tmp_path / "manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=REQUIRED_COLUMN_ORDER)
        writer.writeheader()
        writer.writerows(rows)

    default_rep = validate_manifest(str(manifest_path), str(tmp_path))
    assert default_rep.is_valid is True
    assert default_rep.insufficient_minority_count == []
    assert default_rep.min_minority_count_enforced is None

    strict_rep = validate_manifest(str(manifest_path), str(tmp_path), min_minority_count=12)
    assert strict_rep.is_valid is False
    assert strict_rep.insufficient_minority_count == ["D000", "D001"]
    assert strict_rep.min_minority_count_enforced == 12

    cfg = load_experiment_config(str(REPO_ROOT / "configs" / "confirmatory_experiment.yaml"))
    assert validate_experiment_config(cfg) == []
    cfg_ok = json.loads(json.dumps(cfg))
    cfg_ok["eligibility"]["min_minority_count"] = 12
    assert validate_experiment_config(cfg_ok) == []

    for bad_val in (0, -1, True, "12"):
        cfg_bad = json.loads(json.dumps(cfg))
        cfg_bad["eligibility"]["min_minority_count"] = bad_val
        issues = validate_experiment_config(cfg_bad)
        assert any("min_minority_count" in msg for msg in issues)


# ---------------------------------------------------------------------------
# Block 3.8: Unified SHA-256 SeedSequence derivation for grouped outer CV
# ---------------------------------------------------------------------------


def test_outer_repeat_seed_sha256_derivation_is_collision_free_and_grouped():
    s_42_r1 = derive_outer_repeat_seed(42, repeat=1)
    s_142_r0 = derive_outer_repeat_seed(142, repeat=0)
    assert s_42_r1 != s_142_r0
    assert derive_outer_repeat_seed(42, repeat=0, dataset_id="DS_A") == derive_outer_repeat_seed(
        42, repeat=0, dataset_id="DS_A"
    )
    assert derive_outer_repeat_seed(42, repeat=0, dataset_id="DS_A") != derive_outer_repeat_seed(
        42, repeat=0, dataset_id="DS_B"
    )

    n_groups = 30
    X = pd.DataFrame(np.random.default_rng(1).normal(size=(n_groups * 2, 4)), columns=list("abcd"))
    y = np.repeat(np.array([0] * 20 + [1] * 10, dtype=int), 2)
    groups = np.repeat(np.array([f"G_{i:02d}" for i in range(n_groups)]), 2)

    splits_a1 = list(
        DatasetLoader.get_outer_cv_splits(X, y, groups=groups, n_splits=5, n_repeats=2, random_state=42, dataset_id="DS_A")
    )
    splits_a2 = list(
        DatasetLoader.get_outer_cv_splits(X, y, groups=groups, n_splits=5, n_repeats=2, random_state=42, dataset_id="DS_A")
    )
    splits_b = list(
        DatasetLoader.get_outer_cv_splits(X, y, groups=groups, n_splits=5, n_repeats=2, random_state=42, dataset_id="DS_B")
    )
    for (ra1, fa1, tr1, te1), (ra2, fa2, tr2, te2) in zip(splits_a1, splits_a2):
        assert (ra1, fa1) == (ra2, fa2)
        np.testing.assert_array_equal(tr1, tr2)
        np.testing.assert_array_equal(te1, te2)
        assert set(groups[tr1]).isdisjoint(groups[te1])
        assert set(np.unique(y[te1])) == {0, 1}
    assert any(not np.array_equal(te_a, te_b) for (_, _, _, te_a), (_, _, _, te_b) in zip(splits_a1, splits_b))


# ---------------------------------------------------------------------------
# Block 3.7: README.md and package docstring aligned with v4
# ---------------------------------------------------------------------------


def test_docs_and_package_docstring_match_v4_calibration_free():
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    assert "--calibrators PLATT" not in readme
    assert "CALIBRATION_FREE" in readme

    doc = radiomics_resampling.__doc__ or ""
    assert "CALIBRATION_FREE" in doc
    assert "NO_TOST_FOR_H1" in doc
