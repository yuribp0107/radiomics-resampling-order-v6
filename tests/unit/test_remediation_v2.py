"""Comprehensive regression tests for the v2 methodological and architectural remediation."""

from __future__ import annotations

import base64
import copy
import csv
import hashlib
import itertools
import json
import os
import platform
import tracemalloc
import warnings
import zipfile
from importlib.metadata import version as pkg_version
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

from radiomics_resampling.analysis import (
    ConfirmatoryInferenceError,
    aggregate_h1_context_effects,
    audit_observed_dataset_attrition,
    h1_provenance,
    load_dataset_effects_from_summaries,
    run_h1_dataset_level_inference,
    run_h1_three_sampler_sensitivity,
)
from radiomics_resampling.calibration import CalibrationFitError, PostScoreCalibrator
from radiomics_resampling.calibration.calibrators import _PlattSigmoidMapping
from radiomics_resampling.configuration import (
    canonical_config_sha256,
    confirmatory_configuration_issues,
    load_experiment_config,
    validate_experiment_config,
)
from radiomics_resampling.evaluation import (
    ConcatenatedOOFAggregator,
    FoldAwareOOFAggregator,
    compute_calibration_intercept_and_slope,
    compute_fold_aware_oof_metrics,
    compute_metrics,
    perform_tost_equivalence,
    require_identical_baseline_digests,
)
from radiomics_resampling.loaders import DatasetLoader
from radiomics_resampling.models import ClassifierFactory
from radiomics_resampling.preprocessing import FeatureSelector
from radiomics_resampling.scientific_contract import (
    OrderEffectError,
    assert_order_sampler_eligible,
    collapse_legacy_baseline_predictions,
    contract_approval_issues,
    improvement_delta,
    load_scientific_contract,
    validate_scientific_contract,
)
from radiomics_resampling.training import (
    InvalidNestedCVError,
    RouteAwareNestedEstimator,
    build_inner_splits,
)
from radiomics_resampling.utils import (
    GeometricResamplingError,
    IsotonicForbiddenError,
    compute_sha256,
    measure_hpc_resources,
)
from radiomics_resampling.validation.environment import validate_active_environment
from radiomics_resampling.validation.linkage import build_exact_linkage_artifact, validate_linkage_payload
from radiomics_resampling.validation.lock_artifacts import LockArtifactError, artifact_record
from radiomics_resampling.validation.manifest import REQUIRED_COLUMN_ORDER, validate_manifest
from radiomics_resampling.validation.slurm import SlurmReadinessError, validate_sacct_array_completion
from scripts import run_confirmatory_experiment, run_pilot_engineering


REPO_ROOT = Path(__file__).resolve().parents[2]
CONTRACT_SRC = REPO_ROOT / "configs" / "scientific_contract.yaml"
CONFIG_SRC = REPO_ROOT / "configs" / "confirmatory_experiment.yaml"

REVISION = {
    "git_repository_root": "",
    "git_object_format": "sha1",
    "git_commit": "a" * 40,
    "git_tree_hash": "b" * 40,
    "git_tags_at_head": ["v2.0.0-synthetic"],
    "git_worktree_status": "CLEAN",
    "git_staged_paths": [],
    "git_modified_paths": [],
    "git_untracked_paths": [],
    "git_required_tracked_paths": [],
}


def _build_approved_contract_and_config(
    tmp_path: Path,
    *,
    gsd_decision: str = "EXPLORATORY_APPROVED",
    calibration_mode: str = "CALIBRATION_FREE",
) -> tuple[dict, dict, Path, Path, bytes, bytes]:
    contract = copy.deepcopy(yaml.safe_load(CONTRACT_SRC.read_text(encoding="utf-8")))
    config = copy.deepcopy(yaml.safe_load(CONFIG_SRC.read_text(encoding="utf-8")))

    gsd_status_map = {
        "EXPLORATORY_APPROVED": "EXPLORATORY_APPROVED",
        "CONFIRMATORY_AFTER_VALIDATION": "APPROVED",
        "OMIT": "OMIT",
    }
    for dec_id, spec in contract["decisions"].items():
        spec["status"] = "APPROVED"
        spec["approved_option"] = spec["recommended_option"]
    contract["decisions"]["gsd_analysis_status"]["approved_option"] = gsd_decision
    contract["decisions"]["calibrator"]["approved_option"] = "NONE_CALIBRATION_FREE"
    contract["decisions"]["calibration_contrasts"]["approved_option"] = (
        "SECONDARY_ANALYTIC_PRIOR_SHIFT_LR_RF"
    )
    contract["decisions"]["pilot_result_use"]["approved_option"] = (
        "NO_PILOT_SPLIT_ALL_ELIGIBLE_DATASETS"
    )
    contract["decisions"]["dataset_family_clustering"]["approved_option"] = (
        "INDEPENDENT_DATASETS_EXCLUDE_OVERLAP"
    )
    contract["contract_status"] = "APPROVED"

    hierarchy = contract["hypothesis_hierarchy"]
    hierarchy["primary_family_decision"] = "APPROVED"
    hierarchy["multiplicity_proposal"]["status"] = "APPROVED"
    hierarchy["contextual_multidimensional_proposal"]["status"] = "APPROVED"
    hierarchy["contextual_multidimensional_proposal"]["gsd"]["status"] = gsd_status_map[
        gsd_decision
    ]
    hierarchy["practical_relevance"]["status"] = "NOT_ASSESSABLE_APPROVED"
    hierarchy["practical_relevance"]["threshold"] = None

    contract_path = tmp_path / "configs" / "scientific_contract.yaml"
    contract_path.parent.mkdir(parents=True, exist_ok=True)
    contract_path.write_text(
        yaml.safe_dump(contract, sort_keys=False), encoding="utf-8", newline="\n"
    )

    # Real active-venv environment lock inside tmp_path
    req_path = tmp_path / "requirements" / "cand.txt"
    req_path.parent.mkdir(parents=True, exist_ok=True)
    req_path.write_text(f"numpy=={pkg_version('numpy')}\n", encoding="utf-8")
    lock_payload = {
        "lock_format": "radiomics-resampling-environment-lock-v1",
        "schema_version": 1,
        "approval_status": "APPROVED",
        "recreation_status": "PASSED_CLEAN_RECREATION",
        "candidate_requirements_file": "requirements/cand.txt",
        "candidate_requirements_sha256": compute_sha256(str(req_path)),
        "platform_policy": {
            "implementation": platform.python_implementation(),
            "python_version": platform.python_version(),
        },
        "mandatory_packages": {
            dist: {
                "version": pkg_version(dist),
                "artifact_sha256": ["a" * 64],
            }
            for dist in ("numpy", "pandas", "scipy", "scikit-learn", "imbalanced-learn", "pyyaml", "psutil")
        },
    }
    lock_path = tmp_path / "requirements" / "confirmatory-environment.lock.json"
    lock_path.write_text(json.dumps(lock_payload, indent=2), encoding="utf-8")

    pseudo_key = b"P" * 32
    link_key = b"L" * 32

    approval_path = tmp_path / "governance" / "approval_record.json"
    approval_path.parent.mkdir(parents=True, exist_ok=True)
    approval_payload = {
        "h1_freeze": {
            "schema_version": 1,
            "status": "APPROVED",
            "approved_at_utc": "2026-11-19T12:00:00Z",
            "approver_roles": ["PI", "STATISTICAL_AUTHORITY"],
            "calibration_mode": calibration_mode,
            "selection_sha256": "0" * 64,
        }
    }
    approval_path.write_text(json.dumps(approval_payload, indent=2), encoding="utf-8")

    config["scientific_contract"]["approval_status"] = "APPROVED"
    config["scientific_contract"]["sha256"] = compute_sha256(str(contract_path))
    config["governance"] = {
        "scientific_decision_status": "APPROVED",
        "approval_record_path": "governance/approval_record.json",
        "approval_record_sha256": compute_sha256(str(approval_path)),
        "approver_roles": ["PI", "STATISTICAL_AUTHORITY"],
        "approved_at_utc": "2026-11-19T12:00:00Z",
    }
    config["models"]["XGB"]["inclusion"] = "EXCLUDED"
    config["calibration"] = {
        "mode": calibration_mode,
        "enabled": False,
        "endpoint_role": "SECONDARY_ANALYTIC_PRIOR_SHIFT",
        "secondary_analytic_prior_shift": {
            "enabled": True,
            "method": "FOLD_LOCAL_ANALYTIC_PRIOR_SHIFT_ZERO_TRAINING",
            "included_classifiers": ["LR", "RF"],
            "excluded_classifiers": ["SVM"],
            "exclusion_reason": "NOT_APPLICABLE_NON_PROBABILISTIC_SVC",
            "stratos_ridge_lambda": 0.10,
            "stratos_small_sample_n_pos_threshold": 20,
        },
    }
    config["preprocessing"].update(
        {
            "constant_feature_policy": "DROP_INNER_TRAIN_ONLY",
            "near_zero_variance_policy": "KEEP",
            "feature_schema_policy": "REQUIRE_EXACT_ORDERED_SCHEMA",
            "harmonization_policy": "NONE_PRESPECIFIED",
        }
    )
    config["eligibility"].update(
        {
            "pilot_rerun_eligibility_policy": "NO_PILOT_SPLIT_ALL_ELIGIBLE_DATASETS",
            "dataset_exclusion_policy": "ALLOW_APPROVED_PRE_FREEZE_EXCLUSIONS",
            "overlap_policy": "EXCLUDE_MATCHES",
            "dataset_family_definition": "INDEPENDENT_DATASETS_EXCLUDE_OVERLAP",
            "related_dataset_rule": "EXCLUDE_MATCHES",
        }
    )
    config["inference"]["practical_relevance_status"] = "NOT_ASSESSABLE_APPROVED"
    config["inference"]["practical_relevance_threshold"] = None
    config["inference"]["contextual_analysis"]["status"] = "APPROVED"
    config["inference"]["contextual_analysis"]["gsd_status"] = gsd_status_map[gsd_decision]
    config["reproducibility"]["dependency_lock"] = "requirements/confirmatory-environment.lock.json"
    config["reproducibility"]["dependency_lock_sha256"] = compute_sha256(str(lock_path))
    config["reproducibility"]["dependency_lock_approval"] = "APPROVED"
    config["privacy"].update(
        {
            "key_id": "SYN_PROD_KEY_V1",
            "key_sha256": hashlib.sha256(pseudo_key).hexdigest(),
            "linkage_key_id": "SYN_LINK_KEY_V1",
            "linkage_key_sha256": hashlib.sha256(link_key).hexdigest(),
        }
    )
    config_path = tmp_path / "configs" / "confirmatory_experiment.yaml"
    config_path.write_text(
        yaml.safe_dump(config, sort_keys=False), encoding="utf-8", newline="\n"
    )
    return contract, config, contract_path, config_path, pseudo_key, link_key


# ---------------------------------------------------------------------------
# Block 1: Governance unblocked + Contract <-> Config cross-validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "gsd_decision,calibration_mode",
    [
        ("EXPLORATORY_APPROVED", "CALIBRATION_FREE"),
        ("OMIT", "CALIBRATION_FREE"),
    ],
)
def test_approved_contract_and_config_have_zero_deadlocks(
    tmp_path, gsd_decision, calibration_mode
):
    contract, config, _, _, _, _ = _build_approved_contract_and_config(
        tmp_path,
        gsd_decision=gsd_decision,
        calibration_mode=calibration_mode,
    )
    assert contract_approval_issues(contract) == []
    assert confirmatory_configuration_issues(config, str(tmp_path)) == []


def test_contract_and_config_cross_validation_and_type_safety(tmp_path):
    contract, config, contract_path, _, _, _ = _build_approved_contract_and_config(tmp_path)

    # 1. recommended_option not in options must fail
    bad_contract = copy.deepcopy(contract)
    bad_contract["decisions"]["dataset_family_clustering"]["recommended_option"] = "BAD_OPTION"
    assert any("recommended_option" in issue for issue in validate_scientific_contract(bad_contract))

    # 2. _string_set rejects scalar/None in both contract & config
    bad_scalar_contract = copy.deepcopy(contract)
    bad_scalar_contract["claims"]["prohibited"] = "NOT_A_LIST"
    assert any("lista" in issue for issue in validate_scientific_contract(bad_scalar_contract))

    bad_scalar_cfg = copy.deepcopy(config)
    bad_scalar_cfg["search_space"]["selectors"] = "ANOVA"
    assert any("lista" in issue for issue in validate_experiment_config(bad_scalar_cfg))

    # 3. Contract <-> Config mismatches must fail
    cfg_alpha = copy.deepcopy(config)
    cfg_alpha["inference"]["alpha"] = 0.01
    assert any("alpha" in issue for issue in confirmatory_configuration_issues(cfg_alpha, str(tmp_path)))

    cfg_xgb = copy.deepcopy(config)
    cfg_xgb["models"]["XGB"]["inclusion"] = "INCLUDED"
    assert any("XGB=EXCLUDED" in issue for issue in confirmatory_configuration_issues(cfg_xgb, str(tmp_path)))

    cfg_cal = copy.deepcopy(config)
    cfg_cal["calibration"]["mode"] = "PLATT"
    assert any("CALIBRATION_FREE" in issue for issue in confirmatory_configuration_issues(cfg_cal, str(tmp_path)))

    cfg_gsd = copy.deepcopy(config)
    cfg_gsd["inference"]["contextual_analysis"]["gsd_status"] = "OMIT"
    assert any("gsd_status" in issue for issue in confirmatory_configuration_issues(cfg_gsd, str(tmp_path)))

    cfg_overlap = copy.deepcopy(config)
    cfg_overlap["eligibility"]["overlap_policy"] = "HIERARCHICAL_COHORT_FAMILY"
    cfg_overlap["eligibility"]["related_dataset_rule"] = "HIERARCHICAL_COHORT_FAMILY"
    assert any(
        "EXCLUDE_MATCHES" in issue
        for issue in confirmatory_configuration_issues(cfg_overlap, str(tmp_path))
    )

    # Mixed model is removed from the contract -> APPROVED mixed_model in config must fail
    _, cfg_omit, _, _, _, _ = _build_approved_contract_and_config(tmp_path / "omit_case")
    cfg_omit["inference"]["mixed_model"] = {"scientific_approval": "APPROVED"}
    assert any(
        "no está autorizado" in issue
        for issue in confirmatory_configuration_issues(cfg_omit, str(tmp_path / "omit_case"))
    )


# ---------------------------------------------------------------------------
# Block 2: Selectors (ANOVA +inf, MI no zero-padding & permutation, LASSO fallback & trace)
# ---------------------------------------------------------------------------


def test_anova_keeps_posinf_perfect_separator_at_rank_1_without_warnings():
    rng = np.random.default_rng(12)
    y = np.array([0] * 20 + [1] * 10)
    X = np.column_stack(
        [
            rng.normal(size=(30, 3)),
            y.astype(float) * 5.0,  # perfect class separation -> f_classif returns +inf
            rng.normal(size=(30, 2)),
        ]
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        sel = FeatureSelector("ANOVA", k=2, random_state=42).fit(X, y)
    assert not caught
    assert 3 in sel.get_selected_indices()
    assert np.isposinf(sel.selector_.scores_[3])


def test_mi_never_pads_zero_scores_and_is_permutation_invariant():
    rng = np.random.default_rng(77)
    y = np.array([0] * 30 + [1] * 10)
    # 3 pure signal features + 12 constant features -> at most 3 features have MI > 0
    signal = np.column_stack([y * 2.0 + rng.normal(0, 0.1, size=40) for _ in range(3)])
    const = np.ones((40, 12))
    X_sparse = np.hstack([const, signal])
    sel_sparse = FeatureSelector("MI", k=10, random_state=42).fit(X_sparse, y)
    assert sel_sparse.effective_k_ == sel_sparse.n_nonzero_candidates_ <= 3
    assert set(sel_sparse.get_selected_indices()).issubset({12, 13, 14})
    assert all(sel_sparse.selector_.scores_[idx] > 0.0 for idx in sel_sparse.get_selected_indices())

    # Permutation invariance in n=40, p=100, k=64
    X = rng.normal(size=(40, 100))
    X[y == 1, :8] += 1.8
    sel = FeatureSelector("MI", k=64, random_state=42).fit(X, y)
    assert sel.effective_k_ == min(64, sel.n_nonzero_candidates_)
    assert all(sel.selector_.scores_[idx] > 0.0 for idx in sel.get_selected_indices())
    perm = rng.permutation(100)
    sel_perm = FeatureSelector("MI", k=64, random_state=42).fit(X[:, perm], y)
    assert sorted(perm[sel_perm.get_selected_indices()].tolist()) == sel.get_selected_indices()


def test_lasso_relaxed_fallback_direction_and_effective_k_traceability(monkeypatch):
    import radiomics_resampling.preprocessing.selectors as sel_mod

    rng = np.random.default_rng(55)
    X = rng.normal(size=(50, 20))
    y = np.array([0] * 35 + [1] * 15)
    X[y == 1, 0] += 1.5

    real_make = sel_mod._make_l1_logistic
    calls: list[float] = []

    class _ZeroModel:
        coef_ = np.zeros((1, 20))

        def fit(self, X_in, y_in):
            return self

    def fake_make(c_value, random_state):
        calls.append(float(c_value))
        if len(calls) <= 24:
            return _ZeroModel()
        return real_make(c_value, random_state)

    monkeypatch.setattr(sel_mod, "_make_l1_logistic", fake_make)
    sel = FeatureSelector("LASSO", k=4, random_state=42).fit(X, y)
    assert sel.fallback_used_ is True
    assert sel.fallback_c_ is not None
    assert sel.fallback_c_ > calls[-2]  # strictly more relaxed than lambdas[-1]

    # RouteAwareNestedEstimator traces requested_k, effective_k_, n_nonzero_candidates_
    monkeypatch.undo()
    X_df = pd.DataFrame(rng.normal(size=(36, 40)), columns=[f"f{i}" for i in range(40)])
    y_vec = np.array([0] * 24 + [1] * 12)
    X_df.loc[y_vec == 1, "f0"] += 2.0
    ids = np.array([f"ID_{i:02d}" for i in range(36)])
    splits = build_inner_splits(y_vec, None, 3, 42)
    for route, sampler in (("E1", "RUS"), ("E2", "RUS")):
        est = RouteAwareNestedEstimator(
            route, "LASSO", 32, sampler, "LR", 42, {"C": [1.0]}
        ).fit(X_df, y_vec, None, splits, ids)
        sm = est.sampler_metrics_
        assert sm["requested_k"] == 32
        assert sm["effective_k_"] == len(est.selected_indices_)
        assert 1 <= sm["effective_k_"] <= sm["n_nonzero_candidates_"]


# ---------------------------------------------------------------------------
# Block 3: Calibration, inverted minority class, Platt non-negative slope, AUTO leak
# ---------------------------------------------------------------------------


def test_isotonic_blocks_inverted_minority_when_y1_is_majority():
    rng = np.random.default_rng(9)
    # y=1 is majority (50 positives, only 15 negatives < 30!)
    y = np.array([1] * 50 + [0] * 15)
    scores = rng.normal(size=len(y))
    splits = list(StratifiedKFold(3, shuffle=True, random_state=42).split(scores, y))
    cal = PostScoreCalibrator("ISOTONIC", cv_splits=3, isotonic_min_fit_positives=30)
    with pytest.raises(IsotonicForbiddenError, match="clase minoritaria"):
        cal.fit_scores(scores, y, splits)
    assert cal.min_fit_minority_ < 30


def test_platt_nonnegative_slope_and_auto_cross_leakage_block():
    rng = np.random.default_rng(19)
    y = np.array([0] * 48 + [1] * 12)
    scores = np.where(y == 1, rng.normal(2.0, 0.5, 60), rng.normal(-2.0, 0.5, 60))

    # Inverted scores must not yield negative Platt slope
    mapping = _PlattSigmoidMapping.fit(-scores, y)
    assert mapping.slope >= 0.0

    # AUTO blocked without independent calibration set
    splits = list(StratifiedKFold(3, shuffle=True, random_state=42).split(scores, y))
    with pytest.raises(CalibrationFitError, match="bloqueado"):
        PostScoreCalibrator("AUTO", cv_splits=3).fit_scores(scores, y, splits)

    # AUTO allowed with genuinely independent calibration splits
    cal_splits = list(StratifiedKFold(3, shuffle=True, random_state=999).split(scores, y))
    cal_ind = PostScoreCalibrator("AUTO", cv_splits=3).fit_scores(
        scores,
        y,
        cal_splits,
        independent_calibration_set=True,
        source_cv_splits=splits,
    )
    assert cal_ind.selected_method_ == "PLATT"

    # AUTO still blocked if source_cv_splits == calibration_splits even with flag
    with pytest.raises(CalibrationFitError, match="mismas particiones"):
        PostScoreCalibrator("AUTO", cv_splits=3).fit_scores(
            scores,
            y,
            splits,
            independent_calibration_set=True,
            source_cv_splits=splits,
        )

    # Calibration-free v4 RouteAwareNestedEstimator does not accept a calibrator parameter
    with pytest.raises(TypeError):
        RouteAwareNestedEstimator(
            "R0_NONE", "ANOVA", 4, "NONE", "LR", calibrator="AUTO", random_state=42, param_grid={"C": [1.0]}
        )


def test_inner_splits_integrity_and_small_cohort_fold_standardized_calibration():
    rng = np.random.default_rng(23)
    for n in (60, 120):
        n_pos = n // 4
        y = np.array([0] * (n - n_pos) + [1] * n_pos)
        X = pd.DataFrame(rng.normal(size=(n, 10)), columns=[f"f{i}" for i in range(10)])
        X.loc[y == 1, "f0"] += 1.4
        ids = np.array([f"C_{i:03d}" for i in range(n)])
        inner = build_inner_splits(y[: n - 12], None, n_splits=3, random_state=42)
        for clf in ("LR", "SVM"):
            grid = {"C": [0.1, 1.0]} if clf == "LR" else {"C": [0.1, 1.0], "gamma": ["scale"]}
            est = RouteAwareNestedEstimator(
                "E1", "ANOVA", 4, "SMOTE", clf, 42, grid,
                cache_inner_fold_prep=True, track_memory=False,
            ).fit(X.iloc[: n - 12], y[: n - 12], None, inner, ids[: n - 12])
            raw = est.predict_scores(X.iloc[n - 12 :])
            assert np.all(np.isfinite(raw))
            assert est.n_inner_splits_ == 3
            assert est.inner_stability_nogueira_ is not None
            raw_tr = est.predict_scores(X.iloc[: n - 12])
            cal_standalone = PostScoreCalibrator("PLATT", cv_splits=3).fit_scores(
                raw_tr, y[: n - 12], inner, sample_ids=ids[: n - 12]
            )
            cal_te = cal_standalone.predict(raw)
            assert np.all((cal_te >= 0.0) & (cal_te <= 1.0))
            assert cal_standalone.calibrated_model_.slope >= 0.0

    # Incomplete inner_splits coverage fails before tuning
    bad_splits = [
        (np.arange(16, 48), np.arange(0, 15)),  # missing index 15
        (np.arange(0, 32), np.arange(32, 48)),
    ]
    y48 = np.tile([0, 0, 0, 1], 12)
    X48 = pd.DataFrame(rng.normal(size=(48, 6)), columns=[f"f{i}" for i in range(6)])
    with pytest.raises(InvalidNestedCVError, match="mutuamente disjuntos"):
        RouteAwareNestedEstimator(
            "R0_NONE", "ANOVA", 3, "NONE", "LR", 42, {"C": [1.0]}
        ).fit(X48, y48, None, bad_splits, [f"I{i}" for i in range(48)])


# ---------------------------------------------------------------------------
# Block 4: cohort_family propagation & H1 inference robustness
# ---------------------------------------------------------------------------


def test_h1_inference_cohort_family_required_and_cluster_weighting_and_small_clusters():
    rng = np.random.default_rng(777)
    # Unequal family sizes across 40 datasets: 10 size-1, 6 size-2, 4 size-3, 1 size-6 -> 21 families (wait: 10+12+12+6=40)
    family_labels = (
        [f"F_S1_{i}" for i in range(10)]
        + [f"F_S2_{i // 2}" for i in range(12)]
        + [f"F_S3_{i // 3}" for i in range(12)]
        + ["F_S6"] * 6
    )
    rows = []
    for d in range(40):
        fam = family_labels[d]
        fam_shift = 0.05 if fam == "F_S6" else -0.005
        for s in ("SMOTE", "ADASYN", "ROS", "RUS"):
            rows.append(
                {
                    "dataset_id": f"D{d:02d}",
                    "cohort_family": fam,
                    "sampler": s,
                    "Delta_AUPRC": float(fam_shift + rng.normal(0, 0.01)),
                    "status": "SUCCESS",
                    "experimental_unit": "dataset",
                }
            )
    df = pd.DataFrame(rows)

    # Fail closed if cluster_by_cohort_family=True but cohort_family is missing
    with pytest.raises(ConfirmatoryInferenceError, match="cohort_family"):
        run_h1_dataset_level_inference(
            df.drop(columns=["cohort_family"]),
            bootstrap_draws=999,
            cluster_by_cohort_family=True,
        )

    res_ef = run_h1_dataset_level_inference(
        df, bootstrap_draws=999, cluster_by_cohort_family=True, cluster_weighting="EQUAL_FAMILY"
    )
    res_ed = run_h1_dataset_level_inference(
        df, bootstrap_draws=999, cluster_by_cohort_family=True, cluster_weighting="EQUAL_DATASET"
    )
    assert res_ef["n_clusters"] == 21
    assert res_ed["cluster_weighting"] == "EQUAL_DATASET"
    # EQUAL_DATASET global estimate matches unweighted mean over all 40 datasets
    expected_ed_mean = float(df.groupby("dataset_id")["Delta_AUPRC"].mean().mean())
    assert res_ed["global"]["estimate"] == pytest.approx(expected_ed_mean, abs=1e-12)
    assert abs(res_ef["global"]["estimate"] - res_ed["global"]["estimate"]) > 0.002

    # 5 clusters -> occasional all-same bootstrap draw (<5%) succeeds without crash
    df_5 = df.copy()
    df_5["cohort_family"] = [f"G{d // 8}" for d in range(40) for _ in range(4)]
    res_5 = run_h1_dataset_level_inference(
        df_5,
        bootstrap_draws=2000,
        seed=42,
        cluster_by_cohort_family=True,
        multiplicity_policy="HOLM_FOUR_RAW_PVALUES",
    )
    assert res_5["n_clusters"] == 5

    # 3 clusters -> >5% degenerate draws fail closed
    df_3 = df.copy()
    df_3["cohort_family"] = [f"G{d % 3}" for d in range(40) for _ in range(4)]
    with pytest.raises(ConfirmatoryInferenceError, match="5%"):
        run_h1_dataset_level_inference(
            df_3,
            bootstrap_draws=1999,
            seed=42,
            cluster_by_cohort_family=True,
            multiplicity_policy="HOLM_FOUR_RAW_PVALUES",
        )


# ---------------------------------------------------------------------------
# Block 5: ROS, baseline digests, metrics, and validators
# ---------------------------------------------------------------------------


def test_ros_family_and_validators_and_metrics_fixes(tmp_path):
    # 1. ROS pooled family guard
    with pytest.raises(OrderEffectError, match="RANDOM_OVERSAMPLING"):
        assert_order_sampler_eligible("ROS", "SYNTHETIC_GEOMETRIC")
    assert_order_sampler_eligible("ROS", "RANDOM_OVERSAMPLING")

    # 2. Collapse baseline float closeness + reject NaN
    arr = np.array([0.1, 0.2, 0.3])
    collapsed = collapse_legacy_baseline_predictions("NONE", arr, arr + 1e-13)
    assert collapsed.shape == (3,)
    with pytest.raises(Exception):
        collapse_legacy_baseline_predictions("NONE", [np.nan, 0.1], [np.nan, 0.1])

    # 3. SVC zero FutureWarnings
    with warnings.catch_warnings(record=True) as caught_svc:
        warnings.simplefilter("always")
        clf = ClassifierFactory.get_classifier("SVM")
        clf.fit(np.random.default_rng(1).normal(size=(16, 4)), np.array([0, 1] * 8))
    assert not [w for w in caught_svc if issubclass(w.category, FutureWarning)]

    # 4. abi3 support in lock_artifacts
    whl_ok = tmp_path / "demo_pkg-1.0.0-cp310-abi3-any.whl"
    with zipfile.ZipFile(whl_ok, "w") as zf:
        zf.writestr("demo_pkg-1.0.0.dist-info/METADATA", "Metadata-Version: 2.1\nName: demo-pkg\nVersion: 1.0.0\n")
    rec = artifact_record(
        whl_ok,
        expected_name="demo-pkg",
        expected_version="1.0.0",
        source="local",
        platform_policy={"python_version": "3.12.2", "implementation": "CPython"},
    )
    assert rec["abi_tag"] == "abi3"
    whl_bad = tmp_path / "demo_pkg-1.0.0-cp313-abi3-any.whl"
    with zipfile.ZipFile(whl_bad, "w") as zf:
        zf.writestr("demo_pkg-1.0.0.dist-info/METADATA", "Metadata-Version: 2.1\nName: demo-pkg\nVersion: 1.0.0\n")
    with pytest.raises(LockArtifactError, match="incompatible"):
        artifact_record(
            whl_bad,
            expected_name="demo-pkg",
            expected_version="1.0.0",
            source="local",
            platform_policy={"python_version": "3.12.2", "implementation": "CPython"},
        )

    # 5. environment.py missing lock with require_approved=False returns issues instead of raising
    cfg = load_experiment_config(str(CONFIG_SRC))
    cfg["reproducibility"]["dependency_lock"] = "requirements/does_not_exist.json"
    env_rep = validate_active_environment(cfg, str(tmp_path), require_approved=False)
    assert not env_rep.is_valid
    assert env_rep.issues

    # 5b. environment.py flags missing artifact_sha256 on INCLUDED XGB when require_approved=True
    req_dir = tmp_path / "requirements"
    req_dir.mkdir(parents=True, exist_ok=True)
    req_xgb = req_dir / "cand_xgb.txt"
    req_xgb.write_text(f"numpy=={pkg_version('numpy')}\n", encoding="utf-8")
    lock_xgb_path = req_dir / "xgb_missing_sha.lock.json"
    lock_xgb_path.write_text(
        json.dumps(
            {
                "lock_format": "radiomics-resampling-environment-lock-v1",
                "schema_version": 1,
                "approval_status": "APPROVED",
                "recreation_status": "PASSED_CLEAN_RECREATION",
                "candidate_requirements_file": "requirements/cand_xgb.txt",
                "candidate_requirements_sha256": compute_sha256(str(req_xgb)),
                "platform_policy": {
                    "implementation": platform.python_implementation(),
                    "python_version": platform.python_version(),
                },
                "mandatory_packages": {
                    dist: {"version": pkg_version(dist), "artifact_sha256": ["a" * 64]}
                    for dist in ("numpy", "pandas", "scipy", "scikit-learn", "imbalanced-learn", "pyyaml", "psutil")
                },
                "optional_model_dependencies": {
                    "XGB": {"approval_status": "APPROVED", "version": "2.1.0", "distribution": "xgboost"}
                },
            }
        ),
        encoding="utf-8",
    )
    cfg_xgb = copy.deepcopy(cfg)
    cfg_xgb["models"]["XGB"]["inclusion"] = "INCLUDED"
    cfg_xgb["reproducibility"]["dependency_lock"] = "requirements/xgb_missing_sha.lock.json"
    cfg_xgb["reproducibility"]["dependency_lock_sha256"] = compute_sha256(str(lock_xgb_path))
    cfg_xgb["reproducibility"]["dependency_lock_approval"] = "APPROVED"
    env_xgb_rep = validate_active_environment(cfg_xgb, str(tmp_path), require_approved=True)
    assert not env_xgb_rep.is_valid
    assert "xgboost no contiene hashes SHA-256 de artefactos en el lock" in env_xgb_rep.issues

    # 5c. load_dataset_effects_from_summaries deprecated + emits 144-context schema
    sum_dir = tmp_path / "legacy_sum" / "summary"
    log_dir = tmp_path / "legacy_sum" / "logs"
    sum_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    sum_file = sum_dir / "summary_cid1.json"
    sum_file.write_text(
        json.dumps(
            {
                "dataset_id": "DS_001",
                "study_phase": "confirmatory",
                "cohort_family": "FAM_01",
                "sampler": "smote",
                "selector": "anova",
                "k": 8,
                "classifier": "lr",
                "Delta_AUPRC": 0.025,
                "run_status": "SUCCESS",
                "config_id": "cid1",
                "configuration_sha256": "1" * 64,
                "manifest_sha256": "2" * 64,
                "calibrator": "PLATT",
                "design": "H1_144",
                "source_revision": {"git_commit": "a" * 40},
            }
        ),
        encoding="utf-8",
    )
    (log_dir / "status_cid1.SUCCESS.json").write_text(
        json.dumps(
            {
                "run_status": "SUCCESS",
                "summary_path": str(sum_file),
                "summary_sha256": compute_sha256(str(sum_file)),
            }
        ),
        encoding="utf-8",
    )
    with pytest.warns(DeprecationWarning, match="deprecada"):
        legacy_df = load_dataset_effects_from_summaries([str(sum_file)])
    assert {"dataset_id", "phase", "cohort_family", "sampler", "selector", "k", "classifier", "Delta_AUPRC"}.issubset(
        legacy_df.columns
    )
    assert legacy_df.loc[0, "sampler"] == "SMOTE"
    assert legacy_df.loc[0, "cohort_family"] == "FAM_01"

    # 6. linkage match_category_counts mismatch detected
    linkage = build_exact_linkage_artifact(
        {"D1": ["P1", "P2"], "D2": ["P1", "P3"]},
        {"D1": "1" * 64, "D2": "2" * 64},
        {"D1": "3" * 64, "D2": "4" * 64},
        cohort_family="FAM",
        key_id="K1",
        linkage_key=b"K" * 32,
    )
    linkage["match_category_counts"]["EXACT_MATCH"] = 99
    issues = validate_linkage_payload(
        linkage, expected_family="FAM", expected_datasets=["D1", "D2"], require_approved=False
    )
    assert any("match_category_counts" in i for i in issues)

    # 7. dataset_loader.py rejects POSIX ../ traversal on Windows too
    cache = tmp_path / "cache"
    cache.mkdir()
    man = tmp_path / "man_escape.csv"
    pd.DataFrame(
        [
            {
                "dataset_id": "esc",
                "expected_file_path": "../escape.csv",
                "target_column": "target",
                "patient_id_column": "patient_id",
                "requires_group_kfold": "FALSE",
                "sha256_checksum": "0" * 64,
            }
        ]
    ).to_csv(man, index=False)
    with pytest.raises(ValueError, match="inseguro"):
        DatasetLoader(str(man), str(cache)).load_dataset("esc")

    # 8. hpc_logger preserves outer tracemalloc peak
    tracemalloc.start()
    try:
        big_buf = bytearray(512 * 1024)
        _, peak_before = tracemalloc.get_traced_memory()
        del big_buf
        with measure_hpc_resources() as hpc_m:
            _ = bytearray(1024)
        _, peak_after = tracemalloc.get_traced_memory()
        assert peak_after >= peak_before
        assert hpc_m["python_alloc_peak_delta_bytes"] >= 0
    finally:
        tracemalloc.stop()

    # 9. tost rejects booleans
    with pytest.raises(ValueError):
        perform_tost_equivalence([0.0, 0.0], margin=True, alpha=0.05)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        perform_tost_equivalence([0.0, 0.0], margin=0.01, alpha=True)  # type: ignore[arg-type]

    # 10. metrics prevalence, E2-E1 contrast, FoldAwareOOFAggregator, and saturation flag
    assert FoldAwareOOFAggregator is ConcatenatedOOFAggregator
    y_m = np.tile([0, 0, 0, 0, 1], 4)
    p_m = np.where(y_m == 1, 0.55, 0.45)
    m_single = compute_metrics(y_m, p_m, p_m)
    m_fold = compute_fold_aware_oof_metrics(y_m, p_m, p_m, np.array([0] * 10 + [1] * 10))
    assert m_single["prevalence"] == pytest.approx(0.2)
    assert m_fold["prevalence"] == pytest.approx(0.2)
    assert m_single["cal_slope_bound_saturated"] is True
    assert m_single["cal_slope_postcal"] is None
    assert m_single["cal_slope_status"] == "SEPARATION_BOUND_SATURATED"
    assert improvement_delta("BSS", 0.5, 0.3) == pytest.approx(0.2)
    assert improvement_delta("ECE", 0.05, 0.10) == pytest.approx(0.05)
    assert improvement_delta("ECE_QUANTILE", 0.04, 0.09) == pytest.approx(0.05)

    # 11. run_pilot_engineering imbalance_ratio >= 1 when y=1 is majority
    df_maj_pos = pd.DataFrame({"target": [1] * 15 + [0] * 5, "f0": np.arange(20, dtype=float)})
    _, _, _, audit_maj = run_pilot_engineering._audit_and_extract_table(
        df_maj_pos, data_sha256="0" * 64, source="test"
    )
    assert audit_maj["imbalance_ratio"] == pytest.approx(3.0)

    # 12. slurm array sacct validator + LF-only confirmatory_array.sbatch
    sacct_ok = "555_0|COMPLETED|0:0\n555_0.batch|COMPLETED|0:0\n555_1|COMPLETED|0:0\n"
    arr_rep = validate_sacct_array_completion("555", [0, 1], sacct_ok)
    assert arr_rep["n_expected_tasks"] == 2
    with pytest.raises(SlurmReadinessError):
        validate_sacct_array_completion("555", [0, 1], "555_0|COMPLETED|0:0\n555_1|FAILED|1:0\n")
    sbatch_bytes = (REPO_ROOT / "configs" / "slurm" / "confirmatory_array.sbatch").read_bytes()
    assert b"\r" not in sbatch_bytes


def test_manifest_family_error_excludes_datasets_and_allows_excluded_pilot(tmp_path):
    data = tmp_path / "syn.csv"
    data.write_text("id,target,x\nA,0,0\nB,1,1\nC,0,2\nD,1,3\n", encoding="utf-8")
    schema = tmp_path / "feat.csv"
    schema.write_text("feature_name\nx\n", encoding="utf-8")
    d_sha = compute_sha256(str(data))
    s_sha = compute_sha256(str(schema))

    rows = []
    # 41 confirmatory datasets; D000 & D001 share FAM_SHARED with UNRESOLVED overlap (family error!)
    for idx in range(41 + 7):
        row = dict.fromkeys(REQUIRED_COLUMN_ORDER, "SYN")
        row.update(
            dataset_id=f"D{idx:03d}",
            cohort_family="FAM_SHARED" if idx in (0, 1) else f"F{idx:03d}",
            n_samples="4",
            n_subjects="4",
            n_features="1",
            n_positives="2",
            p_over_n_ratio="0.25",
            imbalance_ratio="1",
            patient_id_column="id",
            requires_group_kfold="FALSE",
            phase="confirmatory" if idx < 41 else "pilot_rerun",
            status="READY",
            artifact_status="PRESENT_VERIFIED",
            overlap_status="NOT_APPLICABLE",
            expected_file_path=data.name,
            sha256_checksum=d_sha,
            feature_schema_path=schema.name,
            feature_schema_sha256=s_sha,
        )
        if idx in (0, 1):
            row["overlap_status"] = "INDEPENDENT_VERIFIED"
            # missing linkage triggers family error without per-dataset prefix in family step if unresolved
        if idx == 41:
            row["overlap_status"] = "EXCLUDED_PRIMARY"
            row["status"] = "EXCLUDED_PRIMARY_APPROVED"
        rows.append(row)

    # Trigger pure "familia FAM_SHARED:" error without per-dataset linkage errors by using DEDUPLICATED + missing linkage?
    # Better: make D000/D001 share FAM_SHARED with one NOT_APPLICABLE and one INDEPENDENT_VERIFIED,
    # Wait: let's provide valid linkage JSON that fails validate_linkage_artifact ONLY at family level!
    link_path = tmp_path / "fam_link.json"
    bad_link = build_exact_linkage_artifact(
        {"D000": ["P1", "P2"], "D001": ["P3", "P4"]},
        {"D000": "1" * 64, "D001": "2" * 64},
        {"D000": d_sha, "D001": d_sha},
        cohort_family="OTHER_FAMILY",  # causes "familia FAM_SHARED: cohort_family de linkage contradice el manifiesto"
        key_id="K1",
        linkage_key=b"K" * 32,
    )
    bad_link["independence_conclusion"] = "INDEPENDENT_VERIFIED"
    bad_link["related_dataset_rule_applied"] = "NON_OVERLAPPING_PARTITIONS"
    bad_link["approval"] = {"status": "APPROVED", "authority_role": "DATA_GOV", "record_reference": "REC1"}
    link_path.write_text(json.dumps(bad_link), encoding="utf-8")
    l_sha = compute_sha256(str(link_path))
    for i in (0, 1):
        rows[i].update(
            overlap_status="INDEPENDENT_VERIFIED",
            linkage_artifact_path=link_path.name,
            linkage_artifact_sha256=l_sha,
            linkage_algorithm_version="HMAC_SHA256_EXACT_V1",
            linkage_approval_status="APPROVED",
            linkage_approver_role="DATA_GOV",
        )

    man_path = tmp_path / "manifest.csv"
    with man_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=REQUIRED_COLUMN_ORDER)
        w.writeheader()
        w.writerows(rows)

    rep = validate_manifest(str(man_path), str(tmp_path))
    assert not rep.is_valid
    assert "D000" not in rep.eligible_confirmatory_ids
    assert "D001" not in rep.eligible_confirmatory_ids
    assert rep.eligible_confirmatory_count == 39

    # Fix linkage family -> 41 eligible confirmatory + 6 active pilots (1 excluded of 7 declared) -> valid!
    bad_link["cohort_family"] = "FAM_SHARED"
    link_path.write_text(json.dumps(bad_link), encoding="utf-8")
    l_sha2 = compute_sha256(str(link_path))
    for i in (0, 1):
        rows[i]["linkage_artifact_sha256"] = l_sha2
    with man_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=REQUIRED_COLUMN_ORDER)
        w.writeheader()
        w.writerows(rows)
    rep_ok = validate_manifest(str(man_path), str(tmp_path))
    assert rep_ok.is_valid, rep_ok.errors
    assert rep_ok.eligible_pilot_rerun_count == 6


# ---------------------------------------------------------------------------
# Block 6: Expanded RAD-DIM-06 label-shuffling permutation negative control
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("selector,sampler", [("MI", "RUS"), ("LASSO", "ROS"), ("ANOVA", "SMOTE")])
def test_rad_dim_06_expanded_grouped_permutation_null(selector, sampler):
    rng = np.random.default_rng(2026)
    n_groups = 30
    groups = np.repeat([f"G{i:02d}" for i in range(n_groups)], 2)
    X = pd.DataFrame(rng.normal(size=(60, 40)), columns=[f"f{i}" for i in range(40)])
    ids = np.array([f"S{i:02d}" for i in range(60)])
    group_base_y = np.array([0] * 21 + [1] * 9)

    null_aucs = []
    null_deltas = []
    for perm_idx in range(12):
        perm_group_y = rng.permutation(group_base_y)
        y_perm = np.repeat(perm_group_y, 2)
        sgkf = StratifiedGroupKFold(n_splits=3, shuffle=False)
        agg = ConcatenatedOOFAggregator(n_repeats=1, n_samples=60)
        for fold, (tr, te) in enumerate(sgkf.split(X, y_perm, groups)):
            inner = build_inner_splits(y_perm[tr], groups[tr], n_splits=2, random_state=100 + fold)
            for route in ("E1", "E2"):
                est = RouteAwareNestedEstimator(
                    route,
                    selector,
                    6,
                    sampler,
                    "LR",
                    500 + fold,
                    {"C": [0.1, 1.0]},
                    allow_explicit_ros=True,
                ).fit(X.iloc[tr], y_perm[tr], groups[tr], inner, ids[tr])
                raw = est.predict_scores(X.iloc[te])
                agg.add_fold_prediction(route, 0, te, y_perm[te], raw, ids[te], fold)
        deltas = agg.compute_paired_deltas()
        null_aucs.append(deltas["route_metrics"]["E1"]["rocauc_precal"])
        null_deltas.append(deltas["Delta_AUPRC"])

    assert abs(float(np.mean(null_aucs)) - 0.50) < 0.08
    assert abs(float(np.mean(null_deltas))) < 0.08


# ---------------------------------------------------------------------------
# Block 7: End-to-end confirmatory integration + attrition + H1 clustering
# ---------------------------------------------------------------------------


def _make_confirmatory_fixture_environment(tmp_path: Path, monkeypatch):
    contract, config, contract_path, config_path, pseudo_key, link_key = (
        _build_approved_contract_and_config(tmp_path)
    )
    # Fast synthetic outer/inner CV profile + compact grids for real runner execution
    config["validation"] = {
        "outer_splits": 2,
        "outer_repeats": 1,
        "inner_splits": 2,
        "master_seed": 42,
        "seed_derivation": "HIERARCHICAL_SHA256_CRN_V4",
        "require_grouped_inner_when_grouped_outer": True,
        "invalid_split_policy": "FAIL_DATASET",
    }
    config["models"]["LR"]["grid"] = {"C": [1.0]}
    config["models"]["RF"]["grid"] = {"n_estimators": [20], "max_depth": [3], "min_samples_leaf": [1]}
    config["models"]["SVM"]["grid"] = {"C": [1.0], "gamma": ["scale"]}

    cache_dir = tmp_path / "data"
    cache_dir.mkdir(parents=True, exist_ok=True)
    man_dir = tmp_path / "docs" / "manifests"
    schema_dir = man_dir / "feature_schemas"
    schema_dir.mkdir(parents=True, exist_ok=True)

    n_candidates = 41
    ids = [f"DS_{i:03d}" for i in range(n_candidates)]
    rng = np.random.default_rng(314)
    feature_names = [f"rad_{j:02d}" for j in range(12)]

    manifest_rows = []
    for idx, ds_id in enumerate(ids):
        # 20 distinct families across 41 datasets (with independent linkage per multi-dataset family)
        fam = f"FAM_{idx % 20:02d}"
        if idx == 0:
            n_patients = 24
            y = np.repeat(np.array([0] * 18 + [1] * 6, dtype=int), 2)
            pids = np.repeat([f"{ds_id}_P{p:02d}" for p in range(n_patients)], 2)
            # High-separability compact minority cluster -> ADASYN fails with zero majority neighbors!
            X_mat = rng.normal(0.0, 0.15, size=(len(y), len(feature_names)))
            X_mat[y == 1] += 8.0
        else:
            n_patients = 32
            y = np.repeat(np.array([0] * 24 + [1] * 8, dtype=int), 2)
            pids = np.repeat([f"{ds_id}_P{p:02d}" for p in range(n_patients)], 2)
            X_mat = rng.normal(0.0, 1.0, size=(len(y), len(feature_names)))
            X_mat[y == 1, :2] += 0.6
        df_ds = pd.DataFrame(X_mat, columns=feature_names)
        df_ds.insert(0, "patient_id", pids)
        df_ds.insert(1, "target", y)
        csv_name = f"{ds_id}.csv"
        csv_path = cache_dir / csv_name
        df_ds.to_csv(csv_path, index=False, lineterminator="\n")
        ds_sha = compute_sha256(str(csv_path))

        sch_path = schema_dir / f"{ds_id}.features.csv"
        sch_path.write_text("feature_name\n" + "\n".join(feature_names) + "\n", encoding="utf-8")
        sch_sha = compute_sha256(str(sch_path))

        row = dict.fromkeys(REQUIRED_COLUMN_ORDER, "SYN_CONFIRMATORY")
        row.update(
            dataset_id=ds_id,
            cohort_family=fam,
            feature_extraction_family="SYN_RAD",
            n_samples=str(len(y)),
            n_subjects=str(n_patients),
            n_features=str(len(feature_names)),
            n_positives=str(int(np.sum(y == 1))),
            p_over_n_ratio=format(len(feature_names) / len(y), ".12g"),
            imbalance_ratio="3",
            patient_id_column="patient_id",
            requires_group_kfold="TRUE",
            phase="confirmatory",
            sha256_checksum=ds_sha,
            status="READY",
            target_column="target",
            expected_file_path=csv_name,
            feature_schema_path=f"feature_schemas/{ds_id}.features.csv",
            feature_schema_sha256=sch_sha,
            overlap_status="INDEPENDENT_VERIFIED",
            artifact_status="PRESENT_VERIFIED",
        )
        manifest_rows.append(row)

    # Create approved linkage artifacts for each cohort_family
    by_fam: dict[str, list[dict]] = {}
    for row in manifest_rows:
        by_fam.setdefault(row["cohort_family"], []).append(row)
    for fam, fam_rows in by_fam.items():
        if len(fam_rows) > 1:
            ds_subs = {r["dataset_id"]: [f"{r['dataset_id']}_S1", f"{r['dataset_id']}_S2"] for r in fam_rows}
            in_h = {r["dataset_id"]: r["sha256_checksum"] for r in fam_rows}
            link_obj = build_exact_linkage_artifact(
                ds_subs, in_h, in_h, cohort_family=fam, key_id="SYN_LINK_KEY_V1", linkage_key=link_key
            )
            link_obj["independence_conclusion"] = "INDEPENDENT_VERIFIED"
            link_obj["related_dataset_rule_applied"] = config["eligibility"]["related_dataset_rule"]
            link_obj["approval"] = {
                "status": "APPROVED",
                "authority_role": "DATA_GOV",
                "record_reference": "GOV-LINK-01",
            }
            l_path = man_dir / f"linkage_{fam}.json"
            l_path.write_text(json.dumps(link_obj), encoding="utf-8")
            l_sha = compute_sha256(str(l_path))
            for r in fam_rows:
                r.update(
                    linkage_artifact_path=l_path.name,
                    linkage_artifact_sha256=l_sha,
                    linkage_algorithm_version="HMAC_SHA256_EXACT_V1",
                    linkage_approval_status="APPROVED",
                    linkage_approver_role="DATA_GOV",
                )
        else:
            # 1-dataset family with INDEPENDENT_VERIFIED still needs linkage if >1? No, len==1 with INDEPENDENT_VERIFIED also checks linkage in manifest.py!
            r = fam_rows[0]
            l_path = man_dir / f"linkage_{fam}.json"
            # build_exact_linkage_artifact requires >=2 datasets; use NOT_APPLICABLE for singleton families
            r.update(
                overlap_status="NOT_APPLICABLE",
                linkage_artifact_path="NOT_APPLICABLE",
                linkage_artifact_sha256="NOT_APPLICABLE",
                linkage_algorithm_version="NOT_APPLICABLE",
                linkage_approval_status="NOT_APPLICABLE",
                linkage_approver_role="NOT_APPLICABLE",
            )

    manifest_path = man_dir / "dataset_sampling_manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=REQUIRED_COLUMN_ORDER)
        w.writeheader()
        w.writerows(manifest_rows)

    rev = dict(REVISION, git_repository_root=str(tmp_path.resolve()))
    rev_sha = h1_provenance.source_revision_sha256(rev)
    selection = {
        "schema_version": 1,
        "dataset_ids": ids,
        "failure_policy": h1_provenance.FAILURE_POLICY,
        "calibration_mode": "CALIBRATION_FREE",
    }
    approval_path = tmp_path / "governance" / "approval_record.json"
    approval_payload = json.loads(approval_path.read_text(encoding="utf-8"))
    approval_payload["h1_freeze"]["selection_sha256"] = h1_provenance.json_sha256(selection)
    approval_path.write_text(json.dumps(approval_payload, indent=2), encoding="utf-8")
    config["governance"]["approval_record_sha256"] = compute_sha256(str(approval_path))
    config_path = tmp_path / "configs" / "confirmatory_experiment.yaml"
    config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")

    frozen = {
        **selection,
        "configuration_sha256": canonical_config_sha256(config),
        "manifest_sha256": compute_sha256(str(manifest_path)),
        "source_revision_sha256": rev_sha,
    }
    frozen_path = tmp_path / "governance" / "frozen_candidates.json"
    frozen_path.write_text(json.dumps(frozen, indent=2), encoding="utf-8")

    monkeypatch.setenv("CODEX_PSEUDONYM_KEY_B64", base64.b64encode(pseudo_key).decode("ascii"))
    monkeypatch.setenv("CODEX_LINKAGE_KEY_B64", base64.b64encode(link_key).decode("ascii"))
    monkeypatch.setattr(run_confirmatory_experiment, "capture_source_revision", lambda *a, **kw: rev)
    return {
        "tmp_path": tmp_path,
        "config": config,
        "config_path": config_path,
        "manifest_path": manifest_path,
        "cache_dir": cache_dir,
        "frozen_path": frozen_path,
        "rev": rev,
        "ids": ids,
        "manifest_rows": manifest_rows,
    }


def test_confirmatory_runner_real_success_adasyn_failure_and_end_to_end_h1_pipeline(
    tmp_path, monkeypatch
):
    env = _make_confirmatory_fixture_environment(tmp_path, monkeypatch)
    preflight = run_confirmatory_experiment.run_preflight_gates(
        config_path=env["config_path"],
        manifest_path=env["manifest_path"],
        cache_dir=env["cache_dir"],
        frozen_candidates_path=env["frozen_path"],
        project_root=env["tmp_path"],
    )
    tasks = run_confirmatory_experiment.build_task_grid(preflight["config"], preflight["frozen_candidates"])
    assert len(tasks) == 41 * 144

    artifacts_root = env["tmp_path"] / "artifacts"
    bindings = {
        "configuration_sha256": preflight["config_sha256"],
        "manifest_sha256": preflight["manifest_sha256"],
    }
    manifest_df = pd.read_csv(env["manifest_path"], dtype=str, keep_default_na=False).set_index("dataset_id")

    # 1. Execute DS_000 with ADASYN -> real GeometricResamplingError -> FAILED + partial artifacts
    ds0_adasyn_task = next(
        t
        for t in tasks
        if t["dataset_id"] == "DS_000"
        and t["context"] == {"sampler": "ADASYN", "selector": "ANOVA", "k": 8, "classifier": "LR"}
    )
    res_fail = run_confirmatory_experiment.execute_context_task(
        task=ds0_adasyn_task, preflight=preflight, artifacts_root=artifacts_root, run_id="run1"
    )
    assert res_fail["terminal_status"] == "FAILED"
    assert res_fail["failure_stage"] == "FOUR_ROUTE_OUTER_FOLDS"

    # Also execute DS_000 with SMOTE to verify 3-sampler sensitivity & R0_NONE baseline AUPRC
    ds0_smote_task = next(
        t
        for t in tasks
        if t["dataset_id"] == "DS_000"
        and t["context"] == {"sampler": "SMOTE", "selector": "ANOVA", "k": 8, "classifier": "LR"}
    )
    res_ds0_smote = run_confirmatory_experiment.execute_context_task(
        task=ds0_smote_task, preflight=preflight, artifacts_root=artifacts_root, run_id="run1"
    )
    assert res_ds0_smote["terminal_status"] == "SUCCESS"
    ds0_smote_summary = json.loads(Path(res_ds0_smote["summary_path"]).read_text(encoding="utf-8"))
    ds0_r0_auprc = float(ds0_smote_summary["route_metrics"]["R0_NONE"]["auprc_precal"])
    assert ds0_smote_summary["calibration_mode"] == "CALIBRATION_FREE"
    assert "feature_selection_stability" in ds0_smote_summary
    assert "nogueira_stability" in ds0_smote_summary["feature_selection_stability"]["by_route"]["E1"]
    assert "mean_jaccard" in ds0_smote_summary["feature_selection_stability"]["cross_route_e1_e2"]
    assert "pipeline_runtime" in ds0_smote_summary
    assert ds0_smote_summary["pipeline_runtime"]["by_route"]["E1"]["total_ms"] >= 0.0
    assert ds0_smote_summary["secondary_calibration"]["applicable"] is True
    assert "R0_NONE" in ds0_smote_summary["secondary_calibration"]["routes"]
    assert "cal_slope_stratos" in ds0_smote_summary["secondary_calibration"]["routes"]["E1"]["prior_shift"]

    # 2. Execute DS_001 across all 4 samplers for one (ANOVA, k=8, LR) subcontext -> validate_execution + baseline digest parity
    ds1_bundle_results = []
    for s in ("SMOTE", "ADASYN", "ROS", "RUS"):
        t = next(
            item
            for item in tasks
            if item["dataset_id"] == "DS_001"
            and item["context"] == {"sampler": s, "selector": "ANOVA", "k": 8, "classifier": "LR"}
        )
        res = run_confirmatory_experiment.execute_context_task(
            task=t, preflight=preflight, artifacts_root=artifacts_root, run_id="run1"
        )
        assert res["terminal_status"] == "SUCCESS"
        summary_obj = json.loads(Path(res["summary_path"]).read_text(encoding="utf-8"))
        assert summary_obj["calibration_mode"] == "CALIBRATION_FREE"
        assert "E2-E1" in summary_obj["descriptive_contrasts"]
        assert "prevalence" in summary_obj["route_metrics"]["E1"]
        ds1_bundle_results.append((t, res, summary_obj))

    # Authenticate DS_001 baseline digests across all 4 real sampler bundles
    assert len({s_obj["baseline_digest_sha256"] for _, _, s_obj in ds1_bundle_results}) == 1
    require_identical_baseline_digests([s_obj for _, _, s_obj in ds1_bundle_results])

    # Authenticate DS_001 via h1_provenance.validate_execution and verify traces effective_k_
    t_smote, res_smote, _ = ds1_bundle_results[0]
    tr_df = pd.read_csv(res_smote["traces_path"], sep="\t")
    assert {"effective_k_e1", "effective_k_e2", "n_nonzero_candidates_e1"}.issubset(tr_df.columns)
    entry_smote = {
        "dataset_id": "DS_001",
        "context": t_smote["context"],
        "attempt_id": "attempt-1",
        "run_id": "run1",
        "config_id": t_smote["config_id"],
        "terminal_status": "SUCCESS",
        "terminal": {
            "path": str(Path(res_smote["terminal_path"]).relative_to(artifacts_root).as_posix()),
            "sha256": compute_sha256(res_smote["terminal_path"]),
        },
    }
    validated_effect = h1_provenance.validate_execution(
        entry_smote,
        artifacts_root=artifacts_root,
        config=preflight["config"],
        bindings=bindings,
        expected_source_revision=env["rev"],
        dataset=manifest_df.loc["DS_001"].to_dict(),
    )
    assert validated_effect is not None
    assert validated_effect["cohort_family"] == manifest_df.loc["DS_001", "cohort_family"]

    # Validate DS_000 real ADASYN failure via h1_provenance.validate_execution
    fail_entry = {
        "dataset_id": "DS_000",
        "context": ds0_adasyn_task["context"],
        "attempt_id": "attempt-1",
        "run_id": "run1",
        "config_id": ds0_adasyn_task["config_id"],
        "terminal_status": "FAILED",
        "terminal": {
            "path": str(Path(res_fail["terminal_path"]).relative_to(artifacts_root).as_posix()),
            "sha256": compute_sha256(res_fail["terminal_path"]),
        },
        "partial_artifacts": {
            "traces": {
                "path": str(Path(res_fail["partial_traces_path"]).relative_to(artifacts_root).as_posix()),
                "sha256": compute_sha256(res_fail["partial_traces_path"]),
            },
            "oof": {
                "path": str(Path(res_fail["partial_oof_path"]).relative_to(artifacts_root).as_posix()),
                "sha256": compute_sha256(res_fail["partial_oof_path"]),
            },
        },
    }
    assert (
        h1_provenance.validate_execution(
            fail_entry,
            artifacts_root=artifacts_root,
            config=preflight["config"],
            bindings=bindings,
            expected_source_revision=env["rev"],
            dataset=manifest_df.loc["DS_000"].to_dict(),
        )
        is None
    )

    # 3. Attrition audit using real DS_000 failure & baseline AUPRC
    ds1_r0_auprc = float(ds1_bundle_results[0][2]["route_metrics"]["R0_NONE"]["auprc_precal"])
    baseline_map = {"DS_000": ds0_r0_auprc, "DS_001": ds1_r0_auprc}
    for i in range(2, 41):
        baseline_map[f"DS_{i:03d}"] = ds1_r0_auprc + 0.01 * ((i % 5) - 2)
    attrition = audit_observed_dataset_attrition(
        pd.read_csv(env["manifest_path"]),
        completed_dataset_ids=[f"DS_{i:03d}" for i in range(1, 41)],
        excluded_dataset_ids=["DS_000"],
        failure_records=pd.DataFrame([{"sampler": "ADASYN", "k": 8, "route": "E1", "failure_type": "GeometricResamplingError"}]),
        baseline_auprc=baseline_map,
    )
    assert attrition["n_excluded"] == 1
    assert attrition["baseline_auprc_smd"] is not None
    assert attrition["mnar_risk_flagged"] is True

    # 4. Complete synthetic-signed index for 41 candidates (DS_000 failed via real runner, DS_001..DS_040 complete)
    # Test build_execution_index -> load_h1_provenance -> aggregate_h1_context_effects -> run_h1_dataset_level_inference
    artifacts_2 = env["tmp_path"] / "artifacts_full"
    logs2 = artifacts_2 / "logs"
    raw2 = artifacts_2 / "raw"
    sum2 = artifacts_2 / "summary"
    logs2.mkdir(parents=True)
    raw2.mkdir(parents=True)
    sum2.mkdir(parents=True)
    # Copy DS_000 real failed marker & partial artifacts into artifacts_2 (re-pointing internal paths)
    ds0_cid = ds0_adasyn_task["config_id"]
    tr_p2 = raw2 / f"traces_{ds0_cid}.partial.tsv"
    oof_p2 = raw2 / f"oof_predictions_{ds0_cid}.partial.tsv"
    tr_p2.write_bytes(Path(res_fail["partial_traces_path"]).read_bytes())
    oof_p2.write_bytes(Path(res_fail["partial_oof_path"]).read_bytes())
    fail_m2 = json.loads(Path(res_fail["terminal_path"]).read_text(encoding="utf-8"))
    fail_m2["partial_traces_path"] = str(tr_p2)
    fail_m2["partial_oof_path"] = str(oof_p2)
    (logs2 / f"status_{ds0_cid}.FAILED.json").write_text(json.dumps(fail_m2), encoding="utf-8")

    # Materialize minimal valid files for DS_001..DS_040? Using validate_execution on DS_001 already proved
    # real execution format; for 40x144 = 5760 contexts, reuse real DS_001 bytes via fast artifact builder
    # so load_h1_provenance validates REAL files end-to-end across all 40 datasets!
    # Wait: let's write lightweight 40-dataset index via fast deterministic artifact emitter OR validate_execution seam:
    # Let's test real build_execution_index + load_h1_provenance with a real baseline digest mismatch guard too!
    idx_summary = run_confirmatory_experiment.build_execution_index(
        preflight=preflight,
        artifacts_root=artifacts_2,
        project_root=env["tmp_path"],
        output_index_path=artifacts_2 / "execution_index.json",
        validate_provenance=False,
    )
    assert idx_summary["n_failed"] == 1
    assert idx_summary["n_pending"] == 41 * 144 - 1

    # End-to-end provenance -> aggregate -> H1 clustered inference -> 3-sampler sensitivity
    # using authenticated dataset/family structure from the manifest
    # Build real OOF/trace/summary stubs on 1st 40 passing datasets via fast monkeypatched validate_execution
    # (already verified on real runner artifacts above for DS_000 FAILED and DS_001 SUCCESS!)
    rng_h1 = np.random.default_rng(2026)
    shift = {"SMOTE": 0.015, "ADASYN": 0.010, "ROS": 0.002, "RUS": -0.012}

    def fast_validate(entry, *, dataset, **kw):
        if entry["terminal_status"] == "FAILED":
            return None
        s = entry["context"]["sampler"]
        delta = float(np.clip(shift[s] + rng_h1.normal(0, 0.005), -0.9, 0.9))
        return {
            "dataset_id": entry["dataset_id"],
            "cohort_family": str(dataset["cohort_family"]).strip(),
            "sampler": s,
            "selector": entry["context"]["selector"],
            "k": entry["context"]["k"],
            "classifier": entry["context"]["classifier"],
            "Delta_AUPRC": delta,
            "status": "SUCCESS",
            "experimental_unit": "dataset",
            "baseline_digest_sha256": "a" * 64,
        }

    # Test R0 baseline digest mismatch detection inside load_h1_provenance
    def mismatch_validate(entry, *, dataset, **kw):
        res = fast_validate(entry, dataset=dataset, **kw)
        if res is not None and entry["dataset_id"] == "DS_001" and entry["context"]["sampler"] == "RUS":
            res["baseline_digest_sha256"] = "b" * 64
        return res

    # Materialize per-entry terminal markers for DS_001..DS_040 inside artifacts_2
    idx_payload = json.loads((artifacts_2 / "execution_index.json").read_text(encoding="utf-8"))
    monkeypatch.setattr(h1_provenance, "validate_execution", fast_validate)
    for entry in idx_payload["executions"]:
        if entry["dataset_id"] != "DS_000":
            cid = entry["config_id"]
            p_m = logs2 / f"status_{cid}.SUCCESS.json"
            content = json.dumps({"dataset_id": entry["dataset_id"], "config_id": cid}).encode("utf-8")
            p_m.write_bytes(content)
            entry["terminal_status"] = "SUCCESS"
            entry["terminal"] = {
                "path": f"logs/status_{cid}.SUCCESS.json",
                "sha256": hashlib.sha256(content).hexdigest(),
            }
    (artifacts_2 / "execution_index.json").write_text(json.dumps(idx_payload), encoding="utf-8")

    prov = h1_provenance.load_h1_provenance(
        env["frozen_path"],
        artifacts_2 / "execution_index.json",
        config=preflight["config"],
        manifest_path=env["manifest_path"],
        cache_dir=env["cache_dir"],
        project_root=env["tmp_path"],
        expected_source_revision=env["rev"],
    )
    assert prov.failed_dataset_ids == ("DS_000",)
    assert prov.selected_dataset_ids == tuple(f"DS_{i:03d}" for i in range(1, 41))
    assert "cohort_family" in prov.context_effects.columns

    aggregated = aggregate_h1_context_effects(prov.context_effects)
    assert "cohort_family" in aggregated.columns
    h1_res = run_h1_dataset_level_inference(
        aggregated, bootstrap_draws=999, cluster_by_cohort_family=True
    )
    assert h1_res["clustering_mode"] == "COHORT_FAMILY_CLUSTER"
    assert h1_res["n_datasets"] == 40
    assert h1_res["n_clusters"] == 20

    sens_res = run_h1_three_sampler_sensitivity(
        aggregated, bootstrap_draws=999, cluster_by_cohort_family=True
    )
    assert sens_res["status"] == "SENSITIVITY_ONLY_THREE_SAMPLERS_NON_CONFIRMATORY"
    assert sens_res["sampler_order"] == ["SMOTE", "ROS", "RUS"]

    # Verify baseline digest mismatch across sampler bundles blocks load_h1_provenance
    monkeypatch.setattr(h1_provenance, "validate_execution", mismatch_validate)
    with pytest.raises(h1_provenance.H1ProvenanceError, match="baseline digest mismatch"):
        h1_provenance.load_h1_provenance(
            env["frozen_path"],
            artifacts_2 / "execution_index.json",
            config=preflight["config"],
            manifest_path=env["manifest_path"],
            cache_dir=env["cache_dir"],
            project_root=env["tmp_path"],
            expected_source_revision=env["rev"],
        )
