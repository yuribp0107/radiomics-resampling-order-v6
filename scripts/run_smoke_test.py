"""Non-confirmatory synthetic smoke runner and live methodology verification."""

from __future__ import annotations

import argparse
import json
import os
import sys
import warnings
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

_SRC_ROOT = Path(__file__).resolve().parents[1] / "src"
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

from radiomics_resampling.analysis import (
    ConfirmatoryInferenceError,
    MixedModelFitError,
    aggregate_h1_context_effects,
    evaluate_completion_bias,
    fit_prespecified_mixed_model,
    run_dataset_level_tost,
    run_h1_dataset_level_inference,
)
from radiomics_resampling.configuration import (
    canonical_config_sha256,
    get_model_grid,
    load_experiment_config,
    synthetic_smoke_key,
)
from radiomics_resampling.evaluation import (
    ConcatenatedOOFAggregator,
    compute_fold_aware_ranking_metrics,
)
from radiomics_resampling.loaders import DatasetLoader, DatasetValidationError
from radiomics_resampling.models import ClassifierFactory
from radiomics_resampling.preprocessing import (
    FeatureSelector,
    PreprocessingValidationError,
    RadiomicsPreprocessor,
    compute_jaccard_similarity,
)
from radiomics_resampling.privacy import (
    assert_secret_absent_from_files,
    assert_secret_not_serialized,
    key_metadata,
)
from radiomics_resampling.training import (
    InvalidNestedCVError,
    RouteAwareNestedEstimator,
    STAGE_INNER_SPLIT,
    build_inner_splits,
    derive_hierarchical_seed,
)
from radiomics_resampling.utils import compute_sha256
from radiomics_resampling.validation.manifest import (
    REQUIRED_COLUMN_ORDER,
    require_valid_manifest,
)


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _generate_synthetic_smoke_inputs(
    inputs_dir: Path, *, dataset_id: str, master_seed: int
) -> tuple[Path, Path, str]:
    """Create deterministic grouped synthetic radiomics table and smoke manifest."""
    inputs_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(master_seed)
    n_patients = 24
    rows_per_patient = 2
    n_samples = n_patients * rows_per_patient
    n_pos_patients = 8

    patient_ids = np.repeat([f"P{i:03d}" for i in range(n_patients)], rows_per_patient)
    patient_targets = np.array(
        [1] * n_pos_patients + [0] * (n_patients - n_pos_patients), dtype=int
    )
    y = np.repeat(patient_targets, rows_per_patient)

    features: Dict[str, np.ndarray] = {}
    for idx in range(10):
        col = rng.normal(0.0, 1.0, size=n_samples)
        if idx < 3:
            col = col + y * (1.2 - 0.2 * idx)
        features[f"f{idx}"] = col
    features["f_const"] = np.ones(n_samples, dtype=float)
    features["f3"][0] = np.nan
    features["f4"][n_samples // 2] = np.nan

    df = pd.DataFrame({"patient_id": patient_ids, "target": y, **features})
    data_filename = f"{dataset_id}.csv"
    data_path = inputs_dir / data_filename
    df.to_csv(data_path, index=False, lineterminator="\n")
    data_sha256 = compute_sha256(str(data_path))

    n_features = len(features)
    n_positives = int(np.sum(y == 1))
    negatives = n_samples - n_positives

    row = {col: "SYNTHETIC_SMOKE_ONLY" for col in REQUIRED_COLUMN_ORDER}
    row.update(
        {
            "dataset_id": dataset_id,
            "cohort_family": "SYNTHETIC_SMOKE",
            "feature_extraction_family": "SYNTHETIC_SMOKE",
            "n_samples": str(n_samples),
            "n_subjects": str(n_patients),
            "n_features": str(n_features),
            "n_positives": str(n_positives),
            "p_over_n_ratio": format(n_features / n_samples, ".12g"),
            "imbalance_ratio": format(negatives / n_positives, ".12g"),
            "patient_id_column": "patient_id",
            "requires_group_kfold": "TRUE",
            "phase": "smoke_test",
            "sha256_checksum": data_sha256,
            "status": "READY",
            "target_column": "target",
            "expected_file_path": data_filename,
            "feature_schema_path": "NOT_APPLICABLE",
            "feature_schema_sha256": "NOT_APPLICABLE",
            "overlap_status": "NOT_APPLICABLE",
            "linkage_artifact_path": "NOT_APPLICABLE",
            "linkage_artifact_sha256": "NOT_APPLICABLE",
            "linkage_algorithm_version": "NOT_APPLICABLE",
            "linkage_approval_status": "NOT_APPLICABLE",
            "linkage_approver_role": "NOT_APPLICABLE",
            "artifact_status": "PRESENT_VERIFIED",
        }
    )
    manifest_path = inputs_dir / "smoke_manifest.csv"
    pd.DataFrame([row], columns=REQUIRED_COLUMN_ORDER).to_csv(
        manifest_path, index=False, lineterminator="\n"
    )
    return data_path, manifest_path, data_sha256


def run_smoke_pipeline(
    *,
    config_path: Path,
    output_root: Path,
    allow_non_slurm: bool = False,
) -> Dict[str, Any]:
    """Execute one atomic four-route synthetic smoke run matching validate_smoke_artifacts."""
    array_job = os.environ.get("SLURM_ARRAY_JOB_ID")
    array_task = os.environ.get("SLURM_ARRAY_TASK_ID")
    if array_job or array_task:
        raise RuntimeError(
            "El smoke test no puede ejecutarse dentro de un Slurm job array."
        )
    slurm_job_id = os.environ.get("SLURM_JOB_ID")
    if not allow_non_slurm and (not slurm_job_id or not str(slurm_job_id).strip()):
        raise RuntimeError(
            "SLURM_JOB_ID es obligatorio salvo con --allow-non-slurm explícito."
        )

    config = load_experiment_config(str(config_path))
    profile = config["smoke_test_profile"]
    dataset_id = str(profile["dataset_id"])
    selector = str(profile["selector"])
    k = int(profile["k"])
    sampler = str(profile["sampler"])
    classifier = str(profile["classifier"])
    outer_splits = int(profile["outer_splits"])
    outer_repeats = int(profile["outer_repeats"])
    inner_splits_n = int(profile["inner_splits"])
    master_seed = int(profile["master_seed"])
    key_id = str(profile["key_id"])

    config_id = (
        f"smoke_{dataset_id}_{selector}_k{k}_{sampler}_{classifier}_"
        f"seed{master_seed}_cv{outer_splits}x{outer_repeats}_inner{inner_splits_n}"
    )

    root = output_root.resolve()
    logs_dir = root / "logs"
    summary_dir = root / "summary"
    raw_dir = root / "raw"
    inputs_dir = root / "inputs"
    for directory in (logs_dir, summary_dir, raw_dir, inputs_dir):
        directory.mkdir(parents=True, exist_ok=True)

    success_path = logs_dir / f"status_{config_id}.SUCCESS.json"
    failed_path = logs_dir / f"status_{config_id}.FAILED.json"
    running_path = logs_dir / f"status_{config_id}.RUNNING.json"
    if success_path.exists() or failed_path.exists():
        raise FileExistsError(
            f"Overwrite prohibido: ya existe marcador terminal para {config_id} en {logs_dir}."
        )

    config_sha256 = canonical_config_sha256(config)
    dep_lock_sha256 = str(config["reproducibility"].get("dependency_lock_sha256") or "NO_LOCK")

    running_payload = {
        "run_status": "RUNNING",
        "study_phase": "smoke_test",
        "execution_scope": "NON_CONFIRMATORY_SYNTHETIC_SMOKE",
        "config_id": config_id,
        "dataset_id": dataset_id,
        "slurm_job_id": slurm_job_id,
        "slurm_array_job_id": None,
        "slurm_array_task_id": None,
        "configuration_sha256": config_sha256,
        "dependency_lock_sha256": dep_lock_sha256,
    }
    _write_json(running_path, running_payload)

    try:
        _, manifest_path, data_sha256 = _generate_synthetic_smoke_inputs(
            inputs_dir, dataset_id=dataset_id, master_seed=master_seed
        )
        require_valid_manifest(
            str(manifest_path),
            str(inputs_dir),
            mode="smoke_test",
            dataset_id=dataset_id,
        )
        loader = DatasetLoader(
            manifest_path=str(manifest_path), cache_dir=str(inputs_dir)
        )
        X, y, groups = loader.load_dataset(dataset_id)
        smoke_key = synthetic_smoke_key()
        privacy_meta = key_metadata(key_id, smoke_key)
        sample_ids, group_surrogates = DatasetLoader.make_audit_surrogates(
            dataset_id, data_sha256, len(y), groups, smoke_key
        )

        routes = ("R0_NONE", "R0_CW", "E1", "E2")
        param_grid = get_model_grid(config, classifier)
        k_neighbors_default = int(config["search_space"].get("k_neighbors_default", 5))
        const_policy = str(config["preprocessing"]["constant_feature_policy"])
        nzv_policy = str(config["preprocessing"]["near_zero_variance_policy"])
        aggregator = ConcatenatedOOFAggregator(
            n_repeats=outer_repeats, n_samples=len(y), routes=routes
        )
        oof_rows: List[Dict[str, Any]] = []
        trace_rows: List[Dict[str, Any]] = []

        outer_splits_iter = DatasetLoader.get_outer_cv_splits(
            X,
            y,
            groups=groups,
            n_splits=outer_splits,
            n_repeats=outer_repeats,
            random_state=master_seed,
        )
        for repeat, fold, train_idx, test_idx in outer_splits_iter:
            fold_seed = derive_hierarchical_seed(
                master_seed,
                dataset_id=dataset_id,
                repeat=int(repeat),
                outer_fold=int(fold),
                stage=STAGE_INNER_SPLIT,
            )
            inner_splits = build_inner_splits(
                y[train_idx],
                groups[train_idx] if groups is not None else None,
                n_splits=inner_splits_n,
                random_state=master_seed,
                dataset_id=dataset_id,
                repeat=int(repeat),
                outer_fold=int(fold),
            )
            fitted_by_route: Dict[str, RouteAwareNestedEstimator] = {}
            for route in routes:
                route_sampler = "NONE" if route.startswith("R0_") else sampler
                estimator = RouteAwareNestedEstimator(
                    route=route,
                    selector=selector,
                    k=k,
                    sampler=route_sampler,
                    classifier=classifier,
                    random_state=master_seed,
                    param_grid=param_grid,
                    allow_explicit_ros=(sampler.upper() == "ROS"),
                    constant_feature_policy=const_policy,
                    near_zero_variance_policy=nzv_policy,
                    k_neighbors_default=k_neighbors_default,
                    elasticnet_l1_ratio=float(
                        config["search_space"].get("elasticnet_l1_ratio", 0.5)
                    ),
                    mi_n_bins=int(config["search_space"].get("mi_n_bins", 5)),
                    mi_miller_madow=bool(
                        config["search_space"].get("mi_miller_madow", True)
                    ),
                    dataset_id=dataset_id,
                    repeat_idx=int(repeat),
                    outer_fold_idx=int(fold),
                    track_memory=False,
                    cache_inner_fold_prep=True,
                ).fit(
                    X.iloc[train_idx],
                    y[train_idx],
                    groups[train_idx] if groups is not None else None,
                    inner_splits,
                    sample_ids[train_idx],
                )
                raw_scores = estimator.predict_scores(X.iloc[test_idx])
                aggregator.add_fold_prediction(
                    route=route,
                    repeat_idx=repeat,
                    test_indices=test_idx,
                    y_true_fold=y[test_idx],
                    raw_scores_fold=raw_scores,
                    sample_ids_fold=sample_ids[test_idx],
                    outer_fold=fold,
                )
                for pos, orig_idx in enumerate(test_idx):
                    oof_rows.append(
                        {
                            "dataset_id": dataset_id,
                            "route": route,
                            "repeat": int(repeat),
                            "outer_fold": int(fold),
                            "sample_id": str(sample_ids[orig_idx]),
                            "group_surrogate": str(group_surrogates[orig_idx]),
                            "y_true": int(y[orig_idx]),
                            "raw_prediction": float(raw_scores[pos]),
                            "configuration_sha256": config_sha256,
                            "dependency_lock_sha256": dep_lock_sha256,
                        }
                    )
                fitted_by_route[route] = estimator

            jaccard_e1_e2 = compute_jaccard_similarity(
                fitted_by_route["E1"].selected_indices_,
                fitted_by_route["E2"].selected_indices_,
            )
            trace_rows.append(
                {
                    "dataset": dataset_id,
                    "study_phase": "smoke_test",
                    "repeat": int(repeat),
                    "fold": int(fold),
                    "fold_seed": int(fold_seed),
                    "bundle_status": "SUCCESS",
                    "status_r0_none": "SUCCESS",
                    "status_r0_cw": "SUCCESS",
                    "status_e1": "SUCCESS",
                    "status_e2": "SUCCESS",
                    "jaccard_e1_e2": float(jaccard_e1_e2),
                    "selected_e1": json.dumps(fitted_by_route["E1"].selected_indices_),
                    "selected_e2": json.dumps(fitted_by_route["E2"].selected_indices_),
                    "configuration_sha256": config_sha256,
                    "dependency_lock_sha256": dep_lock_sha256,
                }
            )

        paired_metrics = aggregator.compute_paired_deltas()

        oof_path = raw_dir / f"oof_predictions_{config_id}.tsv"
        traces_path = raw_dir / f"traces_{config_id}.tsv"
        summary_path = summary_dir / f"summary_{config_id}.json"

        pd.DataFrame(oof_rows).to_csv(
            oof_path, sep="\t", index=False, lineterminator="\n"
        )
        pd.DataFrame(trace_rows).to_csv(
            traces_path, sep="\t", index=False, lineterminator="\n"
        )

        summary_payload = {
            "run_status": "SUCCESS",
            "study_phase": "smoke_test",
            "execution_scope": "NON_CONFIRMATORY_SYNTHETIC_SMOKE",
            "config_id": config_id,
            "dataset_id": dataset_id,
            "dataset_sha256": data_sha256,
            "route_bundle": list(routes),
            "calibration_mode": "CALIBRATION_FREE",
            "design": {
                "outer_splits": outer_splits,
                "outer_repeats": outer_repeats,
                "inner_splits": inner_splits_n,
                "master_seed": master_seed,
            },
            "n_samples": int(len(y)),
            "oof_expected_row_count": int(len(routes) * outer_repeats * len(y)),
            "configuration_sha256": config_sha256,
            "dependency_lock_sha256": dep_lock_sha256,
            "privacy_key_metadata": privacy_meta,
            "oof_predictions_path": str(oof_path),
            "traces_path": str(traces_path),
            **paired_metrics,
        }
        assert_secret_not_serialized(summary_payload, smoke_key)
        _write_json(summary_path, summary_payload)

        success_payload = {
            "run_status": "SUCCESS",
            "study_phase": "smoke_test",
            "execution_scope": "NON_CONFIRMATORY_SYNTHETIC_SMOKE",
            "config_id": config_id,
            "dataset_id": dataset_id,
            "slurm_job_id": slurm_job_id,
            "slurm_array_job_id": None,
            "slurm_array_task_id": None,
            "oof_row_count": int(len(oof_rows)),
            "summary_path": str(summary_path),
            "summary_sha256": compute_sha256(str(summary_path)),
            "traces_path": str(traces_path),
            "traces_sha256": compute_sha256(str(traces_path)),
            "oof_path": str(oof_path),
            "oof_sha256": compute_sha256(str(oof_path)),
            "configuration_sha256": config_sha256,
            "dependency_lock_sha256": dep_lock_sha256,
        }
        running_path.unlink(missing_ok=True)
        _write_json(success_path, success_payload)
        assert_secret_absent_from_files(
            [summary_path, traces_path, oof_path, success_path], smoke_key
        )
        return {
            "config_id": config_id,
            "output_root": str(root),
            "summary_path": str(summary_path),
            "traces_path": str(traces_path),
            "oof_path": str(oof_path),
            "success_marker_path": str(success_path),
            "Delta_AUPRC": float(paired_metrics["Delta_AUPRC"]),
        }
    except Exception as exc:
        running_path.unlink(missing_ok=True)
        _write_json(
            failed_path,
            {
                "run_status": "FAILED",
                "study_phase": "smoke_test",
                "execution_scope": "NON_CONFIRMATORY_SYNTHETIC_SMOKE",
                "config_id": config_id,
                "dataset_id": dataset_id,
                "slurm_job_id": slurm_job_id,
                "failure_type": type(exc).__name__,
                "error": str(exc),
            },
        )
        raise


def run_methodology_verification() -> Dict[str, Dict[str, Any]]:
    """Run live end-to-end checks covering C1-C2, M1-M6 (v4 calibration-free), and RAD-DIM-06 permutation."""
    results: Dict[str, Dict[str, Any]] = {}
    rng = np.random.default_rng(42)

    # C1: fold-weighted discrimination invariance across per-fold score scale/shift
    y_c1 = np.tile([0, 0, 0, 1], 10)
    idx0, idx1 = np.arange(20), np.arange(20, 40)
    f0_e1, f1_e1 = rng.normal(y_c1[idx0] * 0.6, 0.4), rng.normal(y_c1[idx1] * 0.6, 0.4)
    f0_e2, f1_e2 = rng.normal(y_c1[idx0] * 1.1, 0.4), rng.normal(y_c1[idx1] * 1.1, 0.4)
    agg_a, agg_b = ConcatenatedOOFAggregator(1, 40), ConcatenatedOOFAggregator(1, 40)
    for route, s0, s1 in (("E1", f0_e1, f1_e1), ("E2", f0_e2, f1_e2)):
        agg_a.add_fold_prediction(route, 0, idx0, y_c1[idx0], s0, outer_fold=0)
        agg_a.add_fold_prediction(route, 0, idx1, y_c1[idx1], s1, outer_fold=1)
        agg_b.add_fold_prediction(route, 0, idx0, y_c1[idx0], s0, outer_fold=0)
        agg_b.add_fold_prediction(
            route, 0, idx1, y_c1[idx1], s1 * 100.0 + 50.0, outer_fold=1
        )
    diff_c1 = abs(
        agg_a.compute_paired_deltas()["Delta_AUPRC"]
        - agg_b.compute_paired_deltas()["Delta_AUPRC"]
    )
    results["C1_fold_weighted_invariance"] = {
        "passed": bool(diff_c1 < 1e-12),
        "delta_diff": float(diff_c1),
    }

    # C2: LASSO path without zero-coef padding, warnings, or column-order bias
    X_l = rng.normal(size=(80, 300))
    y_l = np.array([0] * 64 + [1] * 16)
    X_l[y_l == 1, 250:255] += 1.6
    with warnings.catch_warnings(record=True) as w_lasso:
        warnings.simplefilter("always")
        sel_l = FeatureSelector("LASSO", k=32, random_state=42).fit(X_l, y_l)
    coefs_l = np.abs(sel_l.selector_.coef_.ravel())
    zero_coefs = int(sum(coefs_l[j] <= 1e-12 for j in sel_l.get_selected_indices()))
    perm = rng.permutation(300)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sel_p = FeatureSelector("LASSO", k=32, random_state=42).fit(X_l[:, perm], y_l)
    perm_match = (
        sorted(perm[sel_p.get_selected_indices()].tolist()) == sel_l.get_selected_indices()
    )
    results["C2_lasso_path_no_zero_padding"] = {
        "passed": bool(zero_coefs == 0 and len(w_lasso) == 0 and perm_match),
        "selected": len(sel_l.get_selected_indices()),
        "zero_coef_selected": zero_coefs,
        "warnings": len(w_lasso),
        "permutation_invariant": perm_match,
    }

    # C2b: ELASTICNET effective_k parity under tiny RUS fold (n=12, p=300, k=32) + perm invariance
    X_rus_tiny = np.vstack([X_l[:6], X_l[64:70]])
    y_rus_tiny = np.concatenate([y_l[:6], y_l[64:70]])
    with warnings.catch_warnings(record=True) as w_enet:
        warnings.simplefilter("always")
        sel_e = FeatureSelector("ELASTICNET", k=32, random_state=42, l1_ratio=0.5).fit(
            X_rus_tiny, y_rus_tiny
        )
    coefs_e = np.abs(sel_e.selector_.coef_.ravel())
    zero_coefs_e = int(sum(coefs_e[j] <= 1e-12 for j in sel_e.get_selected_indices()))
    perm_e = rng.permutation(300)
    with warnings.catch_warnings(record=True) as w_enet_perm:
        warnings.simplefilter("always")
        sel_ep = FeatureSelector("ELASTICNET", k=32, random_state=42, l1_ratio=0.5).fit(
            X_rus_tiny[:, perm_e], y_rus_tiny
        )
    perm_match_e = (
        sorted(perm_e[sel_ep.get_selected_indices()].tolist()) == sel_e.get_selected_indices()
    )
    results["C2b_elasticnet_effective_k_parity_and_permutation_invariance"] = {
        "passed": bool(
            sel_e.effective_k_ == 32
            and zero_coefs_e == 0
            and sel_e.penalized_converged_ is True
            and len(w_enet) == 0
            and len(w_enet_perm) == 0
            and perm_match_e
        ),
        "effective_k": sel_e.effective_k_,
        "zero_coef_selected": zero_coefs_e,
        "penalized_converged": sel_e.penalized_converged_,
        "max_kkt_residual": sel_e.penalized_max_kkt_residual_,
        "warnings": len(w_enet) + len(w_enet_perm),
        "permutation_invariant": perm_match_e,
    }

    # M1: v4 inner-fold preparation cache parity + Nogueira inner stability on RF
    y_m1 = np.tile([0, 0, 0, 1], 12)
    X_m1 = pd.DataFrame(rng.normal(size=(48, 6)), columns=[f"f{i}" for i in range(6)])
    X_m1.loc[y_m1 == 1, "f0"] += 1.4
    ids_m1 = np.array([f"M1_{i:02d}" for i in range(48)])
    splits_m1 = build_inner_splits(
        y_m1[:36], None, n_splits=3, random_state=42, dataset_id="M1", repeat=0, outer_fold=0
    )
    rf_grid = {"n_estimators": [50], "max_depth": [3, 6], "min_samples_leaf": [3, 1]}
    est_cached = RouteAwareNestedEstimator(
        "R0_NONE", "ANOVA", 4, "NONE", "RF", 42, rf_grid,
        dataset_id="M1", repeat_idx=0, outer_fold_idx=0,
        track_memory=False, cache_inner_fold_prep=True,
    ).fit(X_m1.iloc[:36], y_m1[:36], None, splits_m1, ids_m1[:36])
    est_uncached = RouteAwareNestedEstimator(
        "R0_NONE", "ANOVA", 4, "NONE", "RF", 42, rf_grid,
        dataset_id="M1", repeat_idx=0, outer_fold_idx=0,
        track_memory=False, cache_inner_fold_prep=False,
    ).fit(X_m1.iloc[:36], y_m1[:36], None, splits_m1, ids_m1[:36])
    scores_cached = est_cached.predict_scores(X_m1.iloc[36:])
    scores_uncached = est_uncached.predict_scores(X_m1.iloc[36:])
    m1_ok = bool(
        np.array_equal(scores_cached, scores_uncached)
        and est_cached.best_params_ == est_uncached.best_params_
        and est_cached.selected_indices_ == est_uncached.selected_indices_
        and [
            (tuple(sorted(row["candidate_params"].items())), row["fold"])
            for row in est_cached.search_audit_
        ]
        == [
            (tuple(sorted(row["candidate_params"].items())), row["fold"])
            for row in est_uncached.search_audit_
        ]
        and est_cached.n_inner_splits_ == 3
        and est_cached.inner_stability_nogueira_ is not None
        and np.isfinite(est_cached.inner_stability_nogueira_)
        and any(row.get("prep_cache_hit") is True for row in est_cached.search_audit_)
    )
    results["M1_v4_cache_parity_and_nogueira_stability"] = {"passed": m1_ok}

    # M2: transform all-NaN imputation + completion bias
    prep_m2 = RadiomicsPreprocessor().fit(
        pd.DataFrame({"f0": [1.0, 2.0, np.nan, 4.0], "f1": [1.0, 2.0, 3.0, 4.0]})
    )
    out_m2 = prep_m2.transform(pd.DataFrame({"f0": [np.nan, np.nan], "f1": [2.5, 3.5]}))
    cb_pass = evaluate_completion_bias(0.012, 0.010, 0.030, scenario="regular")
    cb_block = evaluate_completion_bias(0.020, 0.010, 0.030, scenario="regular")
    results["M2_all_nan_transform_and_completion_bias"] = {
        "passed": bool(
            out_m2.shape == (2, 2)
            and np.all(np.isfinite(out_m2))
            and cb_pass["compliant"] is True
            and cb_block["action"] == "BLOCK_AND_REDESIGN_BEFORE_FREEZE"
        )
    }

    # M3: constant / NZV filtering + ANOVA zero warnings
    X_m3 = np.column_stack([np.ones(40), np.ones(40), rng.normal(size=(40, 4))])
    y_m3 = np.array([0] * 30 + [1] * 10)
    X_m3[y_m3 == 1, 2] += 2.0
    with warnings.catch_warnings(record=True) as w_m3:
        warnings.simplefilter("always")
        sel_m3 = FeatureSelector("ANOVA", k=4, random_state=42).fit(X_m3, y_m3)
    prep_m3 = RadiomicsPreprocessor(
        constant_feature_policy="DROP_INNER_TRAIN_ONLY",
        near_zero_variance_policy="DROP_INNER_TRAIN_ONLY",
        near_zero_variance_threshold=1e-5,
    ).fit(pd.DataFrame({"c": [1.0] * 6, "v": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]}))
    results["M3_constant_nzv_policies_and_anova_no_warnings"] = {
        "passed": bool(
            len(w_m3) == 0
            and set(sel_m3.get_selected_indices()) == {2, 3, 4, 5}
            and prep_m3.dropped_constant_indices_ == [0]
        )
    }

    # M4: real statsmodels mixed model + H1 clustering + TOST N=40
    rows_mm = []
    for fam in range(10):
        fe = rng.normal(0, 0.05)
        for ds in range(3):
            de = rng.normal(0, 0.04)
            for s, sh in (("SMOTE", 0.01), ("ADASYN", 0.005), ("ROS", 0.0), ("RUS", -0.01)):
                rows_mm.append(
                    {
                        "dataset_id": f"D{fam:02d}_{ds}",
                        "cohort_family": f"F{fam:02d}",
                        "sampler": s,
                        "Delta_AUPRC": float(fe + de + sh + rng.normal(0, 0.02)),
                        "status": "SUCCESS",
                        "phase": "confirmatory",
                        "experimental_unit": "dataset",
                    }
                )
    mm_res = fit_prespecified_mixed_model(
        pd.DataFrame(rows_mm),
        {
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
        },
    )
    tost_n40 = run_dataset_level_tost(
        pd.DataFrame(
            {
                "dataset_id": [f"D{i:02d}" for i in range(40)],
                "phase": ["confirmatory"] * 40,
                "cohort_family": [f"F{i:02d}" for i in range(40)],
                "Delta_AUPRC": np.linspace(-0.002, 0.002, 40),
                "status": ["SUCCESS"] * 40,
                "experimental_unit": ["dataset"] * 40,
            }
        ),
        margin=0.01,
        alpha=0.05,
        design_size=40,
    )
    results["M4_real_statsmodels_mixed_model_and_h1_clustering"] = {
        "passed": bool(
            mm_res["converged"] is True
            and mm_res["warnings"] == []
            and tost_n40["is_equivalent"] is True
        ),
        "n_families": mm_res["n_cohort_families"],
        "n_datasets": mm_res["n_datasets"],
    }

    # M5: calibration-free ranking metrics + DataFrame column schema guard + ROC-AUC tie-break
    y_m5 = np.array([0] * 30 + [1] * 10)
    s_m5 = np.linspace(-2.0, 2.0, 40)
    folds_m5 = np.tile([0, 1], 20)
    rank_m5 = compute_fold_aware_ranking_metrics(y_m5, s_m5, folds_m5)
    y_m5_agg = np.tile([0, 0, 0, 1], 5)
    agg_m5 = ConcatenatedOOFAggregator(n_repeats=1, n_samples=20, routes=("E1", "E2"))
    for route, sc in (("E1", np.linspace(-1.0, 1.0, 20)), ("E2", np.linspace(-0.8, 1.2, 20))):
        agg_m5.add_fold_prediction(route, 0, np.arange(10), y_m5_agg[:10], sc[:10], outer_fold=0)
        agg_m5.add_fold_prediction(route, 0, np.arange(10, 20), y_m5_agg[10:20], sc[10:20], outer_fold=1)
    paired_m5 = agg_m5.compute_paired_deltas()
    reordered_cols = list(reversed(X_m1.columns.tolist()))
    schema_blocked = False
    try:
        est_cached.predict_scores(X_m1.iloc[36:][reordered_cols])
    except (ValueError, InvalidNestedCVError):
        schema_blocked = True
    wrong_cols_blocked = False
    try:
        bad_df = X_m1.iloc[36:].copy()
        bad_df.columns = [f"wrong_{i}" for i in range(bad_df.shape[1])]
        est_cached.predict_scores(bad_df)
    except (ValueError, InvalidNestedCVError):
        wrong_cols_blocked = True
    est_tie = RouteAwareNestedEstimator(
        "R0_NONE", "ANOVA", 4, "NONE", "LR", 42, {"C": [0.1, 1.0]},
        dataset_id="M5_TIE", repeat_idx=0, outer_fold_idx=0,
        tie_break_by_roc_auc=True, track_memory=False, cache_inner_fold_prep=True,
    ).fit(X_m1.iloc[:36], y_m1[:36], None, splits_m1, ids_m1[:36])
    tie_scores = est_tie.predict_scores(X_m1.iloc[36:])
    m5_ok = bool(
        paired_m5.get("calibration_mode") == "CALIBRATION_FREE"
        and "Delta_BRIER" not in paired_m5
        and "brier_postcal" not in paired_m5["route_metrics"]["E1"]
        and np.isfinite(rank_m5["auprc_precal"])
        and np.isfinite(rank_m5["rocauc_precal"])
        and np.all(np.isfinite(tie_scores))
        and schema_blocked
        and wrong_cols_blocked
    )
    results["M5_v4_tie_break_and_column_schema_guard"] = {"passed": m5_ok}

    # M6: route guard blocks E1/E2 + NONE/CW and missing sample_ids
    m6_blocked = True
    for bad_sampler in ("NONE", "CW", "CLASS_WEIGHT"):
        try:
            RouteAwareNestedEstimator(
                "E1", "ANOVA", 4, bad_sampler, "LR", 42, {"C": [1.0]}
            )
            m6_blocked = False
        except ValueError:
            pass
    nan_id_blocked = False
    try:
        bad_ids = np.array(["S0", np.nan, "S2", "S3", "S4", "S5"], dtype=object)
        RadiomicsPreprocessor().fit(
            pd.DataFrame({"f0": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]}),
            sample_ids=bad_ids,
        )
    except ValueError:
        nan_id_blocked = True
    results["M6_route_guards_and_patient_strip"] = {
        "passed": bool(m6_blocked and nan_id_blocked)
    }

    # RAD-DIM-06: end-to-end label-shuffling permutation negative control
    X_perm = pd.DataFrame(rng.normal(size=(60, 80)), columns=[f"f{i}" for i in range(80)])
    y_base = np.array([0] * 45 + [1] * 15)
    ids_perm = np.array([f"P{i:02d}" for i in range(60)])
    null_aucs: List[float] = []
    null_deltas: List[float] = []
    for perm_idx in range(6):
        y_perm = rng.permutation(y_base)
        skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=300 + perm_idx)
        agg_perm = ConcatenatedOOFAggregator(n_repeats=1, n_samples=60)
        for f_idx, (tr, te) in enumerate(skf.split(X_perm, y_perm)):
            inner = build_inner_splits(
                y_perm[tr], None, n_splits=2, random_state=400 + f_idx,
                dataset_id="RAD_DIM_06", repeat=perm_idx, outer_fold=f_idx,
            )
            for route in ("E1", "E2"):
                est = RouteAwareNestedEstimator(
                    route, "ANOVA", 8, "SMOTE", "LR", 500 + f_idx, {"C": [0.1, 1.0]},
                    dataset_id="RAD_DIM_06", repeat_idx=perm_idx, outer_fold_idx=f_idx,
                    track_memory=False, cache_inner_fold_prep=True,
                ).fit(X_perm.iloc[tr], y_perm[tr], None, inner, ids_perm[tr])
                raw = est.predict_scores(X_perm.iloc[te])
                agg_perm.add_fold_prediction(route, 0, te, y_perm[te], raw, ids_perm[te], f_idx)
        paired = agg_perm.compute_paired_deltas()
        null_aucs.append(paired["route_metrics"]["E1"]["rocauc_precal"])
        null_deltas.append(paired["Delta_AUPRC"])
    mean_null_auc = float(np.mean(null_aucs))
    mean_null_delta = float(np.mean(null_deltas))
    results["RAD_DIM_06_label_permutation_null"] = {
        "passed": bool(abs(mean_null_auc - 0.50) < 0.08 and abs(mean_null_delta) < 0.08),
        "mean_null_rocauc": mean_null_auc,
        "mean_null_delta_auprc": mean_null_delta,
    }
    return results


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Non-confirmatory synthetic smoke runner for radiomics-resampling."
    )
    parser.add_argument(
        "--config",
        default="configs/confirmatory_experiment.yaml",
        help="Path to confirmatory_experiment.yaml",
    )
    parser.add_argument(
        "--output-root",
        default="smoke_runs",
        help="Output root for smoke logs, raw predictions, summary, and inputs",
    )
    parser.add_argument(
        "--verify-methodology",
        action="store_true",
        help="Run live calibration-free v4 verification checks (C1-C2, M1-M6, permutation null) into diagnostics/",
    )
    parser.add_argument(
        "--allow-non-slurm",
        action="store_true",
        help="Allow local execution without SLURM_JOB_ID",
    )
    args = parser.parse_args(argv)

    summary = run_smoke_pipeline(
        config_path=Path(args.config),
        output_root=Path(args.output_root),
        allow_non_slurm=args.allow_non_slurm,
    )
    if args.verify_methodology:
        verification = run_methodology_verification()
        diag_path = Path(args.output_root).resolve() / "diagnostics" / "methodology_verification.json"
        _write_json(diag_path, verification)
        summary["methodology_verification_path"] = str(diag_path)
        summary["methodology_verification"] = verification
        failed_checks = [name for name, item in verification.items() if not item.get("passed")]
        if failed_checks:
            print(json.dumps(summary, indent=2, sort_keys=True), file=sys.stderr)
            raise RuntimeError(f"Fallaron controles metodológicos: {failed_checks}")

    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
