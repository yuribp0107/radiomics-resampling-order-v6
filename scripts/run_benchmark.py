"""Direct, pragmatic paired benchmark runner with sampler-isolated failure tracking."""

from __future__ import annotations

import os

for _blas_env in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ.setdefault(_blas_env, "1")

import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait as wait_futures
import hashlib
import itertools
import json
import platform
import sys
import tempfile
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

_SRC_ROOT = Path(__file__).resolve().parents[1] / "src"
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

from scipy.stats import spearmanr

from radiomics_resampling.analysis import (
    H1_CORE_SAMPLERS,
    H1_SECONDARY_SAMPLERS,
    ConfirmatoryInferenceError,
    aggregate_decoupled_benchmark_effects,
    apply_holm_to_summary_dict,
    audit_effective_k_asymmetry,
    audit_observed_dataset_attrition,
    run_conditional_adasyn_analysis,
    run_h1_dataset_level_inference,
    summarize_dataset_level_effects,
)
from radiomics_resampling.calibration import apply_prior_shift_calibration
from radiomics_resampling.configuration import (
    canonical_config_sha256,
    get_model_grid,
    load_experiment_config,
    resolve_audit_key,
)
from radiomics_resampling.evaluation import (
    ConcatenatedOOFAggregator,
    SecondaryCalibrationOOFAggregator,
    audit_radiomics_table_diagnostics,
    evaluate_volume_baseline_and_confounding,
    require_identical_baseline_digests,
)
from radiomics_resampling.loaders import (
    DatasetLoader,
    canonicalize_minority_target,
    is_identifier_column,
)
from radiomics_resampling.preprocessing import (
    compute_fold_selection_stability,
    compute_jaccard_similarity,
)
from radiomics_resampling.scientific_contract import (
    PairingSignature,
    RouteSpecification,
    assert_e1_e2_order_only,
    assert_exact_pairing,
    assert_order_sampler_eligible,
    assert_r0_weighting_only,
)
from radiomics_resampling.training import (
    RouteAwareNestedEstimator,
    build_inner_splits,
)
from radiomics_resampling.utils import GeometricResamplingError, compute_sha256
from radiomics_resampling.validation import (
    capture_reproducibility_metadata,
    capture_source_revision,
)

ROUTES = ("R0_NONE", "R0_CW", "E1", "E2")
SAMPLER_POOLED_FAMILY = {
    "SMOTE": "SYNTHETIC_GEOMETRIC",
    "ADASYN": "SYNTHETIC_GEOMETRIC",
    "ROS": "RANDOM_OVERSAMPLING",
    "RUS": "UNDERSAMPLING",
}


def _atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(content)
            handle.flush()
        os.replace(tmp_path, path)
    finally:
        tmp_path.unlink(missing_ok=True)


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    _atomic_write_text(
        path, json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n"
    )


def _pick_column(columns: Sequence[str], candidates: Sequence[str]) -> Optional[str]:
    lower_map = {str(col).lower(): str(col) for col in columns}
    for cand in candidates:
        hit = lower_map.get(cand.lower())
        if hit is not None:
            return hit
    return None


def _prepare_dataset_frame(
    df: pd.DataFrame,
    *,
    dataset_id: str,
    data_sha256: str,
    audit_key: bytes,
    outer_splits: int,
    inner_splits: int,
    min_minority_count: Optional[int],
    min_imbalance_ratio: Optional[float],
) -> Tuple[Optional[Tuple[pd.DataFrame, np.ndarray, Optional[np.ndarray], np.ndarray]], Dict[str, Any]]:
    """Extract clean feature matrix, canonical minority=1 target, optional patient groups, and eligibility log."""
    base_meta: Dict[str, Any] = {
        "dataset_id": dataset_id,
        "dataset_sha256": data_sha256,
        "eligible": False,
        "exclusion_reason": None,
    }
    if df.empty or df.columns.duplicated().any():
        base_meta["exclusion_reason"] = "EMPTY_OR_DUPLICATE_COLUMNS"
        return None, base_meta

    target_col = _pick_column(df.columns, ("target", "label", "y"))
    if target_col is None:
        base_meta["exclusion_reason"] = "NO_BINARY_TARGET_COLUMN"
        return None, base_meta

    y_num = pd.to_numeric(df[target_col], errors="coerce")
    if y_num.isna().any() or set(np.unique(y_num.to_numpy(dtype=float))) != {0.0, 1.0}:
        base_meta["exclusion_reason"] = "NON_BINARY_OR_MISSING_TARGET"
        return None, base_meta
    y, polarity_meta = canonicalize_minority_target(y_num.to_numpy(dtype=int))

    id_col = _pick_column(df.columns, ("patient_id", "id"))
    groups: Optional[np.ndarray] = None
    n_subjects = int(len(df))
    if id_col is not None:
        raw_ids = df[id_col].astype(str).str.strip()
        if df[id_col].isna().any() or raw_ids.eq("").any():
            base_meta["exclusion_reason"] = f"MISSING_IDS_IN_{id_col}"
            return None, base_meta
        n_subjects = int(raw_ids.nunique())
        if bool(raw_ids.duplicated().any()):
            groups = raw_ids.to_numpy(dtype=str)

    family_col = _pick_column(df.columns, ("cohort_family",))
    exclude = {target_col}
    if id_col is not None:
        exclude.add(id_col)
    if family_col is not None:
        exclude.add(family_col)
    extra_ids = [
        str(col)
        for col in df.columns
        if col not in exclude and is_identifier_column(str(col))
    ]
    diagnostics_cols = [
        str(col)
        for col in df.columns
        if col not in exclude
        and col not in set(extra_ids)
        and str(col).strip().lower().startswith("diagnostics_")
    ]
    excluded_cols = set(extra_ids) | set(diagnostics_cols)
    feature_cols = [
        str(col)
        for col in df.columns
        if col not in exclude and col not in excluded_cols
    ]
    if not feature_cols:
        base_meta["exclusion_reason"] = "NO_FEATURE_COLUMNS"
        return None, base_meta

    X = df[feature_cols].copy()
    for col in feature_cols:
        X[col] = pd.to_numeric(X[col], errors="coerce")
    if X.isna().all(axis=0).any():
        base_meta["exclusion_reason"] = "ALL_MISSING_FEATURE_COLUMN"
        return None, base_meta
    arr = X.to_numpy(dtype=float)
    if np.isinf(arr).any():
        base_meta["exclusion_reason"] = "INFINITE_FEATURE_VALUE"
        return None, base_meta

    n_samples = int(len(y))
    n_pos = int(np.sum(y == 1))
    n_neg = int(n_samples - n_pos)
    n_min = min(n_pos, n_neg)
    n_maj = max(n_pos, n_neg)
    ir = float(n_maj / max(1, n_min))
    n_features = int(X.shape[1])

    base_meta.update(
        {
            "cohort_family": (
                str(df[family_col].iloc[0]).strip()
                if family_col is not None and pd.notna(df[family_col].iloc[0])
                else dataset_id
            ),
            "n_samples": n_samples,
            "n_subjects": n_subjects,
            "n_features": n_features,
            "n_positives": n_pos,
            "n_minority": n_min,
            "p_over_n": float(n_features / max(1, n_samples)),
            "imbalance_ratio": ir,
            "requires_group_kfold": groups is not None,
            "excluded_id_columns": extra_ids,
            "excluded_diagnostics_columns": diagnostics_cols,
            "target_polarity": polarity_meta,
        }
    )

    if groups is not None:
        pos_groups = len(set(groups[y == 1]))
        neg_groups = len(set(groups[y == 0]))
        if pos_groups < outer_splits or neg_groups < outer_splits:
            base_meta["exclusion_reason"] = (
                f"INSUFFICIENT_GROUPS_FOR_{outer_splits}_OUTER_SPLITS"
            )
            return None, base_meta
    elif n_min < outer_splits:
        base_meta["exclusion_reason"] = (
            f"INSUFFICIENT_MINORITY_FOR_{outer_splits}_OUTER_SPLITS"
        )
        return None, base_meta

    if min_minority_count is not None and n_min < int(min_minority_count):
        base_meta["exclusion_reason"] = f"N_MINORITY_BELOW_{min_minority_count}"
        return None, base_meta
    if min_imbalance_ratio is not None and ir < float(min_imbalance_ratio):
        base_meta["exclusion_reason"] = f"IMBALANCE_RATIO_BELOW_{min_imbalance_ratio}"
        return None, base_meta

    sample_ids, _ = DatasetLoader.make_audit_surrogates(
        dataset_id, data_sha256, len(y), groups, audit_key
    )
    base_meta["eligible"] = True
    return (X, y, groups, sample_ids), base_meta


def _load_radmlbench_tables(
    dataset_names: Optional[Sequence[str]], *, load_all: bool, cache_dir: Path
) -> List[Tuple[str, pd.DataFrame, str]]:
    try:
        import radMLBench  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "radMLBench no está instalado en este entorno; use --input-csv o --datasets-dir."
        ) from exc

    available = sorted(str(name) for name in radMLBench.listDatasets())
    selected = available if load_all else list(dataset_names or [])
    cache_dir.mkdir(parents=True, exist_ok=True)
    loaded: List[Tuple[str, pd.DataFrame, str]] = []
    for ds_id in selected:
        if ds_id not in set(available):
            raise KeyError(f"Dataset '{ds_id}' no existe en radMLBench.listDatasets().")
        df = radMLBench.loadData(ds_id)
        cached = cache_dir / f"{ds_id}.csv.gz"
        if not cached.exists():
            df.to_csv(cached, index=False, compression="gzip", lineterminator="\n")
        loaded.append((ds_id, df, compute_sha256(str(cached))))
    return loaded


def _load_csv_tables(
    input_csvs: Sequence[str], datasets_dir: Optional[str]
) -> List[Tuple[str, pd.DataFrame, str]]:
    paths: List[Path] = [Path(p).resolve() for p in input_csvs]
    if datasets_dir is not None:
        dir_p = Path(datasets_dir).resolve()
        if not dir_p.is_dir():
            raise FileNotFoundError(f"--datasets-dir no encontrado: {dir_p}")
        for pattern in ("*.csv", "*.csv.gz"):
            paths.extend(sorted(dir_p.glob(pattern)))
    deduped: List[Path] = []
    seen: set[Path] = set()
    for p in paths:
        if not p.is_file():
            raise FileNotFoundError(f"Archivo CSV no encontrado: {p}")
        if p not in seen:
            seen.add(p)
            deduped.append(p)
    loaded: List[Tuple[str, pd.DataFrame, str]] = []
    for p in deduped:
        stem = p.name[:-7] if p.name.endswith(".csv.gz") else p.stem
        loaded.append((stem, pd.read_csv(p), compute_sha256(str(p))))
    return loaded


def _outer_split_hash(
    outer_splits_list: Sequence[Tuple[int, int, np.ndarray, np.ndarray]]
) -> str:
    payload = [
        {"repeat": int(r), "fold": int(f), "train": tr.tolist(), "test": te.tolist()}
        for r, f, tr, te in outer_splits_list
    ]
    return hashlib.sha256(
        json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
    ).hexdigest()


def _compute_volume_spearman_map(
    X: pd.DataFrame, primary_volume_column: Optional[str]
) -> Dict[int, float]:
    """Precompute |Spearman rho| against the primary ROI volume column once per dataset."""
    if not primary_volume_column or primary_volume_column not in X.columns:
        return {}
    vol_vals = pd.to_numeric(X[primary_volume_column], errors="coerce").to_numpy(dtype=float)
    corr_map: Dict[int, float] = {}
    for col_idx in range(X.shape[1]):
        other_vals = pd.to_numeric(X.iloc[:, col_idx], errors="coerce").to_numpy(dtype=float)
        valid = np.isfinite(vol_vals) & np.isfinite(other_vals)
        if int(np.sum(valid)) < 3:
            continue
        if np.std(vol_vals[valid]) <= 1e-12 or np.std(other_vals[valid]) <= 1e-12:
            continue
        with np.errstate(divide="ignore", invalid="ignore"):
            rho, _ = spearmanr(vol_vals[valid], other_vals[valid])
        if np.isfinite(rho):
            corr_map[int(col_idx)] = float(abs(rho))
    return corr_map


def _execute_benchmark_task(task: Dict[str, Any]) -> Dict[str, Any]:
    """Run one paired 4-route (dataset, sampler, selector, k, classifier) unit isolated from other samplers."""
    t_task0 = time.perf_counter()
    ds_id = str(task["dataset_id"])
    cohort_family = str(task["cohort_family"])
    sampler = str(task["sampler"]).upper()
    selector = str(task["selector"]).upper()
    k_val = int(task["k"])
    classifier = str(task["classifier"]).upper()
    assert_order_sampler_eligible(sampler, SAMPLER_POOLED_FAMILY[sampler])

    X: pd.DataFrame = task["X"]
    y: np.ndarray = task["y"]
    groups: Optional[np.ndarray] = task["groups"]
    sample_ids: np.ndarray = task["sample_ids"]
    param_grid: Dict[str, list] = task["param_grid"]
    master_seed = int(task["master_seed"])
    outer_splits_n = int(task["outer_splits"])
    outer_repeats_n = int(task["outer_repeats"])
    inner_splits_n = int(task["inner_splits"])
    k_neighbors_default = int(task["k_neighbors_default"])
    elasticnet_l1_ratio = float(task["elasticnet_l1_ratio"])
    mi_n_bins = int(task.get("mi_n_bins", 5))
    mi_miller_madow = bool(task.get("mi_miller_madow", True))
    const_policy = str(task["constant_feature_policy"])
    nzv_policy = str(task["near_zero_variance_policy"])
    vol_corr_by_col: Dict[int, float] = dict(task.get("volume_corr_by_col") or {})
    out_file = Path(task["task_output_path"])

    outer_splits_list = list(
        DatasetLoader.get_outer_cv_splits(
            X,
            y,
            groups=groups,
            n_splits=outer_splits_n,
            n_repeats=outer_repeats_n,
            random_state=master_seed,
            dataset_id=ds_id,
        )
    )
    outer_hash = _outer_split_hash(outer_splits_list)
    repeat_fold_assign: Dict[int, Tuple[int, ...]] = {}
    for r_idx in range(outer_repeats_n):
        vec = [0] * len(y)
        for rr, ff, _, te in outer_splits_list:
            if rr == r_idx:
                for iv in te:
                    vec[int(iv)] = int(ff)
        repeat_fold_assign[r_idx] = tuple(vec)

    aggregator = ConcatenatedOOFAggregator(
        n_repeats=outer_repeats_n,
        n_samples=len(y),
        routes=ROUTES,
    )
    cal_aggregator: Optional[SecondaryCalibrationOOFAggregator] = None
    calibration_applicable: Optional[bool] = None

    selected_folds_by_route: Dict[str, List[List[int]]] = {r: [] for r in ROUTES}
    inner_nogueira_by_route: Dict[str, List[float]] = {r: [] for r in ROUTES}
    inner_jaccard_by_route: Dict[str, List[float]] = {r: [] for r in ROUTES}
    outer_train_auprc_by_route: Dict[str, List[float]] = {r: [] for r in ROUTES}
    outer_train_rocauc_by_route: Dict[str, List[float]] = {r: [] for r in ROUTES}

    trace_rows: List[Dict[str, Any]] = []
    jaccards: List[float] = []
    failed_exc: Optional[Exception] = None
    failing_route: Optional[str] = None
    failure_stage = "FOUR_ROUTE_OUTER_FOLDS"

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        warnings.filterwarnings(
            "ignore",
            message=r".*disp.*iprint.*L-BFGS-B.*",
            category=DeprecationWarning,
        )
        for repeat, fold, train_idx, test_idx in outer_splits_list:
            inner_splits = build_inner_splits(
                y[train_idx],
                groups[train_idx] if groups is not None else None,
                n_splits=inner_splits_n,
                random_state=master_seed,
                dataset_id=ds_id,
                repeat=int(repeat),
                outer_fold=int(fold),
            )
            fitted_by_route: Dict[str, RouteAwareNestedEstimator] = {}
            route_specs: Dict[str, RouteSpecification] = {}
            fold_duration_ms: Dict[str, float] = {}
            route_statuses = {r: "NOT_STARTED" for r in ROUTES}
            try:
                for route in ROUTES:
                    route_sampler = "NONE" if route.startswith("R0_") else sampler
                    t_r0 = time.perf_counter_ns()
                    est = RouteAwareNestedEstimator(
                        route=route,
                        selector=selector,
                        k=k_val,
                        sampler=route_sampler,
                        classifier=classifier,
                        random_state=master_seed,
                        param_grid=param_grid,
                        allow_explicit_ros=(sampler == "ROS"),
                        constant_feature_policy=const_policy,
                        near_zero_variance_policy=nzv_policy,
                        k_neighbors_default=k_neighbors_default,
                        dataset_id=ds_id,
                        repeat_idx=int(repeat),
                        outer_fold_idx=int(fold),
                        track_memory=False,
                        cache_inner_fold_prep=True,
                        elasticnet_l1_ratio=elasticnet_l1_ratio,
                        mi_n_bins=mi_n_bins,
                        mi_miller_madow=mi_miller_madow,
                    ).fit(
                        X.iloc[train_idx],
                        y[train_idx],
                        groups[train_idx] if groups is not None else None,
                        inner_splits,
                        sample_ids[train_idx],
                    )
                    scores = est.predict_scores(X.iloc[test_idx])
                    fold_duration_ms[route] = round((time.perf_counter_ns() - t_r0) / 1e6, 4)
                    aggregator.add_fold_prediction(
                        route=route,
                        repeat_idx=repeat,
                        test_indices=test_idx,
                        y_true_fold=y[test_idx],
                        raw_scores_fold=scores,
                        sample_ids_fold=sample_ids[test_idx],
                        outer_fold=fold,
                    )
                    probs_raw = est.predict_proba_positive(X.iloc[test_idx])
                    if calibration_applicable is None:
                        calibration_applicable = probs_raw is not None
                        if calibration_applicable:
                            cal_aggregator = SecondaryCalibrationOOFAggregator(
                                n_repeats=outer_repeats_n,
                                n_samples=len(y),
                                routes=ROUTES,
                            )
                    if probs_raw is not None:
                        assert cal_aggregator is not None
                        pi_real_fold = float(np.mean(y[train_idx] == 1))
                        pi_train_fold = float(est.sampler_metrics_["pi_train_effective"])
                        probs_ps = (
                            probs_raw.copy()
                            if route == "R0_NONE"
                            else apply_prior_shift_calibration(
                                probs_raw, pi_train=pi_train_fold, pi_real=pi_real_fold
                            )
                        )
                        cal_aggregator.add_fold_probabilities(
                            route=route,
                            repeat_idx=repeat,
                            test_indices=test_idx,
                            y_true_fold=y[test_idx],
                            raw_probs_fold=probs_raw,
                            prior_shift_probs_fold=probs_ps,
                        )
                    selected_folds_by_route[route].append(list(est.selected_indices_))
                    if est.inner_stability_nogueira_ is not None:
                        inner_nogueira_by_route[route].append(float(est.inner_stability_nogueira_))
                    if est.inner_stability_jaccard_ is not None:
                        inner_jaccard_by_route[route].append(float(est.inner_stability_jaccard_))
                    if est.outer_train_auprc_ is not None:
                        outer_train_auprc_by_route[route].append(float(est.outer_train_auprc_))
                    if est.outer_train_roc_auc_ is not None:
                        outer_train_rocauc_by_route[route].append(float(est.outer_train_roc_auc_))

                    route_sample_ids = [""] * len(y)
                    assert est.fitted_route_ is not None
                    fit_ids = est.fitted_route_.preprocessor.fit_sample_ids_.tolist()
                    for pos_i, ds_i in enumerate(train_idx):
                        route_sample_ids[int(ds_i)] = str(fit_ids[pos_i])
                    for ds_i in test_idx:
                        route_sample_ids[int(ds_i)] = str(sample_ids[int(ds_i)])
                    budget_hash = hashlib.sha256(
                        json.dumps(
                            {
                                "param_grid": est.param_grid,
                                "inner_splits": int(est.n_inner_splits_),
                                "k_neighbors_default": int(est.k_neighbors_default),
                                "elasticnet_l1_ratio": float(est.elasticnet_l1_ratio),
                                "mi_n_bins": int(est.mi_n_bins),
                                "mi_miller_madow": bool(est.mi_miller_madow),
                            },
                            sort_keys=True,
                            separators=(",", ":"),
                        ).encode("utf-8")
                    ).hexdigest()
                    pairing = PairingSignature(
                        outer_split_hash=outer_hash,
                        inner_split_hash=str(est.inner_split_hash_),
                        sample_ids=tuple(route_sample_ids),
                        labels=tuple(int(v) for v in y),
                        outer_folds=repeat_fold_assign[int(repeat)],
                        selector=str(est.selector_name),
                        k=int(est.sampler_metrics_["requested_k"]),
                        classifier=str(est.classifier_name),
                        oof_policy="FOLD_WEIGHTED_DISCRIMINATION_WITHIN_REPEAT",
                        seed=int(est.random_state),
                        tuning_budget_hash=budget_hash,
                    )
                    fitted_by_route[route] = est
                    route_statuses[route] = "SUCCESS"
                    route_specs[route] = RouteSpecification(
                        route=str(est.route),
                        operations=tuple(est.sampler_metrics_["operation_order"]),
                        sampler=str(est.sampler_name),
                        class_weighting=bool(
                            getattr(est.fitted_route_.classifier, "class_weight", None) is not None
                        ),
                        pairing=pairing,
                    )
                assert_r0_weighting_only(route_specs["R0_NONE"], route_specs["R0_CW"])
                assert_e1_e2_order_only(route_specs["E1"], route_specs["E2"])
                assert_exact_pairing(route_specs["R0_NONE"].pairing, route_specs["E1"].pairing)
            except Exception as exc:
                failed_exc = exc
                failing_route = next((r for r in ROUTES if route_statuses[r] != "SUCCESS"), ROUTES[-1])
                diag = dict(getattr(exc, "diagnostics", {}) or {})
                bundle_status = (
                    "FAILED_GEOMETRIC_UNSUITABLE"
                    if isinstance(exc, GeometricResamplingError)
                    else "FAILED_OTHER"
                )
                trace_rows.append(
                    {
                        "dataset_id": ds_id,
                        "cohort_family": cohort_family,
                        "sampler": sampler,
                        "selector": selector,
                        "k": int(k_val),
                        "classifier": classifier,
                        "repeat": int(repeat),
                        "fold": int(fold),
                        "bundle_status": bundle_status,
                        "failing_route": failing_route,
                        "failure_type": type(exc).__name__,
                        "adasyn_failure_reason": diag.get("adasyn_failure_reason"),
                        "n_boundary_minority": diag.get("n_boundary_minority"),
                        "mean_majority_neighbor_ratio": diag.get("mean_majority_neighbor_ratio"),
                        "effective_k_e1": (
                            fitted_by_route["E1"].sampler_metrics_.get("effective_k_")
                            if "E1" in fitted_by_route
                            else None
                        ),
                        "effective_k_e2": (
                            fitted_by_route["E2"].sampler_metrics_.get("effective_k_")
                            if "E2" in fitted_by_route
                            else None
                        ),
                        "penalized_converged_e1": (
                            fitted_by_route["E1"].sampler_metrics_.get("penalized_converged_")
                            if "E1" in fitted_by_route
                            else None
                        ),
                        "penalized_converged_e2": (
                            fitted_by_route["E2"].sampler_metrics_.get("penalized_converged_")
                            if "E2" in fitted_by_route
                            else None
                        ),
                        "error_summary": f"{type(exc).__name__}: {exc}",
                    }
                )
                break

            sm1 = fitted_by_route["E1"].sampler_metrics_
            sm2 = fitted_by_route["E2"].sampler_metrics_
            jaccards.append(
                compute_jaccard_similarity(
                    fitted_by_route["E1"].selected_indices_,
                    fitted_by_route["E2"].selected_indices_,
                )
            )
            trace_rows.append(
                {
                    "dataset_id": ds_id,
                    "cohort_family": cohort_family,
                    "sampler": sampler,
                    "selector": selector,
                    "k": int(k_val),
                    "classifier": classifier,
                    "repeat": int(repeat),
                    "fold": int(fold),
                    "bundle_status": "SUCCESS",
                    "failing_route": None,
                    "failure_type": None,
                    "adasyn_failure_reason": None,
                    "n_boundary_minority_e1": sm1.get("n_boundary_minority"),
                    "n_boundary_minority_e2": sm2.get("n_boundary_minority"),
                    "mean_majority_neighbor_ratio_e1": sm1.get("mean_majority_neighbor_ratio"),
                    "mean_majority_neighbor_ratio_e2": sm2.get("mean_majority_neighbor_ratio"),
                    "effective_k_e1": int(sm1["effective_k_"]),
                    "effective_k_e2": int(sm2["effective_k_"]),
                    "penalized_converged_e1": sm1.get("penalized_converged_"),
                    "penalized_converged_e2": sm2.get("penalized_converged_"),
                    "penalized_max_kkt_residual_e1": sm1.get("penalized_max_kkt_residual_"),
                    "penalized_max_kkt_residual_e2": sm2.get("penalized_max_kkt_residual_"),
                    "l1_ratio_used_e1": sm1.get("l1_ratio_used_"),
                    "l1_ratio_used_e2": sm2.get("l1_ratio_used_"),
                    "mi_n_bins_used_e1": sm1.get("mi_n_bins_used_"),
                    "mi_n_bins_used_e2": sm2.get("mi_n_bins_used_"),
                    "mi_miller_madow_used_e1": sm1.get("mi_miller_madow_used_"),
                    "mi_miller_madow_used_e2": sm2.get("mi_miller_madow_used_"),
                    "pipeline_duration_ms_e1": fold_duration_ms.get("E1"),
                    "pipeline_duration_ms_e2": fold_duration_ms.get("E2"),
                    "error_summary": "",
                }
            )

    warn_msgs = sorted(
        {
            f"{w.category.__name__}:{Path(w.filename).name}:{w.lineno}:{str(w.message)}"
            for w in caught
        }
    )

    if failed_exc is not None:
        diag = dict(getattr(failed_exc, "diagnostics", {}) or {})
        result = {
            "task_schema_version": 2,
            "dataset_id": ds_id,
            "cohort_family": cohort_family,
            "sampler": sampler,
            "selector": selector,
            "k": int(k_val),
            "classifier": classifier,
            "status": "FAILED",
            "experimental_unit": "dataset",
            "failure_stage": failure_stage,
            "failing_route": failing_route,
            "failure_type": type(failed_exc).__name__,
            "adasyn_failure_reason": diag.get("adasyn_failure_reason"),
            "n_boundary_minority": diag.get("n_boundary_minority"),
            "mean_majority_neighbor_ratio": diag.get("mean_majority_neighbor_ratio"),
            "error": str(failed_exc),
            "Delta_AUPRC": None,
            "Delta_AUPRC_norm": None,
            "Delta_ROC_AUC": None,
            "r0_none_auprc_precal": None,
            "r0_cw_auprc_precal": None,
            "e1_auprc_precal": None,
            "e2_auprc_precal": None,
            "r0_none_rocauc_precal": None,
            "r0_cw_rocauc_precal": None,
            "e1_rocauc_precal": None,
            "e2_rocauc_precal": None,
            "baseline_digest_sha256": None,
            "jaccard_e1_e2_mean": None,
            "feature_stability": None,
            "secondary_calibration": {
                "applicable": False,
                "reason": "TASK_FAILED",
            },
            "warnings_count": int(len(caught)),
            "warning_messages": warn_msgs,
            "elapsed_seconds": round(time.perf_counter() - t_task0, 4),
            "traces": trace_rows,
        }
        _atomic_write_json(out_file, result)
        return result

    paired = aggregator.compute_paired_deltas()
    rm = paired["route_metrics"]
    dc = paired.get("descriptive_contrasts", {})

    stability_by_route: Dict[str, Any] = {}
    for route in ROUTES:
        if len(selected_folds_by_route[route]) >= 2:
            stability_by_route[route] = compute_fold_selection_stability(
                selected_folds_by_route[route], n_features=int(X.shape[1])
            )
        else:
            stability_by_route[route] = {
                "nogueira_stability": None,
                "mean_pairwise_jaccard": None,
            }

    def _max_vol_corr(folds_sel: Sequence[Sequence[int]]) -> Optional[float]:
        if not vol_corr_by_col:
            return None
        vals = [vol_corr_by_col[int(i)] for fs in folds_sel for i in fs if int(i) in vol_corr_by_col]
        return float(max(vals)) if vals else None

    route_summary_payload: Dict[str, Dict[str, Any]] = {}
    for route in ROUTES:
        r_m = rm[route]
        tr_auprc = (
            float(np.mean(outer_train_auprc_by_route[route]))
            if outer_train_auprc_by_route[route]
            else None
        )
        tr_rocauc = (
            float(np.mean(outer_train_rocauc_by_route[route]))
            if outer_train_rocauc_by_route[route]
            else None
        )
        route_summary_payload[route] = {
            "prevalence": float(r_m["prevalence"]),
            "minority_prevalence": float(r_m["minority_prevalence"]),
            "auprc_precal": float(r_m["auprc_precal"]),
            "auprc_precal_norm": float(r_m["auprc_precal_norm"]),
            "auprc_precal_lift": float(r_m["auprc_precal_lift"]),
            "expected_random_auprc_finite": float(r_m["expected_random_auprc_finite"]),
            "auprc_precal_finite_lift": float(r_m["auprc_precal_finite_lift"]),
            "rocauc_precal": float(r_m["rocauc_precal"]),
            "outer_train_auprc_mean": tr_auprc,
            "outer_train_rocauc_mean": tr_rocauc,
            "train_val_auprc_gap": (
                float(tr_auprc - float(r_m["auprc_precal"])) if tr_auprc is not None else None
            ),
            "train_val_rocauc_gap": (
                float(tr_rocauc - float(r_m["rocauc_precal"])) if tr_rocauc is not None else None
            ),
            "max_abs_spearman_volume_selected": _max_vol_corr(selected_folds_by_route[route]),
        }

    contrast_pairs = {
        "E2-E1": ("E2", "E1"),
        "E1-NONE": ("E1", "R0_NONE"),
        "E2-NONE": ("E2", "R0_NONE"),
        "CW-NONE": ("R0_CW", "R0_NONE"),
        "E1-CW": ("E1", "R0_CW"),
        "E2-CW": ("E2", "R0_CW"),
    }
    contrasts_payload: Dict[str, Dict[str, float]] = {}
    for label, (r_int, r_ref) in contrast_pairs.items():
        dc_mean = dc.get(label, {}).get("mean", {})
        contrasts_payload[label] = {
            "delta_auprc": float(
                dc_mean.get("auprc_precal", rm[r_int]["auprc_precal"] - rm[r_ref]["auprc_precal"])
            ),
            "delta_auprc_norm": float(
                rm[r_int]["auprc_precal_norm"] - rm[r_ref]["auprc_precal_norm"]
            ),
            "delta_rocauc": float(
                dc_mean.get("rocauc_precal", rm[r_int]["rocauc_precal"] - rm[r_ref]["rocauc_precal"])
            ),
        }

    nog_e1 = stability_by_route["E1"].get("nogueira_stability")
    nog_e2 = stability_by_route["E2"].get("nogueira_stability")
    delta_nog = (
        float(nog_e2 - nog_e1) if (nog_e1 is not None and nog_e2 is not None) else None
    )
    feature_stability_payload = {
        "cross_route_jaccard_e1_e2_mean": float(np.mean(jaccards)) if jaccards else None,
        "by_route": stability_by_route,
        "inner_nogueira_mean_by_route": {
            r: (float(np.mean(inner_nogueira_by_route[r])) if inner_nogueira_by_route[r] else None)
            for r in ROUTES
        },
        "inner_jaccard_mean_by_route": {
            r: (float(np.mean(inner_jaccard_by_route[r])) if inner_jaccard_by_route[r] else None)
            for r in ROUTES
        },
        "delta_nogueira_e2_minus_e1": delta_nog,
    }

    if cal_aggregator is not None and calibration_applicable:
        sec_calibration: Dict[str, Any] = cal_aggregator.compute_summary()
    else:
        sec_calibration = {
            "applicable": False,
            "reason": "NOT_APPLICABLE_NON_PROBABILISTIC_SVC",
        }

    result = {
        "task_schema_version": 2,
        "dataset_id": ds_id,
        "cohort_family": cohort_family,
        "sampler": sampler,
        "selector": selector,
        "k": int(k_val),
        "classifier": classifier,
        "status": "SUCCESS",
        "experimental_unit": "dataset",
        "failure_stage": None,
        "failing_route": None,
        "failure_type": None,
        "adasyn_failure_reason": None,
        "error": None,
        "prevalence": float(rm["R0_NONE"]["prevalence"]),
        "minority_prevalence": float(rm["R0_NONE"]["minority_prevalence"]),
        "Delta_AUPRC": float(paired["Delta_AUPRC"]),
        "Delta_AUPRC_norm": float(contrasts_payload["E2-E1"]["delta_auprc_norm"]),
        "Delta_ROC_AUC": float(paired["mean_delta_rocauc"]),
        "r0_none_auprc_precal": float(rm["R0_NONE"]["auprc_precal"]),
        "r0_cw_auprc_precal": float(rm["R0_CW"]["auprc_precal"]),
        "e1_auprc_precal": float(rm["E1"]["auprc_precal"]),
        "e2_auprc_precal": float(rm["E2"]["auprc_precal"]),
        "r0_none_rocauc_precal": float(rm["R0_NONE"]["rocauc_precal"]),
        "r0_cw_rocauc_precal": float(rm["R0_CW"]["rocauc_precal"]),
        "e1_rocauc_precal": float(rm["E1"]["rocauc_precal"]),
        "e2_rocauc_precal": float(rm["E2"]["rocauc_precal"]),
        "route_metrics": route_summary_payload,
        "contrasts": contrasts_payload,
        "baseline_digest_sha256": str(paired["baseline_digest_sha256"]),
        "jaccard_e1_e2_mean": float(np.mean(jaccards)) if jaccards else None,
        "feature_stability": feature_stability_payload,
        "secondary_calibration": sec_calibration,
        "warnings_count": int(len(caught)),
        "warning_messages": warn_msgs,
        "elapsed_seconds": round(time.perf_counter() - t_task0, 4),
        "traces": trace_rows,
    }
    _atomic_write_json(out_file, result)
    return result


def _safe_float(val: Any) -> float:
    if val is None:
        return float("nan")
    try:
        f = float(val)
        return f if np.isfinite(f) else float("nan")
    except (TypeError, ValueError):
        return float("nan")


def _build_task_effect_row(res: Mapping[str, Any]) -> Dict[str, Any]:
    """Flatten a task result dictionary into one row for context_effects.tsv."""
    rm = res.get("route_metrics") or {}
    contrasts = res.get("contrasts") or {}
    fs = res.get("feature_stability") or {}
    fs_routes = fs.get("by_route") or {}
    inner_nog = fs.get("inner_nogueira_mean_by_route") or {}
    cal = res.get("secondary_calibration") or {}
    cal_app = bool(cal.get("applicable")) and res.get("status") == "SUCCESS"
    cal_routes = cal.get("routes") or {}
    cal_contrasts = cal.get("contrasts") or {}

    row: Dict[str, Any] = {
        "dataset_id": res["dataset_id"],
        "cohort_family": res["cohort_family"],
        "sampler": res["sampler"],
        "selector": res["selector"],
        "k": int(res["k"]),
        "classifier": res["classifier"],
        "Delta_AUPRC": _safe_float(res.get("Delta_AUPRC")),
        "Delta_AUPRC_norm": _safe_float(res.get("Delta_AUPRC_norm")),
        "Delta_ROC_AUC": _safe_float(res.get("Delta_ROC_AUC")),
        "prevalence": _safe_float(res.get("prevalence")),
        "minority_prevalence": _safe_float(res.get("minority_prevalence")),
        "status": res["status"],
        "experimental_unit": "dataset",
    }

    for route, prefix in (
        ("R0_NONE", "r0_none"),
        ("R0_CW", "r0_cw"),
        ("E1", "e1"),
        ("E2", "e2"),
    ):
        r_info = rm.get(route) or {}
        row[f"{prefix}_auprc_precal"] = _safe_float(
            r_info.get("auprc_precal", res.get(f"{prefix}_auprc_precal"))
        )
        row[f"{prefix}_auprc_precal_norm"] = _safe_float(r_info.get("auprc_precal_norm"))
        row[f"{prefix}_auprc_precal_lift"] = _safe_float(r_info.get("auprc_precal_lift"))
        row[f"{prefix}_rocauc_precal"] = _safe_float(
            r_info.get("rocauc_precal", res.get(f"{prefix}_rocauc_precal"))
        )
        row[f"{prefix}_train_val_auprc_gap"] = _safe_float(r_info.get("train_val_auprc_gap"))
        row[f"{prefix}_nogueira"] = _safe_float((fs_routes.get(route) or {}).get("nogueira_stability"))
        row[f"{prefix}_pairwise_jaccard"] = _safe_float(
            (fs_routes.get(route) or {}).get("mean_pairwise_jaccard")
        )
        row[f"{prefix}_inner_nogueira_mean"] = _safe_float(inner_nog.get(route))
        row[f"{prefix}_max_abs_spearman_vol"] = _safe_float(
            r_info.get("max_abs_spearman_volume_selected")
        )

    for c_key, col_prefix in (
        ("E1-NONE", "e1_minus_r0_none"),
        ("E2-NONE", "e2_minus_r0_none"),
        ("E1-CW", "e1_minus_r0_cw"),
        ("E2-CW", "e2_minus_r0_cw"),
        ("CW-NONE", "r0_cw_minus_r0_none"),
    ):
        c_info = contrasts.get(c_key) or {}
        row[f"{col_prefix}_auprc"] = _safe_float(c_info.get("delta_auprc"))
        row[f"{col_prefix}_auprc_norm"] = _safe_float(c_info.get("delta_auprc_norm"))
        row[f"{col_prefix}_rocauc"] = _safe_float(c_info.get("delta_rocauc"))

    row["jaccard_e1_e2_mean"] = _safe_float(res.get("jaccard_e1_e2_mean"))
    row["delta_nogueira_e2_minus_e1"] = _safe_float(fs.get("delta_nogueira_e2_minus_e1"))

    row["calibration_applicable"] = cal_app
    for route, prefix in (
        ("R0_NONE", "r0_none"),
        ("R0_CW", "r0_cw"),
        ("E1", "e1"),
        ("E2", "e2"),
    ):
        c_r = cal_routes.get(route) or {}
        for mode_src, mode_col in (("raw", "raw"), ("prior_shift", "ps")):
            cm = c_r.get(mode_src) or {}
            row[f"{prefix}_{mode_col}_brier"] = _safe_float(cm.get("brier")) if cal_app else np.nan
            row[f"{prefix}_{mode_col}_bss"] = _safe_float(cm.get("bss")) if cal_app else np.nan
            row[f"{prefix}_{mode_col}_logloss"] = _safe_float(cm.get("logloss")) if cal_app else np.nan
            row[f"{prefix}_{mode_col}_ece_q"] = _safe_float(cm.get("ece_quantile")) if cal_app else np.nan
            row[f"{prefix}_{mode_col}_citl"] = _safe_float(cm.get("citl")) if cal_app else np.nan
            row[f"{prefix}_{mode_col}_cal_slope"] = _safe_float(cm.get("cal_slope")) if cal_app else np.nan
        row[f"{prefix}_ps_gain_bss"] = (
            _safe_float(c_r.get("recalibration_gain_bss")) if cal_app else np.nan
        )
        row[f"{prefix}_ps_gain_brier"] = (
            _safe_float(c_r.get("recalibration_gain_brier")) if cal_app else np.nan
        )

    for c_key, col_prefix in (
        ("E2-E1", "e2_minus_e1"),
        ("E1-NONE", "e1_minus_r0_none"),
        ("E2-NONE", "e2_minus_r0_none"),
        ("CW-NONE", "r0_cw_minus_r0_none"),
        ("E1-CW", "e1_minus_r0_cw"),
        ("E2-CW", "e2_minus_r0_cw"),
    ):
        cc = cal_contrasts.get(c_key) or {}
        for mode_src, mode_col in (("raw", "raw"), ("prior_shift", "ps")):
            cm = cc.get(mode_src) or {}
            row[f"{col_prefix}_{mode_col}_bss"] = _safe_float(cm.get("delta_bss")) if cal_app else np.nan
            row[f"{col_prefix}_{mode_col}_brier_diff"] = (
                _safe_float(cm.get("delta_brier_diff")) if cal_app else np.nan
            )

    row.update(
        {
            "route": res.get("failing_route"),
            "failure_stage": res.get("failure_stage"),
            "failing_route": res.get("failing_route"),
            "failure_type": res.get("failure_type"),
            "adasyn_failure_reason": res.get("adasyn_failure_reason"),
            "warnings_count": res.get("warnings_count", 0),
        }
    )
    return row


def _summarize_cal_route_frame(sub_df: pd.DataFrame, prefix: str) -> Dict[str, Any]:
    """Aggregate dataset-level raw and prior-shift calibration metrics for one route."""
    if sub_df.empty:
        return {"n_datasets": 0, "raw": None, "prior_shift": None}
    out: Dict[str, Any] = {"n_datasets": int(sub_df["dataset_id"].nunique())}
    for mode in ("raw", "ps"):
        mode_key = "prior_shift" if mode == "ps" else "raw"
        ds_means = sub_df.groupby("dataset_id", sort=True)[
            [
                f"{prefix}_{mode}_brier",
                f"{prefix}_{mode}_bss",
                f"{prefix}_{mode}_logloss",
                f"{prefix}_{mode}_ece_q",
            ]
        ].mean()
        ds_medians = sub_df.groupby("dataset_id", sort=True)[
            [f"{prefix}_{mode}_citl", f"{prefix}_{mode}_cal_slope"]
        ].median()
        citl_vals = ds_medians[f"{prefix}_{mode}_citl"].dropna().to_numpy(dtype=float)
        slope_vals = ds_medians[f"{prefix}_{mode}_cal_slope"].dropna().to_numpy(dtype=float)
        out[mode_key] = {
            "brier": float(ds_means[f"{prefix}_{mode}_brier"].mean()),
            "bss": float(ds_means[f"{prefix}_{mode}_bss"].mean()),
            "logloss": float(ds_means[f"{prefix}_{mode}_logloss"].mean()),
            "ece_quantile": float(ds_means[f"{prefix}_{mode}_ece_q"].mean()),
            "citl_median": float(np.median(citl_vals)) if len(citl_vals) else None,
            "citl_valid_datasets": int(len(citl_vals)),
            "cal_slope_median": float(np.median(slope_vals)) if len(slope_vals) else None,
            "cal_slope_valid_datasets": int(len(slope_vals)),
        }
    ps_gain_bss_vals = sub_df.groupby("dataset_id", sort=True)[f"{prefix}_ps_gain_bss"].mean()
    ps_gain_brier_vals = sub_df.groupby("dataset_id", sort=True)[f"{prefix}_ps_gain_brier"].mean()
    out["recalibration_gain_bss_mean"] = float(ps_gain_bss_vals.mean())
    out["recalibration_gain_brier_mean"] = float(ps_gain_brier_vals.mean())
    return out


def _compute_secondary_analyses(
    *,
    decoupled: Mapping[str, Any],
    core_in_run: Sequence[str],
    selectors: Sequence[str],
    k_values: Sequence[int],
    classifiers: Sequence[str],
    dataset_diagnostics_by_id: Mapping[str, Mapping[str, Any]],
    bootstrap_draws: int,
    master_seed: int,
    cluster_by_cohort_family: bool,
) -> Dict[str, Any]:
    """Compute all dataset-level secondary contrasts, stratifications, stability, and calibration."""
    core_ctx: pd.DataFrame = decoupled["core_context_effects"]
    sec_ctx_map: Mapping[str, pd.DataFrame] = decoupled.get("secondary_context_effects", {})
    adasyn_ctx: Optional[pd.DataFrame] = sec_ctx_map.get("ADASYN")

    def _sum(df_in: pd.DataFrame, col: str) -> Dict[str, Any]:
        return summarize_dataset_level_effects(
            df_in,
            col,
            alpha=0.05,
            bootstrap_draws=bootstrap_draws,
            seed=master_seed,
            cluster_by_cohort_family=cluster_by_cohort_family,
        )

    # 1. Route-0 contrasts (Core-3 + deduplicated R0_CW - R0_NONE + conditional ADASYN)
    route0_contrasts: Dict[str, Any] = {"core": {}, "r0_cw_vs_r0_none": {}, "conditional_adasyn": {}}
    contrast_specs = (
        ("E1_MINUS_R0_NONE", "e1_minus_r0_none"),
        ("E2_MINUS_R0_NONE", "e2_minus_r0_none"),
        ("E1_MINUS_R0_CW", "e1_minus_r0_cw"),
        ("E2_MINUS_R0_CW", "e2_minus_r0_cw"),
    )
    if not core_ctx.empty:
        core_dedup = core_ctx.drop_duplicates(subset=["dataset_id", "selector", "k", "classifier"]).copy()
        route0_contrasts["r0_baselines"] = {
            "r0_none_auprc": _sum(core_dedup, "r0_none_auprc_precal"),
            "r0_none_auprc_norm": _sum(core_dedup, "r0_none_auprc_precal_norm"),
            "r0_none_rocauc": _sum(core_dedup, "r0_none_rocauc_precal"),
            "r0_cw_auprc": _sum(core_dedup, "r0_cw_auprc_precal"),
            "r0_cw_auprc_norm": _sum(core_dedup, "r0_cw_auprc_precal_norm"),
            "r0_cw_rocauc": _sum(core_dedup, "r0_cw_rocauc_precal"),
        }
        route0_contrasts["r0_cw_vs_r0_none"] = {
            "auprc": _sum(core_dedup, "r0_cw_minus_r0_none_auprc"),
            "auprc_norm": _sum(core_dedup, "r0_cw_minus_r0_none_auprc_norm"),
            "rocauc": _sum(core_dedup, "r0_cw_minus_r0_none_rocauc"),
            "deduplicated_contexts_per_dataset": int(
                core_dedup.groupby("dataset_id").size().median()
            ),
        }
        for c_name, col_prefix in contrast_specs:
            by_sampler_raw: Dict[str, Dict[str, Any]] = {}
            for s_name in core_in_run:
                sub_s = core_ctx.loc[core_ctx["sampler"] == s_name]
                by_sampler_raw[s_name] = _sum(sub_s, f"{col_prefix}_auprc")
            by_sampler_holm = apply_holm_to_summary_dict(
                by_sampler_raw,
                alpha=0.05,
                family_name=f"CORE_{c_name}_AUPRC_HOLM_{len(core_in_run)}",
            )
            by_sampler_norm = apply_holm_to_summary_dict(
                {s: _sum(core_ctx.loc[core_ctx["sampler"] == s], f"{col_prefix}_auprc_norm") for s in core_in_run},
                alpha=0.05,
                family_name=f"CORE_{c_name}_AUPRC_NORM_HOLM_{len(core_in_run)}",
            )
            by_sampler_roc = apply_holm_to_summary_dict(
                {s: _sum(core_ctx.loc[core_ctx["sampler"] == s], f"{col_prefix}_rocauc") for s in core_in_run},
                alpha=0.05,
                family_name=f"CORE_{c_name}_ROCAUC_HOLM_{len(core_in_run)}",
            )
            route0_contrasts["core"][c_name] = {
                "overall": {
                    "auprc": _sum(core_ctx, f"{col_prefix}_auprc"),
                    "auprc_norm": _sum(core_ctx, f"{col_prefix}_auprc_norm"),
                    "rocauc": _sum(core_ctx, f"{col_prefix}_rocauc"),
                },
                "by_sampler_auprc": by_sampler_holm,
                "by_sampler_auprc_norm": by_sampler_norm,
                "by_sampler_rocauc": by_sampler_roc,
            }

    if adasyn_ctx is not None and not adasyn_ctx.empty:
        ada_auprc = apply_holm_to_summary_dict(
            {c_name: _sum(adasyn_ctx, f"{col_prefix}_auprc") for c_name, col_prefix in contrast_specs},
            alpha=0.05,
            family_name="CONDITIONAL_ADASYN_VS_R0_AUPRC_HOLM_4",
        )
        ada_norm = apply_holm_to_summary_dict(
            {c_name: _sum(adasyn_ctx, f"{col_prefix}_auprc_norm") for c_name, col_prefix in contrast_specs},
            alpha=0.05,
            family_name="CONDITIONAL_ADASYN_VS_R0_AUPRC_NORM_HOLM_4",
        )
        ada_roc = apply_holm_to_summary_dict(
            {c_name: _sum(adasyn_ctx, f"{col_prefix}_rocauc") for c_name, col_prefix in contrast_specs},
            alpha=0.05,
            family_name="CONDITIONAL_ADASYN_VS_R0_ROCAUC_HOLM_4",
        )
        route0_contrasts["conditional_adasyn"] = {
            "n_datasets": int(adasyn_ctx["dataset_id"].nunique()),
            "auprc": ada_auprc,
            "auprc_norm": ada_norm,
            "rocauc": ada_roc,
        }

    # 2. Stratification by (selector, k, classifier) + (sampler x selector/classifier)
    def _build_modifier_block(df_in: pd.DataFrame, col: str, levels: Sequence[Any], fam: str) -> Dict[str, Any]:
        raw_map: Dict[str, Dict[str, Any]] = {}
        for lvl in levels:
            sub = df_in.loc[df_in[col] == lvl]
            entry = _sum(sub, "Delta_AUPRC")
            entry["delta_auprc_norm"] = _sum(sub, "Delta_AUPRC_norm")
            entry["delta_rocauc"] = _sum(sub, "Delta_ROC_AUC")
            entry["e1_minus_r0_none_auprc"] = _sum(sub, "e1_minus_r0_none_auprc")
            entry["e2_minus_r0_none_auprc"] = _sum(sub, "e2_minus_r0_none_auprc")
            entry["e1_minus_r0_cw_auprc"] = _sum(sub, "e1_minus_r0_cw_auprc")
            entry["e2_minus_r0_cw_auprc"] = _sum(sub, "e2_minus_r0_cw_auprc")
            raw_map[str(lvl)] = entry
        return apply_holm_to_summary_dict(raw_map, alpha=0.05, family_name=fam)

    stratified: Dict[str, Any] = {"core": {}, "conditional_adasyn": {}}
    if not core_ctx.empty:
        stratified["core"]["by_selector"] = _build_modifier_block(
            core_ctx, "selector", selectors, f"CORE_STRATA_SELECTOR_HOLM_{len(selectors)}"
        )
        stratified["core"]["by_k"] = _build_modifier_block(
            core_ctx, "k", k_values, f"CORE_STRATA_K_HOLM_{len(k_values)}"
        )
        stratified["core"]["by_classifier"] = _build_modifier_block(
            core_ctx, "classifier", classifiers, f"CORE_STRATA_CLASSIFIER_HOLM_{len(classifiers)}"
        )
        ss_raw: Dict[str, Dict[str, Any]] = {}
        for s_name in core_in_run:
            for sel in selectors:
                sub = core_ctx.loc[(core_ctx["sampler"] == s_name) & (core_ctx["selector"] == sel)]
                e = _sum(sub, "Delta_AUPRC")
                e["delta_auprc_norm"] = _sum(sub, "Delta_AUPRC_norm")
                e["delta_rocauc"] = _sum(sub, "Delta_ROC_AUC")
                e["e1_minus_r0_none_auprc"] = _sum(sub, "e1_minus_r0_none_auprc")
                e["e2_minus_r0_none_auprc"] = _sum(sub, "e2_minus_r0_none_auprc")
                ss_raw[f"{s_name}__{sel}"] = e
        stratified["core"]["by_sampler_selector"] = apply_holm_to_summary_dict(
            ss_raw, alpha=0.05, family_name=f"CORE_SAMPLER_X_SELECTOR_HOLM_{len(ss_raw)}"
        )
        sc_raw: Dict[str, Dict[str, Any]] = {}
        for s_name in core_in_run:
            for clf in classifiers:
                sub = core_ctx.loc[(core_ctx["sampler"] == s_name) & (core_ctx["classifier"] == clf)]
                e = _sum(sub, "Delta_AUPRC")
                e["delta_auprc_norm"] = _sum(sub, "Delta_AUPRC_norm")
                e["delta_rocauc"] = _sum(sub, "Delta_ROC_AUC")
                e["e1_minus_r0_none_auprc"] = _sum(sub, "e1_minus_r0_none_auprc")
                e["e2_minus_r0_none_auprc"] = _sum(sub, "e2_minus_r0_none_auprc")
                sc_raw[f"{s_name}__{clf}"] = e
        stratified["core"]["by_sampler_classifier"] = apply_holm_to_summary_dict(
            sc_raw, alpha=0.05, family_name=f"CORE_SAMPLER_X_CLASSIFIER_HOLM_{len(sc_raw)}"
        )
    if adasyn_ctx is not None and not adasyn_ctx.empty and int(adasyn_ctx["dataset_id"].nunique()) >= 2:
        stratified["conditional_adasyn"]["by_selector"] = _build_modifier_block(
            adasyn_ctx, "selector", selectors, f"ADASYN_STRATA_SELECTOR_HOLM_{len(selectors)}"
        )
        stratified["conditional_adasyn"]["by_k"] = _build_modifier_block(
            adasyn_ctx, "k", k_values, f"ADASYN_STRATA_K_HOLM_{len(k_values)}"
        )
        stratified["conditional_adasyn"]["by_classifier"] = _build_modifier_block(
            adasyn_ctx, "classifier", classifiers, f"ADASYN_STRATA_CLASSIFIER_HOLM_{len(classifiers)}"
        )

    # 3. Feature selection stability (Nogueira Phi + Jaccard)
    feature_stability: Dict[str, Any] = {"core": {}, "conditional_adasyn": {}}
    if not core_ctx.empty:
        core_dedup = core_ctx.drop_duplicates(subset=["dataset_id", "selector", "k", "classifier"])
        feature_stability["core"] = {
            "by_route_nogueira": {
                "R0_NONE": _sum(core_dedup, "r0_none_nogueira"),
                "R0_CW": _sum(core_dedup, "r0_cw_nogueira"),
                "E1": _sum(core_ctx, "e1_nogueira"),
                "E2": _sum(core_ctx, "e2_nogueira"),
            },
            "by_route_pairwise_jaccard": {
                "R0_NONE": _sum(core_dedup, "r0_none_pairwise_jaccard"),
                "R0_CW": _sum(core_dedup, "r0_cw_pairwise_jaccard"),
                "E1": _sum(core_ctx, "e1_pairwise_jaccard"),
                "E2": _sum(core_ctx, "e2_pairwise_jaccard"),
            },
            "delta_nogueira_e2_minus_e1": {
                "overall": _sum(core_ctx, "delta_nogueira_e2_minus_e1"),
                "by_sampler": apply_holm_to_summary_dict(
                    {s: _sum(core_ctx.loc[core_ctx["sampler"] == s], "delta_nogueira_e2_minus_e1") for s in core_in_run},
                    alpha=0.05,
                    family_name=f"CORE_DELTA_NOGUEIRA_SAMPLER_HOLM_{len(core_in_run)}",
                ),
                "by_selector": apply_holm_to_summary_dict(
                    {sel: _sum(core_ctx.loc[core_ctx["selector"] == sel], "delta_nogueira_e2_minus_e1") for sel in selectors},
                    alpha=0.05,
                    family_name=f"CORE_DELTA_NOGUEIRA_SELECTOR_HOLM_{len(selectors)}",
                ),
            },
            "cross_route_jaccard_e1_e2": {
                "overall": _sum(core_ctx, "jaccard_e1_e2_mean"),
                "by_sampler": {
                    s: _sum(core_ctx.loc[core_ctx["sampler"] == s], "jaccard_e1_e2_mean")
                    for s in core_in_run
                },
                "by_selector": {
                    sel: _sum(core_ctx.loc[core_ctx["selector"] == sel], "jaccard_e1_e2_mean")
                    for sel in selectors
                },
            },
            "train_val_auprc_gap": {
                "R0_NONE": _sum(core_dedup, "r0_none_train_val_auprc_gap"),
                "R0_CW": _sum(core_dedup, "r0_cw_train_val_auprc_gap"),
                "E1": _sum(core_ctx, "e1_train_val_auprc_gap"),
                "E2": _sum(core_ctx, "e2_train_val_auprc_gap"),
            },
        }
    if adasyn_ctx is not None and not adasyn_ctx.empty and int(adasyn_ctx["dataset_id"].nunique()) >= 2:
        feature_stability["conditional_adasyn"] = {
            "n_datasets": int(adasyn_ctx["dataset_id"].nunique()),
            "delta_nogueira_e2_minus_e1": _sum(adasyn_ctx, "delta_nogueira_e2_minus_e1"),
            "cross_route_jaccard_e1_e2": _sum(adasyn_ctx, "jaccard_e1_e2_mean"),
        }

    # 4. Secondary probabilistic calibration audit (LR/RF only; SVM explicitly excluded)
    secondary_calibration_audit: Dict[str, Any] = {
        "applicable": False,
        "exclusion_reason_non_probabilistic": "NOT_APPLICABLE_NON_PROBABILISTIC_SVC",
        "core": {},
        "conditional_adasyn": {},
    }
    if not core_ctx.empty:
        cal_mask = core_ctx["calibration_applicable"].fillna(False).astype(bool)
        cal_core = core_ctx.loc[cal_mask].copy()
        excl_clfs = sorted(core_ctx.loc[~cal_mask, "classifier"].astype(str).unique().tolist())
        incl_clfs = sorted(cal_core["classifier"].astype(str).unique().tolist())
        secondary_calibration_audit.update(
            {
                "applicable": bool(not cal_core.empty),
                "n_total_core_tasks": int(len(core_ctx)),
                "n_calibration_applicable_tasks": int(len(cal_core)),
                "n_excluded_non_probabilistic_tasks": int(len(core_ctx) - len(cal_core)),
                "included_classifiers": incl_clfs,
                "excluded_classifiers": excl_clfs,
            }
        )
        if not cal_core.empty:
            cal_dedup = cal_core.drop_duplicates(subset=["dataset_id", "selector", "k", "classifier"])
            by_route = {
                "R0_NONE": _summarize_cal_route_frame(cal_dedup, "r0_none"),
                "R0_CW": _summarize_cal_route_frame(cal_dedup, "r0_cw"),
                "E1": _summarize_cal_route_frame(cal_core, "e1"),
                "E2": _summarize_cal_route_frame(cal_core, "e2"),
            }
            by_sampler_route = {
                s_name: {
                    "E1": _summarize_cal_route_frame(cal_core.loc[cal_core["sampler"] == s_name], "e1"),
                    "E2": _summarize_cal_route_frame(cal_core.loc[cal_core["sampler"] == s_name], "e2"),
                }
                for s_name in core_in_run
            }
            by_classifier_route = {
                clf: {
                    "R0_NONE": _summarize_cal_route_frame(
                        cal_dedup.loc[cal_dedup["classifier"] == clf], "r0_none"
                    ),
                    "R0_CW": _summarize_cal_route_frame(
                        cal_dedup.loc[cal_dedup["classifier"] == clf], "r0_cw"
                    ),
                    "E1": _summarize_cal_route_frame(cal_core.loc[cal_core["classifier"] == clf], "e1"),
                    "E2": _summarize_cal_route_frame(cal_core.loc[cal_core["classifier"] == clf], "e2"),
                }
                for clf in incl_clfs
            }
            cal_contrasts = {
                "R0_CW_MINUS_R0_NONE": {
                    "raw_delta_bss": _sum(cal_dedup, "r0_cw_minus_r0_none_raw_bss"),
                    "ps_delta_bss": _sum(cal_dedup, "r0_cw_minus_r0_none_ps_bss"),
                    "raw_delta_brier_diff": _sum(cal_dedup, "r0_cw_minus_r0_none_raw_brier_diff"),
                    "ps_delta_brier_diff": _sum(cal_dedup, "r0_cw_minus_r0_none_ps_brier_diff"),
                    "ps_gain_bss": _sum(cal_dedup, "r0_cw_ps_gain_bss"),
                }
            }
            for c_label, col_prefix in (
                ("E1_MINUS_R0_NONE", "e1_minus_r0_none"),
                ("E2_MINUS_R0_NONE", "e2_minus_r0_none"),
                ("E2_MINUS_E1", "e2_minus_e1"),
            ):
                cal_contrasts[c_label] = {
                    "raw_delta_bss_by_sampler": apply_holm_to_summary_dict(
                        {s: _sum(cal_core.loc[cal_core["sampler"] == s], f"{col_prefix}_raw_bss") for s in core_in_run},
                        alpha=0.05,
                        family_name=f"CAL_{c_label}_RAW_BSS_HOLM_{len(core_in_run)}",
                    ),
                    "ps_delta_bss_by_sampler": apply_holm_to_summary_dict(
                        {s: _sum(cal_core.loc[cal_core["sampler"] == s], f"{col_prefix}_ps_bss") for s in core_in_run},
                        alpha=0.05,
                        family_name=f"CAL_{c_label}_PS_BSS_HOLM_{len(core_in_run)}",
                    ),
                    "raw_delta_brier_diff_by_sampler": apply_holm_to_summary_dict(
                        {s: _sum(cal_core.loc[cal_core["sampler"] == s], f"{col_prefix}_raw_brier_diff") for s in core_in_run},
                        alpha=0.05,
                        family_name=f"CAL_{c_label}_RAW_BRIER_HOLM_{len(core_in_run)}",
                    ),
                    "ps_delta_brier_diff_by_sampler": apply_holm_to_summary_dict(
                        {s: _sum(cal_core.loc[cal_core["sampler"] == s], f"{col_prefix}_ps_brier_diff") for s in core_in_run},
                        alpha=0.05,
                        family_name=f"CAL_{c_label}_PS_BRIER_HOLM_{len(core_in_run)}",
                    ),
                }
            cal_contrasts["prior_shift_gain_bss_by_sampler"] = {
                s: {
                    "E1": _sum(cal_core.loc[cal_core["sampler"] == s], "e1_ps_gain_bss"),
                    "E2": _sum(cal_core.loc[cal_core["sampler"] == s], "e2_ps_gain_bss"),
                }
                for s in core_in_run
            }
            secondary_calibration_audit["core"] = {
                "by_route": by_route,
                "by_sampler_route": by_sampler_route,
                "by_classifier_route": by_classifier_route,
                "contrasts": cal_contrasts,
            }

    if adasyn_ctx is not None and not adasyn_ctx.empty:
        cal_ada = adasyn_ctx.loc[adasyn_ctx["calibration_applicable"].fillna(False).astype(bool)]
        if not cal_ada.empty and int(cal_ada["dataset_id"].nunique()) >= 2:
            secondary_calibration_audit["conditional_adasyn"] = {
                "n_datasets": int(cal_ada["dataset_id"].nunique()),
                "E1": _summarize_cal_route_frame(cal_ada, "e1"),
                "E2": _summarize_cal_route_frame(cal_ada, "e2"),
                "e1_minus_r0_none_raw_bss": _sum(cal_ada, "e1_minus_r0_none_raw_bss"),
                "e1_minus_r0_none_ps_bss": _sum(cal_ada, "e1_minus_r0_none_ps_bss"),
            }

    # 5. Dataset diagnostics summary (EPV, Riley, collinearity, Welch volume safeguard)
    r0_by_ds: Dict[str, Tuple[Optional[float], Optional[float]]] = {}
    if not core_ctx.empty:
        core_dedup = core_ctx.drop_duplicates(subset=["dataset_id", "selector", "k", "classifier"])
        for ds_id, grp in core_dedup.groupby("dataset_id", sort=True):
            r0_by_ds[str(ds_id)] = (
                float(grp["r0_none_auprc_precal"].mean()),
                float(grp["r0_none_rocauc_precal"].mean()),
            )
    per_dataset_diag: List[Dict[str, Any]] = []
    n_vol_eval = 0
    n_vol_missing = 0
    for ds_id in sorted(dataset_diagnostics_by_id):
        entry = dataset_diagnostics_by_id[ds_id]
        td = entry["table_diagnostics"]
        vd = entry["volume_safeguard"]
        if vd.get("status") == "EVALUATED":
            n_vol_eval += 1
        else:
            n_vol_missing += 1
        r0_ap, r0_auc = r0_by_ds.get(ds_id, (None, None))
        per_dataset_diag.append(
            {
                "dataset_id": ds_id,
                "n_samples": td["n_samples"],
                "n_unique_subjects": td["n_unique_subjects"],
                "n_features": td["n_features"],
                "p_over_n": td["p_over_n"],
                "n_minority": td["n_minority"],
                "minority_prevalence": td["minority_prevalence"],
                "imbalance_ratio": td["imbalance_ratio"],
                "expected_inner_train_n_minority": td["expected_inner_train_n_minority"],
                "epv_by_k": td["epv_by_k"],
                "low_epv_k_values": td["low_epv_k_values"],
                "riley_min_n_5_predictors": td["riley_min_n_5_predictors"],
                "riley_min_n_by_k": td["riley_min_n_by_k"],
                "riley_interpretation_note": td.get("riley_interpretation_note"),
                "collinearity_pairs_gt_90": td["collinearity_pairs_gt_90"],
                "collinearity_redundant_feature_fraction_90": td[
                    "collinearity_redundant_feature_fraction_90"
                ],
                "upstream_global_zscore_fraction": td.get("upstream_global_zscore_fraction"),
                "upstream_exact_zero_imputed_cols": td.get(
                    "upstream_exact_zero_imputed_cols", 0
                ),
                "detected_diagnostics_columns": td.get("detected_diagnostics_columns", []),
                "e2_rus_inner_rank_deficient_k_values": td.get(
                    "e2_rus_inner_rank_deficient_k_values", []
                ),
                "volume_status": vd["status"],
                "primary_volume_column": vd.get("primary_volume_column"),
                "volume_baseline_auprc": vd.get("volume_baseline_auprc"),
                "volume_baseline_rocauc": vd.get("volume_baseline_rocauc"),
                "max_abs_spearman_all_features": vd.get("max_abs_spearman_all_features"),
                "n_features_corr_ge_070": vd.get("n_features_corr_ge_070"),
                "r0_none_auprc_precal_mean": r0_ap,
                "r0_none_rocauc_precal_mean": r0_auc,
            }
        )

    dataset_diagnostics_summary = {
        "n_datasets": len(per_dataset_diag),
        "n_volume_evaluated": n_vol_eval,
        "n_no_volume_column_detected": n_vol_missing,
        "n_upstream_global_zscore_ge_99": int(
            sum(
                1
                for row in per_dataset_diag
                if (row.get("upstream_global_zscore_fraction") or 0.0) >= 0.99
            )
        ),
        "n_e2_rus_rank_deficient_any_k": int(
            sum(1 for row in per_dataset_diag if row.get("e2_rus_inner_rank_deficient_k_values"))
        ),
        "riley_interpretation_note": (
            "LOWER_BOUND_IN_HIGH_DIM_P_GG_N: Riley pmsampsize uses retained k rather "
            "than effective degrees of freedom consumed across all p candidate features."
        ),
        "per_dataset": per_dataset_diag,
    }

    return {
        "route0_contrasts": route0_contrasts,
        "stratified_order_effects": stratified,
        "feature_stability_summary": feature_stability,
        "secondary_calibration_audit": secondary_calibration_audit,
        "dataset_diagnostics_summary": dataset_diagnostics_summary,
    }


def _compute_ir_sensitivity_stratum(
    *,
    core_eff: pd.DataFrame,
    core_in_run: Sequence[str],
    eligibility_log: Sequence[Mapping[str, Any]],
    threshold: float = 1.85,
    bootstrap_draws: int,
    seed: int,
    cluster_by_cohort_family: bool,
) -> Dict[str, Any]:
    """Evaluate pre-specified IR >= threshold sensitivity stratum and exploratory IR trend."""
    ir_by_ds: Dict[str, float] = {
        str(row["dataset_id"]): float(row["imbalance_ratio"])
        for row in eligibility_log
        if row.get("eligible") and row.get("imbalance_ratio") is not None
    }
    completed_ids: List[str] = (
        sorted(core_eff["dataset_id"].astype(str).unique())
        if not core_eff.empty
        else []
    )
    ge_ids = [d for d in completed_ids if ir_by_ds.get(d, 0.0) >= float(threshold)]
    mild_ids = [d for d in completed_ids if ir_by_ds.get(d, 0.0) < float(threshold)]

    sub_h1: Optional[Dict[str, Any]] = None
    status = "INSUFFICIENT_DATASETS_LT_2"
    if len(ge_ids) >= 2 and len(core_in_run) >= 2:
        sub_eff = core_eff.loc[core_eff["dataset_id"].astype(str).isin(ge_ids)].copy()
        n_clusters = (
            int(sub_eff.drop_duplicates("dataset_id")["cohort_family"].nunique())
            if cluster_by_cohort_family and "cohort_family" in sub_eff.columns
            else len(ge_ids)
        )
        if n_clusters >= 2:
            used_holm = False
            if n_clusters >= 4:
                try:
                    sub_h1 = run_h1_dataset_level_inference(
                        sub_eff,
                        samplers=core_in_run,
                        design_size=None,
                        bootstrap_draws=bootstrap_draws,
                        seed=seed,
                        cluster_by_cohort_family=cluster_by_cohort_family,
                        multiplicity_policy="HOLM_FOUR_RAW_PVALUES",
                    )
                    used_holm = True
                except ConfirmatoryInferenceError:
                    used_holm = False
            if not used_holm:
                try:
                    sub_h1 = run_h1_dataset_level_inference(
                        sub_eff,
                        samplers=core_in_run,
                        design_size=None,
                        bootstrap_draws=bootstrap_draws,
                        seed=seed,
                        cluster_by_cohort_family=cluster_by_cohort_family,
                        multiplicity_policy="NONE_SINGLE_PRIMARY",
                    )
                except ConfirmatoryInferenceError:
                    sub_h1 = None
            if sub_h1 is not None:
                status = "EVALUATED"

    spearman_res: Optional[Dict[str, Any]] = None
    if len(completed_ids) >= 3 and all(d in ir_by_ds for d in completed_ids):
        ds_means = core_eff.groupby("dataset_id")["Delta_AUPRC"].mean()
        ir_vec = np.asarray([ir_by_ds[d] for d in completed_ids], dtype=float)
        delta_vec = np.asarray([float(ds_means.loc[d]) for d in completed_ids], dtype=float)
        if len(np.unique(ir_vec)) > 1 and len(np.unique(delta_vec)) > 1:
            rho, pval = spearmanr(ir_vec, delta_vec)
            if np.isfinite(rho) and np.isfinite(pval):
                spearman_res = {
                    "rho": float(rho),
                    "p_value": float(pval),
                    "n_datasets": len(completed_ids),
                }

    return {
        "threshold": float(threshold),
        "status": status,
        "n_datasets": len(ge_ids),
        "dataset_ids": ge_ids,
        "mild_imbalance_n_datasets": len(mild_ids),
        "mild_imbalance_dataset_ids": mild_ids,
        "core_h1_inference": sub_h1,
        "spearman_ir_vs_delta_auprc": spearman_res,
    }


def _fmt_num(val: Any, digits: int = 6) -> str:
    if val is None or (isinstance(val, float) and not np.isfinite(val)):
        return "n/a"
    return f"{float(val):.{digits}f}"


def _fmt_p(val: Any) -> str:
    if val is None or (isinstance(val, float) and not np.isfinite(val)):
        return "n/a"
    return f"{float(val):.4g}"


def _fmt_ci(ci: Any, digits: int = 6) -> str:
    if not ci or len(ci) != 2:
        return "n/a"
    return f"[{_fmt_num(ci[0], digits)}, {_fmt_num(ci[1], digits)}]"


def _render_benchmark_markdown_report(analysis_payload: Mapping[str, Any]) -> str:
    """Render comprehensive BENCHMARK_REPORT.md covering primary + secondary Problem 3 analyses."""
    repro = analysis_payload["reproducibility"]
    git_meta = repro.get("git", {})
    comp = analysis_payload["completion_summary"]
    core_in_run = comp["core_samplers"]
    n_eligible = comp["n_eligible_datasets"]
    core_h1 = analysis_payload.get("core_h1_inference")
    small_n_fb = analysis_payload.get("small_n_fallback_contrasts")
    cond_adasyn = analysis_payload.get("conditional_adasyn_analysis")
    adasyn_attr = analysis_payload.get("adasyn_mnar_attrition_audit")
    eff_k = analysis_payload.get("effective_k_parity_audit")
    r0_c = analysis_payload.get("route0_contrasts") or {}
    strat = analysis_payload.get("stratified_order_effects") or {}
    stab = analysis_payload.get("feature_stability_summary") or {}
    cal_audit = analysis_payload.get("secondary_calibration_audit") or {}
    ds_diag = analysis_payload.get("dataset_diagnostics_summary") or {}

    md_lines: List[str] = [
        "# Benchmark Report (Plan A / v5.0+)",
        "",
        f"- **Elapsed:** `{analysis_payload['elapsed_seconds']:.2f}s` | **Eligible datasets:** `{n_eligible}` | **Git worktree:** `{git_meta.get('git_worktree_status')}` (`{git_meta.get('git_commit')}`)",
        f"- **Core zero-attrition samplers ({', '.join(core_in_run)}):** `{comp['core_completed_datasets']}/{n_eligible}` datasets completed",
    ]
    if cond_adasyn is not None:
        md_lines.append(
            f"- **Conditional secondary `ADASYN`:** `{cond_adasyn['n_completed_adasyn']}/{n_eligible}` datasets completed"
        )

    if core_h1 is not None:
        g = core_h1["global"]
        mult_pol = core_h1.get("multiplicity_policy")
        g_hp = _fmt_p(g.get("holm_p")) if "holm_p" in g else "n/a"
        md_lines.extend(
            [
                "",
                "## 1. Core Order Effect (`E2 - E1` across Core Samplers & Heterogeneity Contrasts)",
                "",
                f"- **N datasets:** `{core_h1['n_datasets']}` (`clusters={core_h1['n_clusters']}`) | **Policy:** `{mult_pol}` | **Global Delta_AUPRC:** `{_fmt_num(g['estimate'])}` | **raw_p:** `{_fmt_p(g['raw_p'])}` | **holm_p:** `{g_hp}` | **95% Boot CI:** `{_fmt_ci(g.get('bootstrap_ci'))}`",
                "",
                "### 1.1 Per-Sampler Marginal Order Effects (Separate Holm Family)",
                "",
                "| Sampler | N | Estimate | SE | raw_p | holm_p | 95% Boot CI |",
                "| --- | ---: | ---: | ---: | ---: | ---: | --- |",
            ]
        )
        for s_name, s_row in core_h1["per_sampler"].items():
            md_lines.append(
                f"| `{s_name}` | {s_row['n_datasets']} | {_fmt_num(s_row['estimate'])} | "
                f"{_fmt_num(s_row['standard_error'])} | {_fmt_p(s_row.get('raw_p'))} | "
                f"{_fmt_p(s_row.get('holm_p'))} | {_fmt_ci(s_row.get('bootstrap_ci'))} |"
            )

        contrasts = core_h1.get("contrasts") or {}
        if contrasts:
            md_lines.extend(
                [
                    "",
                    "### 1.2 Sampler Heterogeneity Contrasts (`OVERSAMPLING_MINUS_RUS`, Holm-Adjusted with Global)",
                    "",
                    "| Contrast | Estimate | SE | raw_p | holm_p | 95% Marginal CI | 95% Simultaneous max-|t| CI |",
                    "| --- | ---: | ---: | ---: | ---: | --- | --- |",
                ]
            )
            for c_name, c_row in contrasts.items():
                md_lines.append(
                    f"| `{c_name}` | {_fmt_num(c_row['estimate'])} | {_fmt_num(c_row['standard_error'])} | "
                    f"{_fmt_p(c_row.get('raw_p'))} | {_fmt_p(c_row.get('holm_p'))} | "
                    f"{_fmt_ci(c_row.get('marginal_ci'))} | {_fmt_ci(c_row.get('max_t_simultaneous_ci'))} |"
                )
        elif small_n_fb:
            md_lines.extend(
                [
                    "",
                    "### 1.2 Small-N Fallback Heterogeneity Contrasts (`N < 4`)",
                    "",
                    "| Contrast | N | Estimate | SE | raw_p | holm_p | 95% Boot CI |",
                    "| --- | ---: | ---: | ---: | ---: | ---: | --- |",
                ]
            )
            for c_name, c_row in small_n_fb.items():
                md_lines.append(
                    f"| `{c_name}` | {c_row.get('n_datasets', 0)} | {_fmt_num(c_row.get('estimate'))} | "
                    f"{_fmt_num(c_row.get('standard_error'))} | {_fmt_p(c_row.get('raw_p'))} | "
                    f"{_fmt_p(c_row.get('holm_p'))} | {_fmt_ci(c_row.get('bootstrap_ci'))} |"
                )

    if cond_adasyn is not None:
        md_lines.extend(["", "## 2. Conditional `ADASYN` Applicable Subset", ""])
        if cond_adasyn["status"] == "EVALUATED":
            md_lines.append(
                f"- **Applicable:** `{cond_adasyn['n_completed_adasyn']}/{n_eligible}` | **Estimate:** `{_fmt_num(cond_adasyn['estimate'])}` | **raw_p:** `{_fmt_p(cond_adasyn['raw_p'])}` | **95% Boot CI:** `{_fmt_ci(cond_adasyn['bootstrap_ci'])}`"
            )
        else:
            md_lines.append(
                f"- **Status:** `{cond_adasyn['status']}` (`{cond_adasyn['n_completed_adasyn']}/{n_eligible}` completed)"
            )

    if adasyn_attr is not None:
        md_lines.extend(
            [
                "",
                "## 3. ADASYN MNAR Attrition Audit",
                "",
                f"- **Status:** `{adasyn_attr['status']}` | **MNAR risk flagged:** `{adasyn_attr['mnar_risk_flagged']}`",
            ]
        )
        b_smd = adasyn_attr.get("baseline_auprc_smd")
        if b_smd is not None:
            md_lines.append(
                f"- **`R0_NONE` Baseline AUPRC SMD (completed vs ADASYN-failed):** `{b_smd['smd']:.3f}` (completed mean=`{b_smd['completed_mean']:.4f}`, failed mean=`{b_smd['excluded_mean']:.4f}`)"
            )

    if eff_k is not None:
        md_lines.extend(
            [
                "",
                "## 4. `effective_k` Parity Audit",
                "",
                f"- **Parity pass:** `{eff_k['parity_pass']}` | **Max |mean delta|:** `{eff_k['max_abs_mean_delta_effective_k']}` | **Truncation E1/E2:** `{eff_k['overall_truncation_rate_e1']:.4f}` / `{eff_k['overall_truncation_rate_e2']:.4f}`",
            ]
        )

    # 5. Route-0 contrasts
    core_r0 = r0_c.get("core") or {}
    cw_none = r0_c.get("r0_cw_vs_r0_none") or {}
    r0_bases = r0_c.get("r0_baselines") or {}
    if core_r0 or cw_none:
        md_lines.extend(
            [
                "",
                "## 5. Resampling & Class-Weighting vs. Baseline (`R0_NONE` & `R0_CW`)",
                "",
            ]
        )
        if r0_bases:
            b_n = r0_bases.get("r0_none_auprc", {})
            b_cw = r0_bases.get("r0_cw_auprc", {})
            b_n_roc = r0_bases.get("r0_none_rocauc", {})
            md_lines.append(
                f"- **Deduplicated Baselines:** `R0_NONE` AUPRC=`{_fmt_num(b_n.get('estimate'), 4)}` (ROC-AUC=`{_fmt_num(b_n_roc.get('estimate'), 4)}`) | `R0_CW` AUPRC=`{_fmt_num(b_cw.get('estimate'), 4)}`"
            )
        if cw_none:
            cw_a = cw_none.get("auprc", {})
            cw_an = cw_none.get("auprc_norm", {})
            cw_r = cw_none.get("rocauc", {})
            md_lines.append(
                f"- **Deduplicated `R0_CW - R0_NONE`** (`n_ds={cw_a.get('n_datasets', 0)}`, `contexts/ds={cw_none.get('deduplicated_contexts_per_dataset', 0)}`): "
                f"Delta_AUPRC=`{_fmt_num(cw_a.get('estimate'))}` (p=`{_fmt_p(cw_a.get('raw_p'))}`, CI=`{_fmt_ci(cw_a.get('bootstrap_ci'))}`) | "
                f"Delta_AUPRC_norm=`{_fmt_num(cw_an.get('estimate'))}` | Delta_ROC_AUC=`{_fmt_num(cw_r.get('estimate'))}`"
            )
        md_lines.extend(
            [
                "",
                "| Contrast | Sampler | N | Delta_AUPRC | raw_p | holm_p | 95% Boot CI | Delta_AUPRC_norm | Delta_ROC_AUC |",
                "| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |",
            ]
        )
        for c_name, c_obj in core_r0.items():
            ov = c_obj.get("overall", {})
            ov_a = ov.get("auprc", {})
            ov_an = ov.get("auprc_norm", {})
            ov_r = ov.get("rocauc", {})
            md_lines.append(
                f"| `{c_name}` | `CORE_MEAN` | {ov_a.get('n_datasets', 0)} | {_fmt_num(ov_a.get('estimate'))} | "
                f"{_fmt_p(ov_a.get('raw_p'))} | — | {_fmt_ci(ov_a.get('bootstrap_ci'))} | "
                f"{_fmt_num(ov_an.get('estimate'))} | {_fmt_num(ov_r.get('estimate'))} |"
            )
            for s_name, s_a in (c_obj.get("by_sampler_auprc") or {}).items():
                s_an = (c_obj.get("by_sampler_auprc_norm") or {}).get(s_name, {})
                s_r = (c_obj.get("by_sampler_rocauc") or {}).get(s_name, {})
                md_lines.append(
                    f"| `{c_name}` | `{s_name}` | {s_a.get('n_datasets', 0)} | {_fmt_num(s_a.get('estimate'))} | "
                    f"{_fmt_p(s_a.get('raw_p'))} | {_fmt_p(s_a.get('holm_p'))} | {_fmt_ci(s_a.get('bootstrap_ci'))} | "
                    f"{_fmt_num(s_an.get('estimate'))} | {_fmt_num(s_r.get('estimate'))} |"
                )
        ada_r0 = r0_c.get("conditional_adasyn") or {}
        if ada_r0:
            md_lines.append("")
            md_lines.append(
                f"- **Conditional `ADASYN` vs Baselines (`N={ada_r0.get('n_datasets', 0)}` applicable datasets):**"
            )
            for c_name, s_a in (ada_r0.get("auprc") or {}).items():
                s_an = (ada_r0.get("auprc_norm") or {}).get(c_name, {})
                s_r = (ada_r0.get("rocauc") or {}).get(c_name, {})
                md_lines.append(
                    f"  - `{c_name}`: Delta_AUPRC=`{_fmt_num(s_a.get('estimate'))}` (raw_p=`{_fmt_p(s_a.get('raw_p'))}`, holm_p=`{_fmt_p(s_a.get('holm_p'))}`, CI=`{_fmt_ci(s_a.get('bootstrap_ci'))}`), Delta_AUPRC_norm=`{_fmt_num(s_an.get('estimate'))}`, Delta_ROC_AUC=`{_fmt_num(s_r.get('estimate'))}`"
                )

    # 6. Stratified order effects
    core_strat = strat.get("core") or {}
    if core_strat:
        md_lines.extend(
            [
                "",
                "## 6. Stratified Order Effects (`E2 - E1` across Core-3) by Selector, `k`, and Classifier",
                "",
                "| Factor | Level | N | Delta_AUPRC | raw_p | holm_p | 95% Boot CI | Delta_AUPRC_norm | Delta_ROC_AUC | E1-R0_NONE | E2-R0_NONE |",
                "| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: |",
            ]
        )
        for factor, key in (("Selector", "by_selector"), ("k", "by_k"), ("Classifier", "by_classifier")):
            for lvl, row in (core_strat.get(key) or {}).items():
                md_lines.append(
                    f"| `{factor}` | `{lvl}` | {row.get('n_datasets', 0)} | {_fmt_num(row.get('estimate'))} | "
                    f"{_fmt_p(row.get('raw_p'))} | {_fmt_p(row.get('holm_p'))} | {_fmt_ci(row.get('bootstrap_ci'))} | "
                    f"{_fmt_num((row.get('delta_auprc_norm') or {}).get('estimate'))} | "
                    f"{_fmt_num((row.get('delta_rocauc') or {}).get('estimate'))} | "
                    f"{_fmt_num((row.get('e1_minus_r0_none_auprc') or {}).get('estimate'))} | "
                    f"{_fmt_num((row.get('e2_minus_r0_none_auprc') or {}).get('estimate'))} |"
                )

    # 7. Feature selection stability
    core_stab = stab.get("core") or {}
    if core_stab:
        md_lines.extend(
            [
                "",
                "## 7. Feature Selection Stability (Nogueira $\\hat{\\Phi}$ & Jaccard `E1-E2`)",
                "",
                "| Route | N | Nogueira Phi | Pairwise Jaccard | Train-Val AUPRC Gap |",
                "| --- | ---: | ---: | ---: | ---: |",
            ]
        )
        for r_name in ROUTES:
            rn = (core_stab.get("by_route_nogueira") or {}).get(r_name, {})
            rj = (core_stab.get("by_route_pairwise_jaccard") or {}).get(r_name, {})
            rg = (core_stab.get("train_val_auprc_gap") or {}).get(r_name, {})
            md_lines.append(
                f"| `{r_name}` | {rn.get('n_datasets', 0)} | {_fmt_num(rn.get('estimate'), 4)} | "
                f"{_fmt_num(rj.get('estimate'), 4)} | {_fmt_num(rg.get('estimate'), 4)} |"
            )
        dnog = (core_stab.get("delta_nogueira_e2_minus_e1") or {}).get("overall", {})
        j12 = (core_stab.get("cross_route_jaccard_e1_e2") or {}).get("overall", {})
        md_lines.append("")
        md_lines.append(
            f"- **Core-3 Cross-Route `Jaccard(E1, E2)`:** mean=`{_fmt_num(j12.get('estimate'), 4)}`, median=`{_fmt_num(j12.get('median'), 4)}` | **`Delta Nogueira (E2 - E1)`:** `{_fmt_num(dnog.get('estimate'), 4)}` (raw_p=`{_fmt_p(dnog.get('raw_p'))}`, CI=`{_fmt_ci(dnog.get('bootstrap_ci'), 4)}`)"
        )

    # 8. Secondary calibration audit
    if cal_audit:
        md_lines.extend(
            [
                "",
                "## 8. Secondary Probabilistic Calibration Audit (`LR` & `RF` Raw vs. Fold-Local Analytic Prior-Shift)",
                "",
            ]
        )
        if cal_audit.get("applicable"):
            md_lines.append(
                f"- **Scope:** `{cal_audit.get('n_calibration_applicable_tasks')}/{cal_audit.get('n_total_core_tasks')}` Core-3 tasks (`included={cal_audit.get('included_classifiers')}`, `excluded={cal_audit.get('excluded_classifiers')}` via `{cal_audit.get('exclusion_reason_non_probabilistic')}`)."
            )
            cal_core = cal_audit.get("core") or {}
            md_lines.extend(
                [
                    "",
                    "### 8.1 Route Calibration Summary (Raw vs. Prior-Shift)",
                    "",
                    "| Group | Route | Mode | Brier | BSS | CITL (med) | Cal Slope (med) | ECE(q) |",
                    "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |",
                ]
            )
            for r_name in ROUTES:
                re_entry = (cal_core.get("by_route") or {}).get(r_name, {})
                for mode_k in ("raw", "prior_shift"):
                    m = re_entry.get(mode_k) or {}
                    md_lines.append(
                        f"| `CORE` | `{r_name}` | `{mode_k}` | {_fmt_num(m.get('brier'), 4)} | "
                        f"{_fmt_num(m.get('bss'), 4)} | {_fmt_num(m.get('citl_median'), 4)} | "
                        f"{_fmt_num(m.get('cal_slope_median'), 4)} | {_fmt_num(m.get('ece_quantile'), 4)} |"
                    )
            for s_name, s_routes in (cal_core.get("by_sampler_route") or {}).items():
                for r_name in ("E1", "E2"):
                    re_entry = s_routes.get(r_name, {})
                    for mode_k in ("raw", "prior_shift"):
                        m = re_entry.get(mode_k) or {}
                        md_lines.append(
                            f"| `{s_name}` | `{r_name}` | `{mode_k}` | {_fmt_num(m.get('brier'), 4)} | "
                            f"{_fmt_num(m.get('bss'), 4)} | {_fmt_num(m.get('citl_median'), 4)} | "
                            f"{_fmt_num(m.get('cal_slope_median'), 4)} | {_fmt_num(m.get('ece_quantile'), 4)} |"
                        )
            cal_c = cal_core.get("contrasts") or {}
            cw_cal = cal_c.get("R0_CW_MINUS_R0_NONE") or {}
            if cw_cal:
                md_lines.append("")
                md_lines.append(
                    f"- **`R0_CW` Prior-Shift Gain (`BSS_PS - BSS_raw`):** `{_fmt_num((cw_cal.get('ps_gain_bss') or {}).get('estimate'), 4)}` "
                    f"(p=`{_fmt_p((cw_cal.get('ps_gain_bss') or {}).get('raw_p'))}`) | "
                    f"**`R0_CW - R0_NONE` BSS:** raw=`{_fmt_num((cw_cal.get('raw_delta_bss') or {}).get('estimate'), 4)}`, "
                    f"PS=`{_fmt_num((cw_cal.get('ps_delta_bss') or {}).get('estimate'), 4)}`"
                )
            for c_lbl in ("E1_MINUS_R0_NONE", "E2_MINUS_R0_NONE"):
                blk = cal_c.get(c_lbl) or {}
                for s_name in core_in_run:
                    raw_bss = (blk.get("raw_delta_bss_by_sampler") or {}).get(s_name, {})
                    ps_bss = (blk.get("ps_delta_bss_by_sampler") or {}).get(s_name, {})
                    md_lines.append(
                        f"- **`{c_lbl} [{s_name}]` Delta BSS:** raw=`{_fmt_num(raw_bss.get('estimate'), 4)}` (holm_p=`{_fmt_p(raw_bss.get('holm_p'))}`) -> "
                        f"PS=`{_fmt_num(ps_bss.get('estimate'), 4)}` (holm_p=`{_fmt_p(ps_bss.get('holm_p'))}`)"
                    )
            by_clf_cal = cal_core.get("by_classifier_route") or {}
            if by_clf_cal:
                md_lines.extend(
                    [
                        "",
                        "### 8.2 Classifier Calibration Breakdown (`LR` vs. `RF`, Raw vs. Prior-Shift)",
                        "",
                        "| Classifier | Route | Mode | Brier | BSS | CITL (med) | Cal Slope (med) | ECE(q) | PS Gain BSS |",
                        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
                    ]
                )
                for clf_k, r_map in by_clf_cal.items():
                    for r_name in ROUTES:
                        re_entry = (r_map or {}).get(r_name, {})
                        gain_ps = re_entry.get("recalibration_gain_bss_mean")
                        for mode_k in ("raw", "prior_shift"):
                            m = re_entry.get(mode_k) or {}
                            gain_str = (
                                _fmt_num(gain_ps, 4)
                                if (mode_k == "prior_shift" and r_name != "R0_NONE")
                                else "—"
                            )
                            md_lines.append(
                                f"| `{clf_k}` | `{r_name}` | `{mode_k}` | {_fmt_num(m.get('brier'), 4)} | "
                                f"{_fmt_num(m.get('bss'), 4)} | {_fmt_num(m.get('citl_median'), 4)} | "
                                f"{_fmt_num(m.get('cal_slope_median'), 4)} | {_fmt_num(m.get('ece_quantile'), 4)} | "
                                f"{gain_str} |"
                            )
                md_lines.append("")
                md_lines.append(
                    "- **Methodological note:** Analytic Prior-Shift is exact in log-odds space for `LR` and resampled empirical priors (`E1`/`E2`), whereas tree-ensemble class weighting (`RF` + `R0_CW`) can deviate from an exact `0.50` log-odds prior shift."
                )
        else:
            md_lines.append(
                f"- **Status:** Not applicable (`{cal_audit.get('exclusion_reason_non_probabilistic')}`)"
            )

    # 9. Dataset diagnostics & Welch volume safeguard
    per_ds = ds_diag.get("per_dataset") or []
    if per_ds:
        md_lines.extend(
            [
                "",
                "## 9. Cohort Diagnostics (`p/n`, `n_min`, EPV, Riley Lower Bound, Collinearity & Welch Volume Safeguard)",
                "",
                f"- **Volume baseline evaluated:** `{ds_diag.get('n_volume_evaluated', 0)}/{ds_diag.get('n_datasets', 0)}` datasets | **Note:** `{ds_diag.get('riley_interpretation_note')}`",
                f"- **Upstream global Z-score (>=0.99):** `{ds_diag.get('n_upstream_global_zscore_ge_99', 0)}/{ds_diag.get('n_datasets', 0)}` datasets | **E2+RUS rank-deficient (any k):** `{ds_diag.get('n_e2_rus_rank_deficient_any_k', 0)}/{ds_diag.get('n_datasets', 0)}` datasets",
                "",
                "| Dataset | n | p | p/n | n_min | Min EPV | Riley min_n (k=8) | Redundant |r|>0.90 | Vol Status | Vol AUPRC | R0_NONE AUPRC | Max |rho_vol| |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: |",
            ]
        )
        for row in per_ds:
            epv_vals = list((row.get("epv_by_k") or {}).values())
            min_epv = min(epv_vals) if epv_vals else None
            riley_map = row.get("riley_min_n_by_k") or {}
            riley_ref = riley_map.get("8", row.get("riley_min_n_5_predictors"))
            md_lines.append(
                f"| `{row['dataset_id']}` | {row['n_samples']} | {row['n_features']} | "
                f"{_fmt_num(row['p_over_n'], 2)} | {row['n_minority']} | {_fmt_num(min_epv, 2)} | "
                f"{riley_ref if riley_ref is not None else 'n/a'} | "
                f"{_fmt_num(row['collinearity_redundant_feature_fraction_90'], 2)} | "
                f"`{row['volume_status']}` | {_fmt_num(row.get('volume_baseline_auprc'), 4)} | "
                f"{_fmt_num(row.get('r0_none_auprc_precal_mean'), 4)} | "
                f"{_fmt_num(row.get('max_abs_spearman_all_features'), 3)} |"
            )

    ir_sens = analysis_payload.get("ir_sensitivity_stratum")
    if isinstance(ir_sens, Mapping):
        thresh = float(ir_sens.get("threshold", 1.85))
        md_lines.extend(
            [
                "",
                f"## 10. Pre-Specified Imbalance Sensitivity Stratum (`IR >= {thresh:.2f}`) & Exploratory `IR` Trend",
                "",
                f"- **Status:** `{ir_sens.get('status')}` | **`IR >= {thresh:.2f}` datasets:** `{ir_sens.get('n_datasets', 0)}` | **Mild imbalance (`IR < {thresh:.2f}`):** `{ir_sens.get('mild_imbalance_n_datasets', 0)}`",
            ]
        )
        sub_h1 = ir_sens.get("core_h1_inference")
        if ir_sens.get("status") == "EVALUATED" and isinstance(sub_h1, Mapping):
            sg = sub_h1.get("global") or {}
            sg_hp = _fmt_p(sg.get("holm_p")) if "holm_p" in sg else "n/a"
            md_lines.extend(
                [
                    f"- **Stratum Global Delta_AUPRC:** `{_fmt_num(sg.get('estimate'))}` | **raw_p:** `{_fmt_p(sg.get('raw_p'))}` | **holm_p:** `{sg_hp}` | **95% Boot CI:** `{_fmt_ci(sg.get('bootstrap_ci'))}`",
                    "",
                    "| Sampler | N | Estimate | SE | raw_p | holm_p | 95% Boot CI |",
                    "| --- | ---: | ---: | ---: | ---: | ---: | --- |",
                ]
            )
            for s_name, s_row in (sub_h1.get("per_sampler") or {}).items():
                md_lines.append(
                    f"| `{s_name}` | {s_row['n_datasets']} | {_fmt_num(s_row['estimate'])} | "
                    f"{_fmt_num(s_row['standard_error'])} | {_fmt_p(s_row.get('raw_p'))} | "
                    f"{_fmt_p(s_row.get('holm_p'))} | {_fmt_ci(s_row.get('bootstrap_ci'))} |"
                )
        sp = ir_sens.get("spearman_ir_vs_delta_auprc")
        if isinstance(sp, Mapping):
            md_lines.append(
                f"- **Exploratory Spearman (`Delta_AUPRC` vs `IR`, N={sp.get('n_datasets')}):** `rho={_fmt_num(sp.get('rho'), 4)}` (`p={_fmt_p(sp.get('p_value'))}`)"
            )

    return "\n".join(md_lines) + "\n"


def run_benchmark(args: argparse.Namespace) -> Dict[str, Any]:
    t_total0 = time.perf_counter()
    project_root = Path(args.project_root).resolve()
    config = load_experiment_config(str(args.config))
    out_dir = Path(args.output_dir).resolve()
    tasks_dir = out_dir / "tasks"
    if out_dir.exists() and not args.resume and not args.overwrite:
        if any(out_dir.iterdir()):
            raise FileExistsError(
                f"Directorio de salida no vacío: {out_dir}. Pase --resume o --overwrite."
            )
    out_dir.mkdir(parents=True, exist_ok=True)
    tasks_dir.mkdir(parents=True, exist_ok=True)

    repro_meta = (
        capture_source_revision(
            str(project_root),
            require_clean=True,
            require_tag=False,
            required_tracked_paths=(),
        )
        if args.strict_git
        else capture_reproducibility_metadata(str(project_root))
    )

    selectors = tuple(
        str(s).upper() for s in (args.selectors or config["search_space"]["selectors"])
    )
    k_values = tuple(int(k) for k in (args.k_values or config["search_space"]["k_values"]))
    samplers = tuple(
        str(s).upper() for s in (args.samplers or config["search_space"]["samplers"])
    )
    classifiers = tuple(
        str(c).upper()
        for c in (
            args.classifiers
            or [
                name
                for name, spec in config["models"].items()
                if isinstance(spec, Mapping) and spec.get("inclusion") == "INCLUDED"
            ]
        )
    )
    outer_splits = int(args.outer_splits or config["validation"]["outer_splits"])
    outer_repeats = int(args.outer_repeats or config["validation"]["outer_repeats"])
    inner_splits = int(args.inner_splits or config["validation"]["inner_splits"])
    master_seed = int(args.seed if args.seed is not None else config["validation"]["master_seed"])
    k_neighbors_default = int(config["search_space"].get("k_neighbors_default", 5))
    elasticnet_l1_ratio = float(config["search_space"].get("elasticnet_l1_ratio", 0.5))
    mi_n_bins = int(config["search_space"].get("mi_n_bins", 5))
    mi_miller_madow = bool(config["search_space"].get("mi_miller_madow", True))
    const_policy = str(config["preprocessing"]["constant_feature_policy"])
    nzv_policy = str(config["preprocessing"]["near_zero_variance_policy"])

    min_minority_count = (
        None
        if args.min_minority_count is not None and args.min_minority_count <= 0
        else (
            args.min_minority_count
            if args.min_minority_count is not None
            else config.get("eligibility", {}).get("min_minority_count")
        )
    )
    min_imbalance_ratio = (
        None
        if args.min_imbalance_ratio is not None and args.min_imbalance_ratio <= 1.0
        else (
            args.min_imbalance_ratio
            if args.min_imbalance_ratio is not None
            else config.get("eligibility", {}).get("min_imbalance_ratio")
        )
    )

    raw_tables: List[Tuple[str, pd.DataFrame, str]] = []
    if args.input_csv or args.datasets_dir:
        raw_tables.extend(_load_csv_tables(args.input_csv or [], args.datasets_dir))
    if args.radmlbench_datasets or args.radmlbench_all:
        raw_tables.extend(
            _load_radmlbench_tables(
                args.radmlbench_datasets,
                load_all=bool(args.radmlbench_all),
                cache_dir=Path(args.cache_dir),
            )
        )
    if not raw_tables:
        raise ValueError(
            "Debe especificar al menos una fuente de datos: --input-csv, --datasets-dir, "
            "--radmlbench-datasets o --radmlbench-all."
        )

    audit_key = resolve_audit_key(config)
    prepared_datasets: Dict[str, Tuple[pd.DataFrame, np.ndarray, Optional[np.ndarray], np.ndarray]] = {}
    eligibility_log: List[Dict[str, Any]] = []
    for ds_id, raw_df, ds_sha in raw_tables:
        if ds_id in {row["dataset_id"] for row in eligibility_log}:
            raise ValueError(f"dataset_id duplicado entre fuentes: {ds_id}")
        bundle, meta_row = _prepare_dataset_frame(
            raw_df,
            dataset_id=ds_id,
            data_sha256=ds_sha,
            audit_key=audit_key,
            outer_splits=outer_splits,
            inner_splits=inner_splits,
            min_minority_count=min_minority_count,
            min_imbalance_ratio=min_imbalance_ratio,
        )
        eligibility_log.append(meta_row)
        if bundle is not None:
            prepared_datasets[ds_id] = bundle

    eligible_ids = sorted(prepared_datasets)
    if not eligible_ids:
        raise RuntimeError(f"Ningún dataset resultó elegible. Revise eligibility_log: {eligibility_log}")

    dataset_diagnostics_by_id: Dict[str, Dict[str, Any]] = {}
    volume_corr_maps: Dict[str, Dict[int, float]] = {}
    for ds_id in eligible_ids:
        X_ds, y_ds, groups_ds, _ = prepared_datasets[ds_id]
        ds_outer_splits = list(
            DatasetLoader.get_outer_cv_splits(
                X_ds,
                y_ds,
                groups=groups_ds,
                n_splits=outer_splits,
                n_repeats=outer_repeats,
                random_state=master_seed,
                dataset_id=ds_id,
            )
        )
        tbl_diag = audit_radiomics_table_diagnostics(
            X_ds,
            y_ds,
            groups=groups_ds,
            k_values=k_values,
            outer_splits=outer_splits,
            inner_splits=inner_splits,
        )
        tbl_diag["riley_interpretation_note"] = (
            "LOWER_BOUND_IN_HIGH_DIM_P_GG_N (uses retained k rather than effective degrees of freedom across p)"
        )
        vol_diag = evaluate_volume_baseline_and_confounding(X_ds, y_ds, ds_outer_splits)
        dataset_diagnostics_by_id[ds_id] = {
            "dataset_id": ds_id,
            "table_diagnostics": tbl_diag,
            "volume_safeguard": vol_diag,
        }
        volume_corr_maps[ds_id] = _compute_volume_spearman_map(
            X_ds, vol_diag.get("primary_volume_column")
        )

    pending_tasks: List[Dict[str, Any]] = []
    completed_results: List[Dict[str, Any]] = []
    for ds_id in eligible_ids:
        X, y, groups, sample_ids = prepared_datasets[ds_id]
        ds_meta = next(r for r in eligibility_log if r["dataset_id"] == ds_id)
        for sampler, selector, k_val, clf in itertools.product(
            samplers, selectors, k_values, classifiers
        ):
            task_path = tasks_dir / f"{ds_id}__{selector}__k{k_val}__{sampler}__{clf}.json"
            if args.resume and task_path.is_file():
                try:
                    cached_res = json.loads(task_path.read_text(encoding="utf-8"))
                    if (
                        cached_res.get("task_schema_version") == 2
                        and cached_res.get("status") in {"SUCCESS", "FAILED"}
                    ):
                        completed_results.append(cached_res)
                        continue
                except Exception:
                    pass
            pending_tasks.append(
                {
                    "dataset_id": ds_id,
                    "cohort_family": ds_meta["cohort_family"],
                    "sampler": sampler,
                    "selector": selector,
                    "k": int(k_val),
                    "classifier": clf,
                    "X": X,
                    "y": y,
                    "groups": groups,
                    "sample_ids": sample_ids,
                    "param_grid": get_model_grid(config, clf),
                    "master_seed": master_seed,
                    "outer_splits": outer_splits,
                    "outer_repeats": outer_repeats,
                    "inner_splits": inner_splits,
                    "k_neighbors_default": k_neighbors_default,
                    "elasticnet_l1_ratio": elasticnet_l1_ratio,
                    "mi_n_bins": mi_n_bins,
                    "mi_miller_madow": mi_miller_madow,
                    "constant_feature_policy": const_policy,
                    "near_zero_variance_policy": nzv_policy,
                    "volume_corr_by_col": volume_corr_maps[ds_id],
                    "task_output_path": str(task_path),
                }
            )

    workers = max(1, int(args.workers))
    if pending_tasks:
        t_exec0 = time.perf_counter()
        last_hb = t_exec0
        total_pending = len(pending_tasks)
        done_count = 0
        if workers == 1:
            for item in pending_tasks:
                completed_results.append(_execute_benchmark_task(item))
                done_count += 1
                now = time.perf_counter()
                if (now - last_hb >= 20.0) or (done_count == total_pending):
                    print(
                        f"[run_benchmark] progress: {done_count}/{total_pending} tasks "
                        f"({100.0 * done_count / total_pending:.1f}%, elapsed={now - t_exec0:.1f}s)",
                        file=sys.stderr,
                        flush=True,
                    )
                    last_hb = now
        else:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                pending_set = {
                    pool.submit(_execute_benchmark_task, item) for item in pending_tasks
                }
                while pending_set:
                    done_set, pending_set = wait_futures(
                        pending_set, timeout=20.0, return_when=FIRST_COMPLETED
                    )
                    for fut in done_set:
                        completed_results.append(fut.result())
                        done_count += 1
                    now = time.perf_counter()
                    if (now - last_hb >= 20.0) or (not pending_set):
                        print(
                            f"[run_benchmark] progress: {done_count}/{total_pending} tasks "
                            f"({100.0 * done_count / total_pending:.1f}%, "
                            f"active={min(workers, len(pending_set))}, elapsed={now - t_exec0:.1f}s)",
                            file=sys.stderr,
                            flush=True,
                        )
                        last_hb = now

    completed_results.sort(
        key=lambda r: (r["dataset_id"], r["sampler"], r["selector"], int(r["k"]), r["classifier"])
    )

    # Verify R0 baseline digest parity across completing samplers per (dataset, selector, k, classifier)
    by_subcontext: Dict[Tuple[str, str, int, str], List[Dict[str, Any]]] = {}
    for res in completed_results:
        if res["status"] == "SUCCESS":
            key = (res["dataset_id"], res["selector"], int(res["k"]), res["classifier"])
            by_subcontext.setdefault(key, []).append(res)
    for sub_k, group_rows in by_subcontext.items():
        if len(group_rows) > 1:
            require_identical_baseline_digests(group_rows)

    all_traces: List[Dict[str, Any]] = []
    effect_rows: List[Dict[str, Any]] = []
    baseline_r0_by_dataset: Dict[str, List[float]] = {}
    for res in completed_results:
        all_traces.extend(res.get("traces", []))
        effect_rows.append(_build_task_effect_row(res))
        if res["status"] == "SUCCESS" and res.get("r0_none_auprc_precal") is not None:
            baseline_r0_by_dataset.setdefault(res["dataset_id"], []).append(
                float(res["r0_none_auprc_precal"])
            )

    effects_df = pd.DataFrame(effect_rows)
    traces_df = pd.DataFrame(all_traces)
    effects_path = out_dir / "context_effects.tsv"
    traces_path = out_dir / "all_traces.tsv"
    effects_df.to_csv(effects_path, sep="\t", index=False, lineterminator="\n")
    traces_df.to_csv(traces_path, sep="\t", index=False, lineterminator="\n")

    core_in_run = [s for s in H1_CORE_SAMPLERS if s in set(samplers)] or list(samplers)
    sec_in_run = [s for s in H1_SECONDARY_SAMPLERS if s in set(samplers) and s not in set(core_in_run)]
    decoupled = aggregate_decoupled_benchmark_effects(
        effects_df,
        core_samplers=core_in_run,
        secondary_samplers=sec_in_run,
        selectors=selectors,
        k_values=k_values,
        classifiers=classifiers,
    )

    boot_n = min(int(args.bootstrap_draws), 99_999)
    core_h1_inference: Optional[Dict[str, Any]] = None
    small_n_fallback_contrasts: Optional[Dict[str, Any]] = None
    core_eff = decoupled["core_sampler_effects"]
    if len(decoupled["core_completed_dataset_ids"]) >= 2 and len(core_in_run) >= 2:
        if bool(args.cluster_by_cohort_family) and "cohort_family" in core_eff.columns:
            n_core_clusters = int(core_eff.drop_duplicates("dataset_id")["cohort_family"].nunique())
        else:
            n_core_clusters = int(len(decoupled["core_completed_dataset_ids"]))
        used_holm_policy = False
        if n_core_clusters >= 4:
            try:
                core_h1_inference = run_h1_dataset_level_inference(
                    core_eff,
                    samplers=core_in_run,
                    design_size=None,
                    bootstrap_draws=boot_n,
                    seed=master_seed,
                    cluster_by_cohort_family=bool(args.cluster_by_cohort_family),
                    multiplicity_policy="HOLM_FOUR_RAW_PVALUES",
                )
                used_holm_policy = True
            except ConfirmatoryInferenceError:
                used_holm_policy = False
        if not used_holm_policy:
            core_h1_inference = run_h1_dataset_level_inference(
                core_eff,
                samplers=core_in_run,
                design_size=None,
                bootstrap_draws=boot_n,
                seed=master_seed,
                cluster_by_cohort_family=bool(args.cluster_by_cohort_family),
                multiplicity_policy="NONE_SINGLE_PRIMARY",
            )
            piv = core_eff.pivot(index="dataset_id", columns="sampler", values="Delta_AUPRC")
            over_cols = [s for s in ("SMOTE", "ADASYN", "ROS") if s in piv.columns]
            if "RUS" in piv.columns and over_cols:
                meta_fam = (
                    core_eff.drop_duplicates("dataset_id")
                    .set_index("dataset_id")["cohort_family"]
                    if "cohort_family" in core_eff.columns
                    else None
                )
                fb_df = pd.DataFrame(
                    {
                        "dataset_id": piv.index.astype(str),
                        "GLOBAL_ORDER_EFFECT": piv.mean(axis=1).to_numpy(dtype=float),
                        "OVERSAMPLING_MINUS_RUS": (
                            piv[over_cols].mean(axis=1) - piv["RUS"]
                        ).to_numpy(dtype=float),
                    }
                )
                if meta_fam is not None:
                    fb_df["cohort_family"] = meta_fam.loc[piv.index].astype(str).to_numpy()
                small_n_fallback_contrasts = apply_holm_to_summary_dict(
                    {
                        "GLOBAL_ORDER_EFFECT": summarize_dataset_level_effects(
                            fb_df,
                            "GLOBAL_ORDER_EFFECT",
                            bootstrap_draws=boot_n,
                            seed=master_seed,
                            cluster_by_cohort_family=bool(args.cluster_by_cohort_family),
                        ),
                        "OVERSAMPLING_MINUS_RUS": summarize_dataset_level_effects(
                            fb_df,
                            "OVERSAMPLING_MINUS_RUS",
                            bootstrap_draws=boot_n,
                            seed=master_seed,
                            cluster_by_cohort_family=bool(args.cluster_by_cohort_family),
                        ),
                    },
                    alpha=0.05,
                    family_name="SMALL_N_FALLBACK_HOLM_2",
                )

    four_sampler_inference: Optional[Dict[str, Any]] = None
    four_eff = decoupled["four_sampler_complete_effects"]
    if (
        len(decoupled["all_samplers_completed_dataset_ids"]) >= 2
        and set(samplers) == {"SMOTE", "ADASYN", "ROS", "RUS"}
    ):
        n_four_clusters = (
            int(four_eff.drop_duplicates("dataset_id")["cohort_family"].nunique())
            if bool(args.cluster_by_cohort_family) and "cohort_family" in four_eff.columns
            else int(len(decoupled["all_samplers_completed_dataset_ids"]))
        )
        four_policy = "NONE_SINGLE_PRIMARY"
        if n_four_clusters >= 4:
            try:
                four_sampler_inference = run_h1_dataset_level_inference(
                    four_eff,
                    samplers=("SMOTE", "ADASYN", "ROS", "RUS"),
                    design_size=None,
                    bootstrap_draws=boot_n,
                    seed=master_seed,
                    cluster_by_cohort_family=bool(args.cluster_by_cohort_family),
                    multiplicity_policy="HOLM_FOUR_RAW_PVALUES",
                )
                four_policy = "HOLM_FOUR_RAW_PVALUES"
            except ConfirmatoryInferenceError:
                four_policy = "NONE_SINGLE_PRIMARY"
        if four_policy == "NONE_SINGLE_PRIMARY":
            four_sampler_inference = run_h1_dataset_level_inference(
                four_eff,
                samplers=("SMOTE", "ADASYN", "ROS", "RUS"),
                design_size=None,
                bootstrap_draws=boot_n,
                seed=master_seed,
                cluster_by_cohort_family=bool(args.cluster_by_cohort_family),
                multiplicity_policy="NONE_SINGLE_PRIMARY",
            )

    conditional_adasyn: Optional[Dict[str, Any]] = None
    if "ADASYN" in decoupled["secondary_sampler_effects"]:
        conditional_adasyn = run_conditional_adasyn_analysis(
            decoupled["secondary_sampler_effects"]["ADASYN"],
            total_eligible_datasets=len(eligible_ids),
            bootstrap_draws=boot_n,
            seed=master_seed,
            cluster_by_cohort_family=bool(args.cluster_by_cohort_family),
        )

    # Audit ADASYN MNAR attrition across datasets completing vs failing ADASYN
    meta_rows = [r for r in eligibility_log if r["eligible"]]
    meta_df = pd.DataFrame(meta_rows)
    baseline_map = {ds: float(np.mean(vals)) for ds, vals in baseline_r0_by_dataset.items() if vals}
    adasyn_attrition_audit: Optional[Dict[str, Any]] = None
    if "ADASYN" in set(samplers):
        adasyn_comp = decoupled["secondary_completed_dataset_ids"].get("ADASYN", [])
        adasyn_fail = decoupled["secondary_failed_dataset_ids"].get("ADASYN", [])
        if adasyn_comp:
            fail_df = effects_df.loc[effects_df["status"] != "SUCCESS"]
            adasyn_attrition_audit = audit_observed_dataset_attrition(
                meta_df,
                completed_dataset_ids=adasyn_comp,
                excluded_dataset_ids=adasyn_fail,
                failure_records=fail_df if not fail_df.empty else None,
                baseline_auprc=baseline_map if len(baseline_map) == len(meta_rows) else None,
            )

    effective_k_audit: Optional[Dict[str, Any]] = None
    if not traces_df.empty:
        succ_traces = traces_df.loc[traces_df["bundle_status"] == "SUCCESS"]
        if not succ_traces.empty:
            effective_k_audit = audit_effective_k_asymmetry(succ_traces)

    secondary_analyses = _compute_secondary_analyses(
        decoupled=decoupled,
        core_in_run=core_in_run,
        selectors=selectors,
        k_values=k_values,
        classifiers=classifiers,
        dataset_diagnostics_by_id=dataset_diagnostics_by_id,
        bootstrap_draws=boot_n,
        master_seed=master_seed,
        cluster_by_cohort_family=bool(args.cluster_by_cohort_family),
    )

    sens_threshold = float(getattr(args, "sensitivity_ir_threshold", 1.85))
    ir_sensitivity = _compute_ir_sensitivity_stratum(
        core_eff=core_eff,
        core_in_run=core_in_run,
        eligibility_log=eligibility_log,
        threshold=sens_threshold,
        bootstrap_draws=boot_n,
        seed=master_seed,
        cluster_by_cohort_family=bool(args.cluster_by_cohort_family),
    )

    analysis_payload: Dict[str, Any] = {
        "execution_mode": "PRAGMATIC_BENCHMARK_V5",
        "elapsed_seconds": round(time.perf_counter() - t_total0, 4),
        "configuration_sha256": canonical_config_sha256(config),
        "reproducibility": {
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "git": repro_meta,
            "design": {
                "selectors": list(selectors),
                "k_values": list(k_values),
                "samplers": list(samplers),
                "classifiers": list(classifiers),
                "outer_splits": outer_splits,
                "outer_repeats": outer_repeats,
                "inner_splits": inner_splits,
                "master_seed": master_seed,
            },
        },
        "eligibility_log": eligibility_log,
        "completion_summary": {
            "n_eligible_datasets": len(eligible_ids),
            "core_samplers": core_in_run,
            "core_completed_datasets": len(decoupled["core_completed_dataset_ids"]),
            "core_completed_ids": decoupled["core_completed_dataset_ids"],
            "secondary_completed_counts": {
                s: len(v) for s, v in decoupled["secondary_completed_dataset_ids"].items()
            },
            "secondary_failed_counts": {
                s: len(v) for s, v in decoupled["secondary_failed_dataset_ids"].items()
            },
            "n_tasks_total": len(completed_results),
            "n_tasks_succeeded": int(sum(r["status"] == "SUCCESS" for r in completed_results)),
            "n_tasks_failed": int(sum(r["status"] != "SUCCESS" for r in completed_results)),
            "total_warnings": int(sum(int(r.get("warnings_count", 0)) for r in completed_results)),
        },
        "core_h1_inference": core_h1_inference,
        "small_n_fallback_contrasts": small_n_fallback_contrasts,
        "full_four_sampler_inference": four_sampler_inference,
        "conditional_adasyn_analysis": conditional_adasyn,
        "adasyn_mnar_attrition_audit": adasyn_attrition_audit,
        "effective_k_parity_audit": effective_k_audit,
        "ir_sensitivity_stratum": ir_sensitivity,
        **secondary_analyses,
        "paths": {
            "context_effects_tsv": str(effects_path),
            "all_traces_tsv": str(traces_path),
        },
    }
    analysis_path = out_dir / "benchmark_analysis.json"
    report_path = out_dir / "BENCHMARK_REPORT.md"
    analysis_payload["paths"]["analysis_json"] = str(analysis_path)
    analysis_payload["paths"]["report_md"] = str(report_path)
    _atomic_write_text(report_path, _render_benchmark_markdown_report(analysis_payload))
    _atomic_write_json(analysis_path, analysis_payload)
    return analysis_payload


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run pragmatic Plan-A paired radiomics benchmark without governance/key deadlocks."
    )
    parser.add_argument("--config", default="configs/confirmatory_experiment.yaml")
    parser.add_argument("--project-root", default=".")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--cache-dir", default="data/radMLBench_cache")
    parser.add_argument("--input-csv", nargs="+", default=None)
    parser.add_argument("--datasets-dir", default=None)
    parser.add_argument("--radmlbench-datasets", nargs="+", default=None)
    parser.add_argument("--radmlbench-all", action="store_true")
    parser.add_argument("--selectors", nargs="+", default=None)
    parser.add_argument("--k-values", nargs="+", type=int, default=None)
    parser.add_argument("--samplers", nargs="+", default=None)
    parser.add_argument("--classifiers", nargs="+", default=None)
    parser.add_argument("--outer-splits", type=int, default=None)
    parser.add_argument("--outer-repeats", type=int, default=None)
    parser.add_argument("--inner-splits", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--bootstrap-draws", type=int, default=9999)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--min-minority-count", type=int, default=None)
    parser.add_argument("--min-imbalance-ratio", type=float, default=None)
    parser.add_argument("--sensitivity-ir-threshold", type=float, default=1.85)
    parser.add_argument("--cluster-by-cohort-family", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--strict-git", action="store_true")
    args = parser.parse_args(argv)

    summary = run_benchmark(args)
    print(
        json.dumps(
            {
                "execution_mode": summary["execution_mode"],
                "completion_summary": summary["completion_summary"],
                "paths": summary["paths"],
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
