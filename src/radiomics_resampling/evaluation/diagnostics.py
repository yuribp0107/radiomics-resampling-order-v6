"""Radiomics table diagnostics (EPV, Riley, collinearity) and Welch volume safeguards."""

from __future__ import annotations

import math
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

_EXCLUDED_VOLUME_TOKENS = (
    "surfacevolumeratio",
    "surface_volume_ratio",
    "surface2volumeratio",
    "volumenum",
    "volume_num",
    "volumenumber",
    "volume_number",
    "volumecount",
    "volume_count",
    "volumedensity",
    "volume_density",
)
_EXCLUDED_VOLUME_WORDS = frozenset(
    {"ratio", "fraction", "frac", "density", "percent", "pixels"}
)


def _finite_or_none(value: float) -> Optional[float]:
    return float(value) if np.isfinite(value) else None


def detect_volume_columns(columns: Sequence[str]) -> List[str]:
    """Identify ROI volume features while excluding shape ratios, counts, and densities."""
    detected: List[str] = []
    for raw_col in columns:
        name = str(raw_col)
        norm = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
        if not norm:
            continue
        words = norm.split("_")
        if any(tok in norm for tok in _EXCLUDED_VOLUME_TOKENS) or any(
            word in _EXCLUDED_VOLUME_WORDS for word in words
        ):
            continue
        if (
            "voxelvolume" in norm
            or "voxel_volume" in norm
            or "meshvolume" in norm
            or "mesh_volume" in norm
            or "roi_volume" in norm
            or "tumor_volume" in norm
            or "lesion_volume" in norm
            or "volume_ml" in norm
            or "volume_mm3" in norm
            or norm == "volume"
            or norm.endswith("_volume")
            or norm in {"volumecc", "volumemm"}
            or norm.endswith(("_volumecc", "_volumemm"))
        ):
            detected.append(name)
    return detected


def _riley_min_sample_size(
    prevalence: float, n_predictors: int = 5, shrinkage: float = 0.90
) -> Optional[int]:
    """Compute Riley et al. (BMJ 2020) minimum sample size (Criteria 1, 2, and 3) for binary prediction."""
    if not (0.0 < prevalence < 1.0) or n_predictors < 1 or not (0.0 < shrinkage < 1.0):
        return None
    n3 = ((1.96 / 0.05) ** 2) * prevalence * (1.0 - prevalence)
    ll_null_per_obs = prevalence * math.log(prevalence) + (1.0 - prevalence) * math.log(
        1.0 - prevalence
    )
    r2_cs_max = 1.0 - math.exp(2.0 * ll_null_per_obs)
    r2_cs = 0.15 * r2_cs_max
    if r2_cs <= 0.0 or r2_cs >= shrinkage:
        return int(math.ceil(n3))
    denom1 = (shrinkage - 1.0) * math.log(1.0 - (r2_cs / shrinkage))
    n1 = (float(n_predictors) / denom1) if denom1 > 0.0 else 0.0
    s_nag = r2_cs / (r2_cs + 0.05 * r2_cs_max)
    n2 = 0.0
    if r2_cs < s_nag < 1.0:
        denom2 = (s_nag - 1.0) * math.log(1.0 - (r2_cs / s_nag))
        if denom2 > 0.0:
            n2 = float(n_predictors) / denom2
    return int(math.ceil(max(n1, n2, n3)))


def audit_radiomics_table_diagnostics(
    X: pd.DataFrame,
    y: np.ndarray,
    *,
    groups: Optional[np.ndarray] = None,
    k_values: Sequence[int] = (2, 4, 8, 16),
    outer_splits: int = 5,
    inner_splits: int = 3,
    corr_threshold_90: float = 0.90,
    corr_threshold_95: float = 0.95,
) -> Dict[str, Any]:
    """Summarize EPV, Riley sample size, collinearity blocks, and ADASYN risk."""
    X_df = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
    y_arr = np.asarray(y)
    if y_arr.ndim != 1 or len(y_arr) != len(X_df) or len(y_arr) == 0:
        raise ValueError("X e y deben estar alineados y no vacíos.")
    if set(np.unique(y_arr)) != {0, 1}:
        raise ValueError("y debe ser binario 0/1 con ambas clases presentes.")
    if outer_splits < 2 or inner_splits < 2:
        raise ValueError("outer_splits e inner_splits deben ser >= 2.")

    n_samples = int(len(y_arr))
    if groups is not None:
        raw_groups = np.asarray(groups, dtype=object)
        if raw_groups.ndim != 1 or len(raw_groups) != n_samples:
            raise ValueError("groups debe ser un vector 1D de igual longitud que y.")
        cleaned_groups: List[str] = []
        for value in raw_groups:
            if isinstance(value, (list, tuple, dict, set, np.ndarray, pd.Series, pd.Index)):
                raise ValueError("groups contiene elementos no escalares inválidos.")
            na_flag = pd.isna(value)
            if not isinstance(na_flag, (bool, np.bool_)) or value is None or bool(na_flag):
                raise ValueError("groups no admite valores ausentes (None/NaN/pd.NA).")
            text = str(value).strip()
            if not text:
                raise ValueError("groups no admite identificadores vacíos.")
            cleaned_groups.append(text)
        n_unique_subjects = int(len(np.unique(np.asarray(cleaned_groups, dtype=str))))
    else:
        n_unique_subjects = n_samples
    n_features = int(X_df.shape[1])
    p_over_n = float(n_features / max(1, n_samples))
    n_positives = int(np.sum(y_arr == 1))
    n_negatives = int(np.sum(y_arr == 0))
    n_minority = int(min(n_positives, n_negatives))
    prevalence_class_1 = float(n_positives / n_samples)
    minority_prevalence = float(n_minority / n_samples)
    positive_is_minority = bool(prevalence_class_1 <= 0.5 + 1e-12)
    imbalance_ratio = float(max(n_positives, n_negatives) / max(1, n_minority))

    inner_fraction = ((outer_splits - 1.0) / outer_splits) * (
        (inner_splits - 1.0) / inner_splits
    )
    expected_inner_train_n = float(n_samples * inner_fraction)
    expected_inner_train_n_minority = float(n_minority * inner_fraction)

    clean_ks = sorted({int(k) for k in k_values if int(k) >= 1})
    epv_by_k = {
        str(k): round(float(expected_inner_train_n_minority / float(k)), 4)
        for k in clean_ks
    }
    k_exceeding_inner_n = [int(k) for k in clean_ks if float(k) > expected_inner_train_n]
    low_epv_k_values = [
        int(k) for k in clean_ks if (expected_inner_train_n_minority / float(k)) < 5.0
    ]
    inner_minority_floor = (
        ((n_minority * (outer_splits - 1)) // outer_splits) * (inner_splits - 1)
    ) // inner_splits
    e2_rus_inner_n_fit_floor = int(2 * inner_minority_floor)
    e2_rus_inner_rank_deficient_k_values = [
        int(k) for k in clean_ks if e2_rus_inner_n_fit_floor < int(k)
    ]
    riley_min_n = _riley_min_sample_size(minority_prevalence, n_predictors=5, shrinkage=0.90)
    riley_min_n_by_k = {
        str(k): _riley_min_sample_size(minority_prevalence, n_predictors=int(k), shrinkage=0.90)
        for k in clean_ks
    }

    # Collinearity diagnostics on non-constant numeric columns (median-imputed for auditing)
    numeric_df = X_df.apply(pd.to_numeric, errors="coerce")
    arr = numeric_df.to_numpy(dtype=float)
    if arr.shape[1] > 0:
        for col_idx in range(arr.shape[1]):
            col_vals = arr[:, col_idx]
            finite_mask = np.isfinite(col_vals)
            if not finite_mask.any():
                arr[:, col_idx] = 0.0
            elif not finite_mask.all():
                arr[~finite_mask, col_idx] = float(np.median(col_vals[finite_mask]))
        stds = np.std(arr, axis=0)
        keep_cols = np.flatnonzero(np.isfinite(stds) & (stds > 1e-12))
    else:
        keep_cols = np.array([], dtype=int)

    if len(keep_cols) > 0:
        valid_arr = arr[:, keep_cols]
        valid_means = np.mean(valid_arr, axis=0)
        valid_stds = stds[keep_cols]
        zscore_mask = (np.abs(valid_means) < 1e-3) & (np.abs(valid_stds - 1.0) < 1e-3)
        upstream_global_zscore_fraction = float(np.mean(zscore_mask))
        exact_zero_counts = np.sum(np.abs(valid_arr) < 1e-12, axis=0)
        upstream_exact_zero_imputed_cols = int(
            np.sum(zscore_mask & (exact_zero_counts >= 2))
        )
    else:
        upstream_global_zscore_fraction = 0.0
        upstream_exact_zero_imputed_cols = 0

    detected_diagnostics_columns = [
        str(col)
        for col in X_df.columns
        if str(col).strip().lower().startswith("diagnostics_")
    ]

    collinearity_sampled = False
    pairs_90 = 0
    pairs_95 = 0
    redundant_fraction_90 = 0.0
    if len(keep_cols) >= 2:
        if len(keep_cols) > 2500:
            collinearity_sampled = True
            variances = np.var(arr[:, keep_cols], axis=0)
            top_order = np.argsort(-variances, kind="mergesort")[:2500]
            keep_cols = keep_cols[top_order]
        with np.errstate(divide="ignore", invalid="ignore"):
            corr = np.abs(np.corrcoef(arr[:, keep_cols], rowvar=False))
        corr = np.where(np.isfinite(corr), corr, 0.0)
        iu = np.triu_indices(corr.shape[0], k=1)
        tri = corr[iu]
        pairs_90 = int(np.sum(tri > corr_threshold_90))
        pairs_95 = int(np.sum(tri > corr_threshold_95))
        np.fill_diagonal(corr, 0.0)
        n_redundant = int(np.sum(np.any(corr > corr_threshold_90, axis=1)))
        redundant_fraction_90 = float(n_redundant / max(1, corr.shape[0]))

    return {
        "n_samples": n_samples,
        "n_unique_subjects": n_unique_subjects,
        "n_features": n_features,
        "p_over_n": p_over_n,
        "n_positives": n_positives,
        "n_negatives": n_negatives,
        "n_minority": n_minority,
        "prevalence_class_1": prevalence_class_1,
        "minority_prevalence": minority_prevalence,
        "positive_is_minority": positive_is_minority,
        "imbalance_ratio": imbalance_ratio,
        "expected_inner_train_n": expected_inner_train_n,
        "expected_inner_train_n_minority": expected_inner_train_n_minority,
        "epv_by_k": epv_by_k,
        "k_exceeding_inner_n": k_exceeding_inner_n,
        "low_epv_k_values": low_epv_k_values,
        "riley_min_n_5_predictors": riley_min_n,
        "riley_min_n_by_k": riley_min_n_by_k,
        "adasyn_inner_minority_risk_flagged": bool(expected_inner_train_n_minority < 6.0),
        "collinearity_sampled": collinearity_sampled,
        "collinearity_pairs_gt_90": pairs_90,
        "collinearity_pairs_gt_95": pairs_95,
        "collinearity_redundant_feature_fraction_90": redundant_fraction_90,
        "detected_volume_columns": detect_volume_columns(X_df.columns),
        "detected_diagnostics_columns": detected_diagnostics_columns,
        "upstream_global_zscore_fraction": upstream_global_zscore_fraction,
        "upstream_exact_zero_imputed_cols": upstream_exact_zero_imputed_cols,
        "e2_rus_inner_n_fit_floor": e2_rus_inner_n_fit_floor,
        "e2_rus_inner_rank_deficient_k_values": e2_rus_inner_rank_deficient_k_values,
    }


def evaluate_volume_baseline_and_confounding(
    X: pd.DataFrame,
    y: np.ndarray,
    outer_splits: Sequence[Tuple[int, int, np.ndarray, np.ndarray]],
    *,
    volume_columns: Optional[Sequence[str]] = None,
    selected_indices: Optional[Sequence[int]] = None,
) -> Dict[str, Any]:
    """Evaluate single-volume ROI baseline (Welch safeguard) and Spearman volume correlations."""
    X_df = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
    y_arr = np.asarray(y, dtype=int)
    vol_cols = (
        [str(col) for col in volume_columns if str(col) in X_df.columns]
        if volume_columns is not None
        else detect_volume_columns(X_df.columns)
    )
    if not vol_cols:
        return {
            "status": "NO_VOLUME_COLUMN_DETECTED",
            "volume_columns": [],
            "primary_volume_column": None,
            "volume_baseline_auprc": None,
            "volume_baseline_rocauc": None,
            "max_abs_spearman_all_features": None,
            "max_abs_spearman_selected": None,
            "n_features_corr_ge_070": 0,
            "top_volume_correlated_features": [],
        }

    primary_col = vol_cols[0]
    vol_series = pd.to_numeric(X_df[primary_col], errors="coerce").to_numpy(dtype=float)

    repeat_aps: Dict[int, List[float]] = {}
    repeat_ap_w: Dict[int, List[int]] = {}
    repeat_aucs: Dict[int, List[float]] = {}
    repeat_auc_w: Dict[int, List[int]] = {}
    for repeat, _fold, train_idx, test_idx in outer_splits:
        tr_idx = np.asarray(train_idx, dtype=int)
        te_idx = np.asarray(test_idx, dtype=int)
        if set(np.unique(y_arr[tr_idx])) != {0, 1} or set(np.unique(y_arr[te_idx])) != {0, 1}:
            continue
        v_tr = vol_series[tr_idx].reshape(-1, 1)
        v_te = vol_series[te_idx].reshape(-1, 1)
        if not np.isfinite(v_tr).any():
            continue
        imputer = SimpleImputer(strategy="median")
        scaler = StandardScaler()
        v_tr_imp = imputer.fit_transform(v_tr)
        v_te_imp = imputer.transform(v_te)
        v_tr_scaled = scaler.fit_transform(v_tr_imp)
        v_te_scaled = scaler.transform(v_te_imp)
        if float(np.std(v_tr_scaled)) <= 1e-12:
            scores = np.zeros(len(te_idx), dtype=float)
        else:
            clf = LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000)
            clf.fit(v_tr_scaled, y_arr[tr_idx])
            scores = np.asarray(clf.decision_function(v_te_scaled), dtype=float)
        n_pos = int(np.sum(y_arr[te_idx] == 1))
        n_neg = int(np.sum(y_arr[te_idx] == 0))
        repeat_aps.setdefault(int(repeat), []).append(
            float(average_precision_score(y_arr[te_idx], scores))
        )
        repeat_ap_w.setdefault(int(repeat), []).append(n_pos)
        repeat_aucs.setdefault(int(repeat), []).append(
            float(roc_auc_score(y_arr[te_idx], scores))
        )
        repeat_auc_w.setdefault(int(repeat), []).append(n_pos * n_neg)

    rep_ap_means = [
        float(np.average(repeat_aps[r], weights=repeat_ap_w[r]))
        for r in sorted(repeat_aps)
        if repeat_aps[r]
    ]
    rep_auc_means = [
        float(np.average(repeat_aucs[r], weights=repeat_auc_w[r]))
        for r in sorted(repeat_aucs)
        if repeat_aucs[r]
    ]
    vol_auprc = _finite_or_none(float(np.mean(rep_ap_means))) if rep_ap_means else None
    vol_rocauc = _finite_or_none(float(np.mean(rep_auc_means))) if rep_auc_means else None

    # Spearman correlations against all other numeric features
    corrs_all: List[Tuple[str, float]] = []
    corr_by_idx: Dict[int, float] = {}
    for col_idx, col_name in enumerate(X_df.columns):
        col_str = str(col_name)
        other_vals = pd.to_numeric(X_df.iloc[:, col_idx], errors="coerce").to_numpy(dtype=float)
        valid = np.isfinite(vol_series) & np.isfinite(other_vals)
        if int(np.sum(valid)) < 3:
            continue
        if np.std(vol_series[valid]) <= 1e-12 or np.std(other_vals[valid]) <= 1e-12:
            continue
        with np.errstate(divide="ignore", invalid="ignore"):
            rho, _ = spearmanr(vol_series[valid], other_vals[valid])
        if np.isfinite(rho):
            abs_rho = float(abs(rho))
            corr_by_idx[col_idx] = abs_rho
            if col_str != primary_col:
                corrs_all.append((col_str, abs_rho))

    corrs_all.sort(key=lambda item: (-item[1], item[0]))
    max_all = float(corrs_all[0][1]) if corrs_all else None
    n_ge_070 = int(sum(1 for _, val in corrs_all if val >= 0.70))

    max_selected: Optional[float] = None
    if selected_indices is not None:
        sel_vals = [
            corr_by_idx[int(idx)]
            for idx in selected_indices
            if int(idx) in corr_by_idx
        ]
        if sel_vals:
            max_selected = float(max(sel_vals))

    return {
        "status": "EVALUATED",
        "volume_columns": vol_cols,
        "primary_volume_column": primary_col,
        "volume_baseline_auprc": vol_auprc,
        "volume_baseline_rocauc": vol_rocauc,
        "max_abs_spearman_all_features": max_all,
        "max_abs_spearman_selected": max_selected,
        "n_features_corr_ge_070": n_ge_070,
        "top_volume_correlated_features": [
            {"feature": name, "abs_spearman": round(val, 6)}
            for name, val in corrs_all[:5]
        ],
    }


def _default_audit_grid(classifier: str) -> Dict[str, list]:
    clf_up = str(classifier).strip().upper()
    if clf_up in {"LR", "LOGISTIC_REGRESSION", "LOGISTICREGRESSION"}:
        return {"C": [0.1, 1.0]}
    if clf_up in {"RF", "RANDOM_FOREST", "RANDOMFOREST"}:
        return {"n_estimators": [50], "max_depth": [3], "min_samples_leaf": [3]}
    if clf_up in {"SVM", "SVC", "SUPPORT_VECTOR_MACHINE"}:
        return {"C": [0.1, 1.0], "gamma": ["scale"]}
    if clf_up in {"XGB", "XGBOOST"}:
        return {"max_depth": [3], "learning_rate": [0.1]}
    if clf_up in {"DUMMY", "PRIOR", "DUMMY_PRIOR"}:
        return {"strategy": ["prior"]}
    raise ValueError(f"Clasificador no soportado en auditoría de permutación: {classifier}")


def run_label_permutation_audit(
    X: pd.DataFrame,
    y: np.ndarray,
    *,
    groups: Optional[np.ndarray] = None,
    routes: Sequence[str] = ("E1", "E2"),
    selector: str = "ANOVA",
    k: int = 8,
    sampler: str = "SMOTE",
    classifier: str = "LR",
    param_grid: Optional[Dict[str, list]] = None,
    outer_splits: int = 5,
    inner_splits: int = 3,
    n_permutations: int = 50,
    seed: int = 42,
    allow_explicit_ros: bool = False,
    route_for_primary: Optional[str] = None,
) -> Dict[str, Any]:
    """Run full-pipeline label permutation test (RAD-DIM-06) with optional patient-group shuffling."""
    from ..loaders import DatasetLoader
    from ..training import RouteAwareNestedEstimator, build_inner_splits
    from .metrics import ConcatenatedOOFAggregator, compute_fold_aware_ranking_metrics

    if isinstance(n_permutations, bool) or not isinstance(n_permutations, int) or n_permutations < 2:
        raise ValueError("n_permutations debe ser un entero >= 2.")
    X_df = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
    y_arr = np.asarray(y, dtype=int)
    if y_arr.ndim != 1 or len(y_arr) != len(X_df) or set(np.unique(y_arr)) != {0, 1}:
        raise ValueError("X e y deben estar alineados con etiquetas binarias {0, 1}.")
    groups_arr: Optional[np.ndarray] = None
    if groups is not None:
        groups_arr = np.asarray(groups, dtype=str)
        if groups_arr.ndim != 1 or len(groups_arr) != len(y_arr):
            raise ValueError("groups debe ser 1D de igual longitud que y.")
    norm_routes = tuple(str(r).strip().upper() for r in routes)
    if not norm_routes:
        raise ValueError("routes no puede estar vacío.")
    primary_route = (
        str(route_for_primary).strip().upper()
        if route_for_primary is not None
        else ("E1" if "E1" in norm_routes else norm_routes[0])
    )
    if primary_route not in norm_routes:
        raise ValueError(f"route_for_primary={primary_route!r} no pertenece a routes={norm_routes}.")

    grid = dict(param_grid) if param_grid is not None else _default_audit_grid(classifier)
    sample_ids = np.array([f"S_{i:05d}" for i in range(len(y_arr))], dtype=str)
    has_e1_e2 = {"E1", "E2"}.issubset(norm_routes)

    def _evaluate_labels(y_vec: np.ndarray, eval_seed: int) -> Dict[str, Optional[float]]:
        outer = list(
            DatasetLoader.get_outer_cv_splits(
                X_df,
                y_vec,
                groups=groups_arr,
                n_splits=outer_splits,
                n_repeats=1,
                random_state=eval_seed,
                dataset_id="perm_audit",
            )
        )
        if has_e1_e2:
            agg = ConcatenatedOOFAggregator(
                n_repeats=1, n_samples=len(y_vec), routes=norm_routes
            )
            for _rep, fold_idx, tr_idx, te_idx in outer:
                inner = build_inner_splits(
                    y_vec[tr_idx],
                    groups_arr[tr_idx] if groups_arr is not None else None,
                    n_splits=inner_splits,
                    random_state=eval_seed,
                    dataset_id="perm_audit",
                    repeat=0,
                    outer_fold=fold_idx,
                )
                for route in norm_routes:
                    r_sampler = "NONE" if route.startswith("R0_") else sampler
                    est = RouteAwareNestedEstimator(
                        route=route,
                        selector=selector,
                        k=k,
                        sampler=r_sampler,
                        classifier=classifier,
                        random_state=eval_seed,
                        param_grid=grid,
                        allow_explicit_ros=allow_explicit_ros,
                        dataset_id="perm_audit",
                        repeat_idx=0,
                        outer_fold_idx=fold_idx,
                        cache_inner_fold_prep=True,
                    ).fit(
                        X_df.iloc[tr_idx],
                        y_vec[tr_idx],
                        groups_arr[tr_idx] if groups_arr is not None else None,
                        inner,
                        sample_ids[tr_idx],
                    )
                    scores = est.predict_scores(X_df.iloc[te_idx])
                    agg.add_fold_prediction(
                        route=route,
                        repeat_idx=0,
                        test_indices=te_idx,
                        y_true_fold=y_vec[te_idx],
                        raw_scores_fold=scores,
                        sample_ids_fold=sample_ids[te_idx],
                        outer_fold=fold_idx,
                    )
            paired = agg.compute_paired_deltas()
            return {
                "rocauc": float(paired["route_metrics"][primary_route]["rocauc_precal"]),
                "auprc": float(paired["route_metrics"][primary_route]["auprc_precal"]),
                "delta_auprc": float(paired["Delta_AUPRC"]),
            }

        y_parts: List[np.ndarray] = []
        score_parts: List[np.ndarray] = []
        fold_parts: List[np.ndarray] = []
        for _rep, fold_idx, tr_idx, te_idx in outer:
            inner = build_inner_splits(
                y_vec[tr_idx],
                groups_arr[tr_idx] if groups_arr is not None else None,
                n_splits=inner_splits,
                random_state=eval_seed,
                dataset_id="perm_audit",
                repeat=0,
                outer_fold=fold_idx,
            )
            r_sampler = "NONE" if primary_route.startswith("R0_") else sampler
            est = RouteAwareNestedEstimator(
                route=primary_route,
                selector=selector,
                k=k,
                sampler=r_sampler,
                classifier=classifier,
                random_state=eval_seed,
                param_grid=grid,
                allow_explicit_ros=allow_explicit_ros,
                dataset_id="perm_audit",
                repeat_idx=0,
                outer_fold_idx=fold_idx,
                cache_inner_fold_prep=True,
            ).fit(
                X_df.iloc[tr_idx],
                y_vec[tr_idx],
                groups_arr[tr_idx] if groups_arr is not None else None,
                inner,
                sample_ids[tr_idx],
            )
            y_parts.append(y_vec[te_idx])
            score_parts.append(est.predict_scores(X_df.iloc[te_idx]))
            fold_parts.append(np.full(len(te_idx), fold_idx, dtype=int))
        rank_m = compute_fold_aware_ranking_metrics(
            np.concatenate(y_parts),
            np.concatenate(score_parts),
            np.concatenate(fold_parts),
        )
        return {
            "rocauc": float(rank_m["rocauc_precal"]),
            "auprc": float(rank_m["auprc_precal"]),
            "delta_auprc": None,
        }

    observed = _evaluate_labels(y_arr, seed)

    pure_groups = False
    unique_groups: Optional[np.ndarray] = None
    group_inv: Optional[np.ndarray] = None
    group_labels: Optional[np.ndarray] = None
    if groups_arr is not None:
        unique_groups, group_inv = np.unique(groups_arr, return_inverse=True)
        clusters = [np.flatnonzero(group_inv == g) for g in range(len(unique_groups))]
        pure_groups = all(len(np.unique(y_arr[idx])) == 1 for idx in clusters)
        if pure_groups:
            group_labels = np.array([int(y_arr[idx[0]]) for idx in clusters], dtype=int)

    rng = np.random.default_rng(seed)
    null_rocaucs: List[float] = []
    null_auprcs: List[float] = []
    null_deltas: List[float] = []
    attempts = 0
    max_attempts = n_permutations * 5
    while len(null_rocaucs) < n_permutations and attempts < max_attempts:
        attempts += 1
        if pure_groups and group_labels is not None and group_inv is not None:
            perm_g = rng.permutation(group_labels)
            y_perm = perm_g[group_inv]
        else:
            y_perm = rng.permutation(y_arr)
        try:
            res = _evaluate_labels(y_perm, seed + attempts)
        except Exception:
            continue
        null_rocaucs.append(float(res["rocauc"]))  # type: ignore[arg-type]
        null_auprcs.append(float(res["auprc"]))  # type: ignore[arg-type]
        if res["delta_auprc"] is not None:
            null_deltas.append(float(res["delta_auprc"]))

    if len(null_rocaucs) < n_permutations:
        raise RuntimeError(
            f"La prueba de permutación solo completó {len(null_rocaucs)}/{n_permutations} réplicas válidas."
        )

    obs_roc = float(observed["rocauc"])  # type: ignore[arg-type]
    obs_ap = float(observed["auprc"])  # type: ignore[arg-type]
    obs_delta = observed["delta_auprc"]
    null_roc_arr = np.asarray(null_rocaucs, dtype=float)
    null_ap_arr = np.asarray(null_auprcs, dtype=float)
    p_roc = float((1.0 + np.sum(null_roc_arr >= obs_roc)) / (len(null_roc_arr) + 1.0))
    p_ap = float((1.0 + np.sum(null_ap_arr >= obs_ap)) / (len(null_ap_arr) + 1.0))
    p_delta: Optional[float] = None
    null_delta_mean: Optional[float] = None
    null_delta_std: Optional[float] = None
    if obs_delta is not None and null_deltas:
        null_d_arr = np.asarray(null_deltas, dtype=float)
        null_delta_mean = float(np.mean(null_d_arr))
        null_delta_std = float(np.std(null_d_arr, ddof=1))
        p_delta = float(
            min(1.0, (1.0 + np.sum(np.abs(null_d_arr) >= abs(float(obs_delta)))) / (len(null_d_arr) + 1.0))
        )

    null_roc_mean = float(np.mean(null_roc_arr))
    return {
        "primary_route": primary_route,
        "routes": list(norm_routes),
        "n_permutations": int(len(null_roc_arr)),
        "permutation_scope": "PATIENT_GROUP" if pure_groups else "SAMPLE",
        "observed_rocauc": obs_roc,
        "observed_auprc": obs_ap,
        "observed_delta_auprc": float(obs_delta) if obs_delta is not None else None,
        "null_rocauc_mean": null_roc_mean,
        "null_rocauc_std": float(np.std(null_roc_arr, ddof=1)),
        "null_auprc_mean": float(np.mean(null_ap_arr)),
        "null_auprc_std": float(np.std(null_ap_arr, ddof=1)),
        "null_delta_auprc_mean": null_delta_mean,
        "null_delta_auprc_std": null_delta_std,
        "p_value_rocauc": p_roc,
        "p_value_auprc": p_ap,
        "p_value_delta_two_sided": p_delta,
        "leakage_warning": bool(null_roc_mean > 0.55),
    }


def evaluate_calibration_cost_summary(
    y_true: Sequence[int],
    route_predictions: Dict[str, Sequence[float]],
    *,
    folds: Optional[Sequence[int]] = None,
    groups: Optional[Sequence[Any]] = None,
    pi_train_by_route: Optional[Dict[str, float]] = None,
    baseline_route: Optional[str] = "R0_NONE",
    n_bins: int = 5,
    random_state: int = 42,
) -> Dict[str, Any]:
    """Quantify Brier, BSS, CITL, slope, ECE(q) across routes before and after recalibration."""
    from sklearn.metrics import brier_score_loss
    from ..calibration.calibrators import _PlattSigmoidMapping, apply_prior_shift_calibration
    from ..loaders import DatasetLoader
    from .metrics import (
        compute_brier_skill_score,
        compute_calibration_intercept_and_slope,
        compute_expected_calibration_error,
    )

    y_arr = np.asarray(y_true, dtype=int)
    if y_arr.ndim != 1 or len(y_arr) == 0 or set(np.unique(y_arr)) != {0, 1}:
        raise ValueError("y_true debe ser un vector 1D binario con ambas clases presentes.")
    if not route_predictions:
        raise ValueError("route_predictions no puede estar vacío.")
    if int(n_bins) < 2:
        raise ValueError("n_bins debe ser al menos 2.")

    n_samples = len(y_arr)
    groups_arr: Optional[np.ndarray] = None
    if groups is not None:
        raw_groups = np.asarray(groups, dtype=str)
        if raw_groups.ndim != 1 or len(raw_groups) != n_samples:
            raise ValueError("groups debe ser un vector 1D de igual longitud que y_true.")
        groups_arr = np.asarray([val.strip() for val in raw_groups], dtype=str)
        if any(not val for val in groups_arr):
            raise ValueError("groups no admite identificadores vacíos.")
    min_class = min(int(np.sum(y_arr == 1)), int(np.sum(y_arr == 0)))
    if folds is not None:
        fold_arr = np.asarray(folds, dtype=int)
        if fold_arr.ndim != 1 or len(fold_arr) != n_samples:
            raise ValueError("folds debe tener la misma longitud que y_true.")
        uniq_folds = np.unique(fold_arr)
        if len(uniq_folds) < 2:
            raise ValueError("folds debe contener al menos 2 particiones distintas.")
        for f_id in uniq_folds:
            if set(np.unique(y_arr[fold_arr != f_id])) != {0, 1}:
                raise ValueError("Cada conjunto de ajuste OOF (fold != f) debe incluir ambas clases.")
    else:
        if min_class < 2:
            raise ValueError("Se requieren al menos 2 muestras por clase para calibración OOF.")
        n_splits = min(3, min_class)
        outer = DatasetLoader.get_outer_cv_splits(
            pd.DataFrame(np.zeros((n_samples, 1), dtype=float), columns=["_dummy"]),
            y_arr,
            groups=groups_arr,
            n_splits=n_splits,
            n_repeats=1,
            random_state=int(random_state),
            dataset_id="cal_cost",
        )
        fold_arr = np.empty(n_samples, dtype=int)
        for _rep, f_id, _tr_idx, te_idx in outer:
            fold_arr[te_idx] = int(f_id)
        uniq_folds = np.unique(fold_arr)

    def _summarize(probs: np.ndarray) -> Dict[str, Optional[float]]:
        citl, slope = compute_calibration_intercept_and_slope(y_arr, probs)
        ece_q = compute_expected_calibration_error(
            y_arr, probs, n_bins=min(int(n_bins), n_samples), strategy="quantile"
        )
        return {
            "rocauc": _finite_or_none(float(roc_auc_score(y_arr, probs))),
            "auprc": _finite_or_none(float(average_precision_score(y_arr, probs))),
            "brier": _finite_or_none(float(brier_score_loss(y_arr, probs))),
            "bss": _finite_or_none(float(compute_brier_skill_score(y_arr, probs))),
            "citl": _finite_or_none(float(citl)),
            "cal_slope": _finite_or_none(float(slope)),
            "ece_quantile": _finite_or_none(float(ece_q)),
        }

    route_summaries: Dict[str, Dict[str, Any]] = {}
    for route_name, raw_seq in route_predictions.items():
        probs = np.asarray(raw_seq, dtype=float)
        if probs.ndim != 1 or len(probs) != n_samples or not np.all(np.isfinite(probs)):
            raise ValueError(f"Predicciones inválidas para ruta '{route_name}'.")
        if np.any((probs < 0.0) | (probs > 1.0)):
            raise ValueError(f"Las probabilidades de la ruta '{route_name}' deben estar en [0, 1].")

        raw_m = _summarize(probs)
        oof_platt = np.empty(n_samples, dtype=float)
        for f_id in uniq_folds:
            tr_mask = fold_arr != f_id
            te_mask = fold_arr == f_id
            platt_map = _PlattSigmoidMapping.fit(
                probs[tr_mask], y_arr[tr_mask], input_is_probability=True
            )
            oof_platt[te_mask] = platt_map.predict(probs[te_mask])
        platt_m = _summarize(oof_platt)

        prior_shift_m: Optional[Dict[str, Optional[float]]] = None
        if pi_train_by_route is not None and route_name in pi_train_by_route:
            pi_tr_val = pi_train_by_route[route_name]
            if pi_tr_val is not None:
                oof_ps = np.empty(n_samples, dtype=float)
                for f_id in uniq_folds:
                    tr_mask = fold_arr != f_id
                    te_mask = fold_arr == f_id
                    pi_real_f = float(np.mean(y_arr[tr_mask] == 1))
                    oof_ps[te_mask] = apply_prior_shift_calibration(
                        probs[te_mask], float(pi_tr_val), pi_real_f
                    )
                prior_shift_m = _summarize(oof_ps)

        gain_platt: Optional[float] = None
        if platt_m["bss"] is not None and raw_m["bss"] is not None:
            gain_platt = float(platt_m["bss"] - raw_m["bss"])
        gain_ps: Optional[float] = None
        if prior_shift_m is not None and prior_shift_m["bss"] is not None and raw_m["bss"] is not None:
            gain_ps = float(prior_shift_m["bss"] - raw_m["bss"])

        route_summaries[str(route_name)] = {
            "raw": raw_m,
            "prior_shift": prior_shift_m,
            "platt": platt_m,
            "recalibration_gain_bss_platt": gain_platt,
            "recalibration_gain_bss_prior_shift": gain_ps,
        }

    has_baseline = baseline_route is not None and baseline_route in route_summaries
    if has_baseline and baseline_route is not None:
        base_raw = route_summaries[baseline_route]["raw"]
        for route_entry in route_summaries.values():
            raw_m = route_entry["raw"]
            route_entry["delta_brier_vs_baseline"] = (
                float(raw_m["brier"] - base_raw["brier"])
                if raw_m["brier"] is not None and base_raw["brier"] is not None
                else None
            )
            route_entry["delta_bss_vs_baseline"] = (
                float(raw_m["bss"] - base_raw["bss"])
                if raw_m["bss"] is not None and base_raw["bss"] is not None
                else None
            )
            route_entry["delta_abs_citl_vs_baseline"] = (
                float(abs(raw_m["citl"]) - abs(base_raw["citl"]))
                if raw_m["citl"] is not None and base_raw["citl"] is not None
                else None
            )

    return {
        "n_samples": int(n_samples),
        "prevalence": float(np.mean(y_arr == 1)),
        "baseline_route": baseline_route if has_baseline else None,
        "routes": route_summaries,
    }
