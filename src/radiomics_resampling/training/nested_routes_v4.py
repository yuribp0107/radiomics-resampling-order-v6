"""Nested route training (v4, calibration-free) with strict group, preprocessing, seeding, stability, and timing isolation."""

from __future__ import annotations

import hashlib
import inspect
import json
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import ParameterGrid, StratifiedGroupKFold, StratifiedKFold

from ..loaders.dataset_loader import _permute_group_ids, _stratified_group_kfold_indices
from ..models import ClassifierFactory
from ..preprocessing import FeatureSelector, RadiomicsPreprocessor
from ..samplers import ResamplingEngine

STAGE_INNER_SPLIT: int = 0
STAGE_INNER_FIT: int = 1
STAGE_OUTER_REFIT: int = 2

_TIE_ATOL: float = 1e-12

__all__ = [
    "STAGE_INNER_FIT",
    "STAGE_INNER_SPLIT",
    "STAGE_OUTER_REFIT",
    "InvalidNestedCVError",
    "RouteAwareNestedEstimator",
    "build_inner_splits",
    "derive_hierarchical_seed",
    "resolve_global_selected_indices",
]


class InvalidNestedCVError(RuntimeError):
    """Raised when a valid nested split or complete candidate evaluation is impossible."""


def _validate_int_param(value: Any, name: str, *, min_value: Optional[int] = None) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} debe ser un entero válido.")
    parsed = int(value)
    if min_value is not None and parsed < min_value:
        raise ValueError(f"{name} debe ser un entero >= {min_value}.")
    return parsed


def _validate_non_missing_ids(
    values: Sequence[Any],
    name: str,
    expected_len: int,
    *,
    require_unique: bool = False,
) -> np.ndarray:
    """Validate 1D scalar identifiers without None/NaN/pd.NA or blank strings."""
    arr = np.asarray(values, dtype=object)
    if arr.ndim != 1 or len(arr) != expected_len:
        raise InvalidNestedCVError(f"{name} debe corresponder uno a uno con las etiquetas.")
    cleaned: List[str] = []
    for raw in arr:
        if isinstance(raw, (list, tuple, dict, set, np.ndarray, pd.Series, pd.Index)):
            raise InvalidNestedCVError(f"{name} contiene elementos no escalares inválidos.")
        na_flag = pd.isna(raw)
        if not isinstance(na_flag, (bool, np.bool_)):
            raise InvalidNestedCVError(f"{name} contiene elementos no escalares inválidos.")
        if raw is None or bool(na_flag):
            raise InvalidNestedCVError(
                f"{name} no admite valores ausentes (None/NaN/pd.NA) ni vacíos."
            )
        text = str(raw).strip()
        if not text:
            raise InvalidNestedCVError(
                f"{name} no admite valores ausentes (None/NaN/pd.NA) ni vacíos."
            )
        cleaned.append(text)
    result = np.asarray(cleaned, dtype=str)
    if require_unique and len(np.unique(result)) != len(result):
        raise InvalidNestedCVError(
            f"{name} debe contener identificadores únicos y completos."
        )
    return result


def _validate_binary(y: np.ndarray, context: str) -> None:
    if y.ndim != 1 or len(y) == 0:
        raise InvalidNestedCVError(f"{context} requiere etiquetas binarias 0/1 y ambas clases.")
    if y.dtype == object:
        for value in y:
            if isinstance(
                value, (list, tuple, dict, set, np.ndarray, pd.Series, pd.Index)
            ):
                raise InvalidNestedCVError(
                    f"{context} requiere etiquetas binarias 0/1 sin elementos no escalares."
                )
            na_flag = pd.isna(value)
            if not isinstance(na_flag, (bool, np.bool_)):
                raise InvalidNestedCVError(
                    f"{context} requiere etiquetas binarias 0/1 sin elementos no escalares."
                )
            if value is None or bool(na_flag):
                raise InvalidNestedCVError(
                    f"{context} requiere etiquetas binarias 0/1 sin valores ausentes."
                )
    elif np.issubdtype(y.dtype, np.floating) and np.isnan(y).any():
        raise InvalidNestedCVError(
            f"{context} requiere etiquetas binarias 0/1 sin valores NaN."
        )
    try:
        unique_vals = np.unique(y)
    except TypeError as exc:
        raise InvalidNestedCVError(
            f"{context} requiere etiquetas binarias 0/1 comparables."
        ) from exc
    if set(unique_vals) != {0, 1}:
        raise InvalidNestedCVError(f"{context} requiere etiquetas binarias 0/1 y ambas clases.")


def _seed_entropy_words(
    master_seed: int,
    *,
    dataset_id: str = "",
    repeat: int = 0,
    outer_fold: int = 0,
    stage: int = 0,
    inner_fold: int = 0,
) -> List[int]:
    # Intentionally excludes `route` so R0_NONE, R0_CW, and E1 share Common Random Numbers (CRN).
    payload = [
        _validate_int_param(master_seed, "master_seed"),
        str(dataset_id or "").strip(),
        _validate_int_param(repeat, "repeat"),
        _validate_int_param(outer_fold, "outer_fold"),
        _validate_int_param(stage, "stage"),
        _validate_int_param(inner_fold, "inner_fold"),
    ]
    digest = hashlib.sha256(
        json.dumps(payload, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    ).digest()
    return [int.from_bytes(digest[i : i + 4], "big") for i in range(0, 32, 4)]


def derive_hierarchical_seed(
    master_seed: int,
    *,
    dataset_id: str = "",
    repeat: int = 0,
    outer_fold: int = 0,
    stage: int = 0,
    inner_fold: int = 0,
) -> int:
    """Derive a deterministic non-negative uint32 seed isolated by dataset, repeat, fold, and stage."""
    words = _seed_entropy_words(
        master_seed,
        dataset_id=dataset_id,
        repeat=repeat,
        outer_fold=outer_fold,
        stage=stage,
        inner_fold=inner_fold,
    )
    return int(np.random.SeedSequence(words).generate_state(1, dtype=np.uint32)[0])


def _derive_component_seeds(
    master_seed: int,
    stage: int,
    fold: int,
    *,
    dataset_id: str = "",
    repeat_idx: int = 0,
    outer_fold_idx: int = 0,
) -> Tuple[int, int, int]:
    """Derive collision-free uint32 seeds for selector, sampler, and classifier from full 256-bit entropy."""
    words = _seed_entropy_words(
        master_seed,
        dataset_id=dataset_id,
        repeat=repeat_idx,
        outer_fold=outer_fold_idx,
        stage=stage,
        inner_fold=fold,
    )
    children = np.random.SeedSequence(words).spawn(3)
    return tuple(int(child.generate_state(1, dtype=np.uint32)[0]) for child in children)  # type: ignore[return-value]


def build_inner_splits(
    y: np.ndarray,
    groups: Optional[np.ndarray],
    n_splits: int,
    random_state: int,
    *,
    dataset_id: str = "",
    repeat: int = 0,
    outer_fold: int = 0,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Create one fail-closed split set reused verbatim across R0_NONE, R0_CW, E1, and E2."""
    y = np.asarray(y)
    _validate_binary(y, "Inner-CV")
    if isinstance(n_splits, bool) or not isinstance(n_splits, (int, np.integer)) or int(n_splits) < 2:
        raise InvalidNestedCVError("Inner-CV requiere al menos dos pliegues.")
    n_splits_int = int(n_splits)
    split_seed = derive_hierarchical_seed(
        random_state,
        dataset_id=dataset_id,
        repeat=repeat,
        outer_fold=outer_fold,
        stage=STAGE_INNER_SPLIT,
        inner_fold=0,
    )
    dummy = np.zeros((len(y), 1), dtype=float)
    validated_groups: Optional[np.ndarray] = None
    if groups is not None:
        validated_groups = _validate_non_missing_ids(
            groups, "groups", len(y), require_unique=False
        )
        if len(np.unique(validated_groups)) < n_splits_int:
            raise InvalidNestedCVError("No hay suficientes grupos únicos para inner-CV.")
        raw_splits = _stratified_group_kfold_indices(
            y, validated_groups, n_splits_int, split_seed
        )
        if raw_splits is None:
            raise InvalidNestedCVError(
                "No se pudo construir una partición agrupada inner-CV válida con ambas clases."
            )
    else:
        counts = np.bincount(y.astype(int), minlength=2)
        if int(np.min(counts)) < n_splits_int:
            raise InvalidNestedCVError("No hay suficientes observaciones por clase para inner-CV.")
        splitter = StratifiedKFold(n_splits=n_splits_int, shuffle=True, random_state=split_seed)
        raw_splits = splitter.split(dummy, y)

    splits: List[Tuple[np.ndarray, np.ndarray]] = []
    for fold, (train_idx, val_idx) in enumerate(raw_splits):
        train_idx = np.asarray(train_idx, dtype=int)
        val_idx = np.asarray(val_idx, dtype=int)
        if np.intersect1d(train_idx, val_idx).size:
            raise InvalidNestedCVError(
                f"Inner train y validation se solapan en inner fold {fold}."
            )
        _validate_binary(y[train_idx], f"Inner train fold {fold}")
        _validate_binary(y[val_idx], f"Inner validation fold {fold}")
        if validated_groups is not None and not set(validated_groups[train_idx]).isdisjoint(
            validated_groups[val_idx]
        ):
            raise InvalidNestedCVError(f"Fuga de grupos detectada en inner fold {fold}.")
        splits.append((train_idx, val_idx))
    coverage = np.concatenate([val for _, val in splits])
    if len(coverage) != len(y) or not np.array_equal(np.sort(coverage), np.arange(len(y))):
        raise InvalidNestedCVError("Inner-CV no cubre cada observación original exactamente una vez.")
    return splits


def _raw_scores(estimator: BaseEstimator, X: np.ndarray) -> np.ndarray:
    if hasattr(estimator, "decision_function"):
        scores = estimator.decision_function(X)
    elif hasattr(estimator, "predict_proba"):
        scores = estimator.predict_proba(X)[:, 1]
    else:
        raise TypeError("El clasificador debe exponer decision_function o predict_proba.")
    scores = np.asarray(scores, dtype=float)
    if scores.ndim != 1 or not np.all(np.isfinite(scores)):
        raise ValueError("El clasificador produjo scores no finitos o no unidimensionales.")
    return scores


def resolve_global_selected_indices(
    preprocessor: RadiomicsPreprocessor,
    selector: FeatureSelector,
) -> List[int]:
    """Map fold-local selected feature indices back into original input feature space."""
    local_indices = np.asarray(selector.get_selected_indices(), dtype=int)
    kept_indices = preprocessor.kept_feature_indices_
    if kept_indices is not None:
        return np.asarray(kept_indices, dtype=int)[local_indices].tolist()
    return local_indices.tolist()


def _compute_inner_stability(
    selected_sets: Sequence[Sequence[int]],
    n_features: int,
) -> Tuple[Optional[float], Optional[float]]:
    """Compute lightweight Nogueira Phi and mean pairwise Jaccard across inner folds."""
    m = len(selected_sets)
    p = int(n_features)
    if m < 2 or p < 2:
        return None, None

    sets: List[set[int]] = []
    Z = np.zeros((m, p), dtype=float)
    for row_idx, indices in enumerate(selected_sets):
        unique_indices = {int(idx) for idx in indices if 0 <= int(idx) < p}
        sets.append(unique_indices)
        if unique_indices:
            Z[row_idx, list(unique_indices)] = 1.0

    jaccard_pairs: List[float] = []
    for i in range(m):
        for j in range(i + 1, m):
            union_sz = len(sets[i] | sets[j])
            jaccard_pairs.append(1.0 if union_sz == 0 else len(sets[i] & sets[j]) / union_sz)
    mean_jaccard = float(np.mean(jaccard_pairs))

    k_mean = float(np.mean(np.sum(Z, axis=1)))
    q = k_mean / float(p)
    d0 = q * (1.0 - q)
    if d0 <= 0.0:
        return None, mean_jaccard

    p_hat = np.mean(Z, axis=0)
    s2 = (float(m) / float(m - 1)) * p_hat * (1.0 - p_hat)
    phi = float(1.0 - float(np.mean(s2)) / d0)
    return phi, mean_jaccard


def _make_resampling_engine(
    sampler_name: str,
    k_neighbors_default: int,
    sampler_seed: int,
    allow_explicit_ros: bool,
    track_memory: bool,
) -> ResamplingEngine:
    """Instantiate ResamplingEngine while forwarding track_memory only when supported."""
    kwargs: Dict[str, Any] = {"allow_explicit_ros": allow_explicit_ros}
    try:
        sig = inspect.signature(ResamplingEngine.__init__)
        params = sig.parameters
        if "track_memory" in params or any(
            param.kind == inspect.Parameter.VAR_KEYWORD for param in params.values()
        ):
            kwargs["track_memory"] = track_memory
    except (TypeError, ValueError):
        pass
    return ResamplingEngine(
        sampler_name,
        k_neighbors_default,
        sampler_seed,
        **kwargs,
    )


def _elapsed_ms(t0_ns: int, t1_ns: int) -> float:
    return float(max(0, t1_ns - t0_ns)) / 1_000_000.0


@dataclass
class _FittedRoute:
    preprocessor: RadiomicsPreprocessor
    selector: FeatureSelector
    classifier: BaseEstimator
    sampler_metrics: Dict[str, Any]
    selected_feature_indices: List[int]
    timing: Dict[str, float]


@dataclass
class _PreparedFoldRoute:
    preprocessor: Optional[RadiomicsPreprocessor]
    selector: Optional[FeatureSelector]
    X_fit: np.ndarray
    y_fit: np.ndarray
    X_val_selected: Optional[np.ndarray]
    classifier_seed: int
    sampler_metrics: Dict[str, Any]
    selected_feature_indices: List[int]
    preprocessor_fit_sample_ids: List[str]
    prep_timing: Dict[str, float]


class RouteAwareNestedEstimator:
    """Tune and fit R0_NONE, R0_CW, E1, or E2 with strict training isolation and no calibration."""

    def __init__(
        self,
        route: str,
        selector: str,
        k: int,
        sampler: str,
        classifier: str,
        random_state: int,
        param_grid: Optional[Dict[str, list]] = None,
        allow_explicit_ros: bool = False,
        constant_feature_policy: str = "DROP_INNER_TRAIN_ONLY",
        near_zero_variance_policy: str = "KEEP",
        near_zero_variance_threshold: float = 1e-8,
        k_neighbors_default: int = 5,
        dataset_id: str = "",
        repeat_idx: int = 0,
        outer_fold_idx: int = 0,
        tie_break_by_roc_auc: bool = True,
        track_memory: bool = False,
        retain_inner_models: bool = False,
        cache_inner_fold_prep: bool = True,
        elasticnet_l1_ratio: float = 0.5,
        mi_n_bins: int = 5,
        mi_miller_madow: bool = True,
    ) -> None:
        route_up = str(route).strip().upper()
        if route_up not in {"R0_NONE", "R0_CW", "E1", "E2"}:
            raise ValueError("route debe ser R0_NONE, R0_CW, E1 o E2.")
        k_int = _validate_int_param(k, "k", min_value=1)
        k_neighbors_int = _validate_int_param(
            k_neighbors_default, "k_neighbors_default", min_value=1
        )
        mi_n_bins_int = _validate_int_param(mi_n_bins, "mi_n_bins", min_value=2)
        if not isinstance(mi_miller_madow, bool):
            raise ValueError("mi_miller_madow debe ser un booleano.")
        random_state_int = _validate_int_param(random_state, "random_state")
        repeat_int = _validate_int_param(repeat_idx, "repeat_idx")
        outer_fold_int = _validate_int_param(outer_fold_idx, "outer_fold_idx")
        if isinstance(near_zero_variance_threshold, bool) or not isinstance(
            near_zero_variance_threshold, (int, float, np.number)
        ):
            raise ValueError("near_zero_variance_threshold debe ser un número finito >= 0.")
        nzv_thr = float(near_zero_variance_threshold)
        if not np.isfinite(nzv_thr) or nzv_thr < 0.0:
            raise ValueError("near_zero_variance_threshold debe ser un número finito >= 0.")
        if isinstance(elasticnet_l1_ratio, bool) or not isinstance(
            elasticnet_l1_ratio, (int, float, np.number)
        ):
            raise ValueError("elasticnet_l1_ratio debe ser un número finito en (0, 1).")
        l1_ratio_val = float(elasticnet_l1_ratio)
        if not np.isfinite(l1_ratio_val) or not (0.0 < l1_ratio_val < 1.0):
            raise ValueError("elasticnet_l1_ratio debe ser un número finito en (0, 1).")

        self.route = route_up
        self.selector_name = str(selector).strip().upper()
        self.k = k_int
        self.sampler_name = str(sampler).strip().upper()
        if self.route in {"R0_NONE", "R0_CW"} and self.sampler_name != "NONE":
            raise ValueError(
                f"{self.route} exige sampler='NONE'; class weighting pertenece a la ruta, "
                "no a un remuestreador."
            )
        if self.route in {"E1", "E2"} and self.sampler_name in {"NONE", "CW", "CLASS_WEIGHT"}:
            raise ValueError(
                f"{self.route} exige un remuestreador real (SMOTE, ADASYN, ROS o RUS); "
                f"no admite sampler='{self.sampler_name}'."
            )
        self.classifier_name = str(classifier).strip().upper()
        self.random_state = random_state_int
        self.param_grid = param_grid
        self.allow_explicit_ros = bool(allow_explicit_ros)
        self.constant_feature_policy = str(constant_feature_policy).strip().upper()
        self.near_zero_variance_policy = str(near_zero_variance_policy).strip().upper()
        self.near_zero_variance_threshold = nzv_thr
        self.k_neighbors_default = k_neighbors_int
        self.dataset_id = str(dataset_id or "").strip()
        self.repeat_idx = repeat_int
        self.outer_fold_idx = outer_fold_int
        self.tie_break_by_roc_auc = bool(tie_break_by_roc_auc)
        self.track_memory = bool(track_memory)
        self.retain_inner_models = bool(retain_inner_models)
        self.cache_inner_fold_prep = bool(cache_inner_fold_prep)
        self.elasticnet_l1_ratio = l1_ratio_val
        self.mi_n_bins = mi_n_bins_int
        self.mi_miller_madow = bool(mi_miller_madow)
        self._reset_fitted_state()

    def _reset_fitted_state(self) -> None:
        """Clear fitted attributes so repeated fit() calls never leak prior audit state."""
        self.best_params_: Dict[str, Any] = {}
        self.best_inner_auprc_: Optional[float] = None
        self.best_inner_roc_auc_: Optional[float] = None
        self.inner_fold_auprcs_: List[float] = []
        self.inner_fold_roc_aucs_: List[float] = []
        self.inner_split_hash_: Optional[str] = None
        self.n_inner_splits_: int = 0
        self.n_features_in_: Optional[int] = None
        self.feature_names_in_: List[str] = []
        self.selected_indices_: List[int] = []
        self.selected_feature_names_: List[str] = []
        self.inner_selected_indices_: List[List[int]] = []
        self.inner_stability_nogueira_: Optional[float] = None
        self.inner_stability_jaccard_: Optional[float] = None
        self.timing_: Dict[str, float] = {}
        self.last_predict_ms_: Optional[float] = None
        self.last_predict_ms_per_sample_: Optional[float] = None
        self.outer_train_auprc_: Optional[float] = None
        self.outer_train_roc_auc_: Optional[float] = None
        self.audit_: List[Dict[str, Any]] = []
        self.search_audit_: List[Dict[str, Any]] = []
        self.best_inner_models_: List[_FittedRoute] = []
        self.fitted_route_: Optional[_FittedRoute] = None

    def _prepare_fold_route(
        self,
        X_train: pd.DataFrame,
        y_train: np.ndarray,
        X_val: Optional[pd.DataFrame],
        *,
        stage: int,
        fold: int,
        source_sample_ids: Sequence[str],
        keep_transformers: bool,
    ) -> _PreparedFoldRoute:
        selector_seed, sampler_seed, classifier_seed = _derive_component_seeds(
            self.random_state,
            stage,
            fold,
            dataset_id=self.dataset_id,
            repeat_idx=self.repeat_idx,
            outer_fold_idx=self.outer_fold_idx,
        )

        prep_t0 = time.perf_counter_ns()
        prep_c0 = time.process_time_ns()
        preprocessor = RadiomicsPreprocessor(
            constant_feature_policy=self.constant_feature_policy,
            near_zero_variance_policy=self.near_zero_variance_policy,
            near_zero_variance_threshold=self.near_zero_variance_threshold,
        )
        X_prepared = preprocessor.fit_transform(
            X_train, y_train, sample_ids=source_sample_ids
        )
        prep_t1 = time.perf_counter_ns()
        prep_c1 = time.process_time_ns()
        preprocess_ms = _elapsed_ms(prep_t0, prep_t1)
        preprocess_cpu_ms = _elapsed_ms(prep_c0, prep_c1)

        selector = FeatureSelector(
            self.selector_name,
            self.k,
            selector_seed,
            l1_ratio=self.elasticnet_l1_ratio,
            mi_n_bins=self.mi_n_bins,
            mi_miller_madow=self.mi_miller_madow,
        )
        if self.route == "E1":
            sampler = _make_resampling_engine(
                self.sampler_name,
                self.k_neighbors_default,
                sampler_seed,
                self.allow_explicit_ros,
                self.track_memory,
            )
            sel_t0 = time.perf_counter_ns()
            sel_c0 = time.process_time_ns()
            X_selected = selector.fit_transform(X_prepared, y_train)
            sel_t1 = time.perf_counter_ns()
            sel_c1 = time.process_time_ns()
            select_ms = _elapsed_ms(sel_t0, sel_t1)
            select_cpu_ms = _elapsed_ms(sel_c0, sel_c1)

            res_t0 = time.perf_counter_ns()
            res_c0 = time.process_time_ns()
            X_fit, y_fit, metrics = sampler.fit_resample(
                X_selected.copy(), y_train, source_sample_ids=source_sample_ids
            )
            res_t1 = time.perf_counter_ns()
            res_c1 = time.process_time_ns()
            resample_ms = _elapsed_ms(res_t0, res_t1)
            resample_cpu_ms = _elapsed_ms(res_c0, res_c1)

            operation_order = ["preprocess", "select", "resample", "fit_classifier"]
            selector_population = "ORIGINAL_INNER_TRAIN"
            selector_fit_n_rows = len(X_prepared)
        elif self.route == "E2":
            sampler = _make_resampling_engine(
                self.sampler_name,
                self.k_neighbors_default,
                sampler_seed,
                self.allow_explicit_ros,
                self.track_memory,
            )
            res_t0 = time.perf_counter_ns()
            res_c0 = time.process_time_ns()
            X_resampled, y_fit, metrics = sampler.fit_resample(
                X_prepared, y_train, source_sample_ids=source_sample_ids
            )
            res_t1 = time.perf_counter_ns()
            res_c1 = time.process_time_ns()
            resample_ms = _elapsed_ms(res_t0, res_t1)
            resample_cpu_ms = _elapsed_ms(res_c0, res_c1)

            sel_t0 = time.perf_counter_ns()
            sel_c0 = time.process_time_ns()
            X_fit = selector.fit_transform(X_resampled, y_fit)
            sel_t1 = time.perf_counter_ns()
            sel_c1 = time.process_time_ns()
            select_ms = _elapsed_ms(sel_t0, sel_t1)
            select_cpu_ms = _elapsed_ms(sel_c0, sel_c1)

            operation_order = ["preprocess", "resample", "select", "fit_classifier"]
            selector_population = "RESAMPLED_FROM_INNER_TRAIN"
            selector_fit_n_rows = len(X_resampled)
        else:
            sel_t0 = time.perf_counter_ns()
            sel_c0 = time.process_time_ns()
            X_fit = selector.fit_transform(X_prepared, y_train)
            sel_t1 = time.perf_counter_ns()
            sel_c1 = time.process_time_ns()
            select_ms = _elapsed_ms(sel_t0, sel_t1)
            select_cpu_ms = _elapsed_ms(sel_c0, sel_c1)
            resample_ms = 0.0
            resample_cpu_ms = 0.0

            y_fit = y_train
            encoded_ids = "\n".join(
                np.asarray(source_sample_ids, dtype=str).tolist()
            ).encode("utf-8")
            metrics = {
                "duration_ms": 0.0,
                "cpu_duration_ms": 0.0,
                "python_alloc_peak_delta_bytes": 0,
                "rss_delta_bytes": 0,
                "memory_measurement": "NO_RESAMPLING",
                "status": "NO_RESAMPLING",
                "n_samples_before": int(len(y_train)),
                "n_samples_after": int(len(y_train)),
                "n_synthetic_samples": 0,
                "n_features_at_resampling": int(X_fit.shape[1]),
                "source_sample_count": int(len(source_sample_ids)),
                "source_sample_ids_sha256": hashlib.sha256(encoded_ids).hexdigest(),
            }
            operation_order = (
                ["preprocess", "select", "fit_unweighted_classifier"]
                if self.route == "R0_NONE"
                else ["preprocess", "select", "fit_class_weighted_classifier"]
            )
            selector_population = "ORIGINAL_INNER_TRAIN"
            selector_fit_n_rows = len(X_prepared)

        X_val_selected: Optional[np.ndarray] = None
        val_transform_ms = 0.0
        val_transform_cpu_ms = 0.0
        if X_val is not None:
            val_t0 = time.perf_counter_ns()
            val_c0 = time.process_time_ns()
            X_val_prepared = preprocessor.transform(X_val)
            X_val_selected = np.asarray(selector.transform(X_val_prepared), dtype=float)
            val_t1 = time.perf_counter_ns()
            val_c1 = time.process_time_ns()
            val_transform_ms = _elapsed_ms(val_t0, val_t1)
            val_transform_cpu_ms = _elapsed_ms(val_c0, val_c1)

        selected_feature_indices = resolve_global_selected_indices(preprocessor, selector)
        fit_ids_list = (
            preprocessor.fit_sample_ids_.tolist()
            if preprocessor.fit_sample_ids_ is not None
            else []
        )
        prep_total_ms = preprocess_ms + select_ms + resample_ms + val_transform_ms
        prep_total_cpu_ms = (
            preprocess_cpu_ms + select_cpu_ms + resample_cpu_ms + val_transform_cpu_ms
        )
        prep_timing = {
            "preprocess_ms": preprocess_ms,
            "preprocess_cpu_ms": preprocess_cpu_ms,
            "select_ms": select_ms,
            "select_cpu_ms": select_cpu_ms,
            "resample_ms": resample_ms,
            "resample_cpu_ms": resample_cpu_ms,
            "val_transform_ms": val_transform_ms,
            "val_transform_cpu_ms": val_transform_cpu_ms,
            "prep_total_ms": prep_total_ms,
            "prep_total_cpu_ms": prep_total_cpu_ms,
        }

        metrics = dict(metrics)
        pi_original_train = float(np.mean(np.asarray(y_train, dtype=int) == 1))
        if self.route in {"E1", "E2"}:
            pi_train_effective = float(np.mean(np.asarray(y_fit, dtype=int) == 1))
        elif self.route == "R0_CW":
            pi_train_effective = 0.5
        else:
            pi_train_effective = pi_original_train
        metrics["pi_original_train"] = pi_original_train
        metrics["pi_train_effective"] = pi_train_effective
        metrics["operation_order"] = operation_order
        metrics["selector_fit_population"] = selector_population
        metrics["selector_fit_n_rows"] = int(selector_fit_n_rows)
        metrics["selector_seed"] = selector_seed
        metrics["sampler_seed"] = sampler_seed
        metrics["classifier_seed"] = classifier_seed
        metrics["seed_stage"] = int(stage)
        metrics["seed_fold"] = int(fold)
        metrics["requested_k"] = int(self.k)
        metrics["effective_k_"] = int(selector.effective_k_ or 0)
        metrics["n_nonzero_candidates_"] = int(selector.n_nonzero_candidates_ or 0)
        metrics["lasso_converged_"] = selector.lasso_converged_
        metrics["lasso_max_n_iter_"] = selector.lasso_max_n_iter_
        metrics["l1_ratio_used_"] = selector.l1_ratio_used_
        metrics["penalized_converged_"] = selector.penalized_converged_
        metrics["penalized_max_n_iter_"] = selector.penalized_max_n_iter_
        metrics["penalized_max_kkt_residual_"] = selector.penalized_max_kkt_residual_
        metrics["duplicate_row_fraction_"] = selector.duplicate_row_fraction_
        metrics["mi_strategy_used_"] = selector.mi_strategy_used_
        metrics["mi_n_bins_used_"] = selector.mi_n_bins_used_
        metrics["mi_miller_madow_used_"] = selector.mi_miller_madow_used_
        metrics["mi_n_eff_"] = selector.mi_n_eff_
        if "structural_zero_resampling" not in metrics:
            metrics["structural_zero_resampling"] = False
        metrics["dropped_constant_indices"] = list(preprocessor.dropped_constant_indices_)
        metrics["dropped_nzv_indices"] = list(preprocessor.dropped_nzv_indices_)
        metrics["selected_feature_indices"] = list(selected_feature_indices)

        return _PreparedFoldRoute(
            preprocessor=preprocessor if keep_transformers else None,
            selector=selector if keep_transformers else None,
            X_fit=np.asarray(X_fit, dtype=float),
            y_fit=np.asarray(y_fit),
            X_val_selected=X_val_selected,
            classifier_seed=classifier_seed,
            sampler_metrics=metrics,
            selected_feature_indices=selected_feature_indices,
            preprocessor_fit_sample_ids=fit_ids_list,
            prep_timing=prep_timing,
        )

    def _fit_classifier_on_prepared(
        self,
        prepared: _PreparedFoldRoute,
        params: Dict[str, Any],
    ) -> Tuple[BaseEstimator, float, float]:
        clf_t0 = time.perf_counter_ns()
        clf_c0 = time.process_time_ns()
        classifier = ClassifierFactory.get_classifier(
            self.classifier_name,
            class_weight_mode=(self.route == "R0_CW"),
            random_state=prepared.classifier_seed,
        )
        classifier.set_params(**params)
        classifier.fit(prepared.X_fit.copy(), prepared.y_fit.copy())
        clf_t1 = time.perf_counter_ns()
        clf_c1 = time.process_time_ns()
        return (
            classifier,
            _elapsed_ms(clf_t0, clf_t1),
            _elapsed_ms(clf_c0, clf_c1),
        )

    def _fit_route(
        self,
        X_train: pd.DataFrame,
        y_train: np.ndarray,
        params: Dict[str, Any],
        stage: int,
        fold: int,
        source_sample_ids: Sequence[str],
    ) -> _FittedRoute:
        route_t0 = time.perf_counter_ns()
        route_c0 = time.process_time_ns()
        prepared = self._prepare_fold_route(
            X_train,
            y_train,
            X_val=None,
            stage=stage,
            fold=fold,
            source_sample_ids=source_sample_ids,
            keep_transformers=True,
        )
        classifier, classifier_fit_ms, classifier_fit_cpu_ms = (
            self._fit_classifier_on_prepared(prepared, params)
        )
        route_t1 = time.perf_counter_ns()
        route_c1 = time.process_time_ns()
        route_total_ms = _elapsed_ms(route_t0, route_t1)
        route_total_cpu_ms = _elapsed_ms(route_c0, route_c1)

        pt = prepared.prep_timing
        timing = {
            "preprocess_ms": pt["preprocess_ms"],
            "preprocess_cpu_ms": pt["preprocess_cpu_ms"],
            "select_ms": pt["select_ms"],
            "select_cpu_ms": pt["select_cpu_ms"],
            "resample_ms": pt["resample_ms"],
            "resample_cpu_ms": pt["resample_cpu_ms"],
            "classifier_fit_ms": classifier_fit_ms,
            "classifier_fit_cpu_ms": classifier_fit_cpu_ms,
            "route_total_ms": route_total_ms,
            "route_total_cpu_ms": route_total_cpu_ms,
        }
        metrics = dict(prepared.sampler_metrics)
        metrics["timing"] = dict(timing)
        metrics.update(timing)
        assert prepared.preprocessor is not None and prepared.selector is not None

        return _FittedRoute(
            preprocessor=prepared.preprocessor,
            selector=prepared.selector,
            classifier=classifier,
            sampler_metrics=metrics,
            selected_feature_indices=list(prepared.selected_feature_indices),
            timing=timing,
        )

    def _transform_and_score(self, fitted: _FittedRoute, X: pd.DataFrame) -> np.ndarray:
        X_prepared = fitted.preprocessor.transform(X)
        X_selected = fitted.selector.transform(X_prepared)
        return _raw_scores(fitted.classifier, X_selected)

    def fit(
        self,
        X_outer_train: pd.DataFrame,
        y_outer_train: np.ndarray,
        groups_outer_train: Optional[np.ndarray],
        inner_splits: Sequence[Tuple[np.ndarray, np.ndarray]],
        sample_ids: Sequence[str],
    ) -> "RouteAwareNestedEstimator":
        """Tune on fixed inner folds using per-fold AUPRC/ROC-AUC, then refit outer train.

        Note: ties on fold-weighted inner AUPRC within ``1e-12`` are broken by
        fold-weighted inner ROC-AUC when ``tie_break_by_roc_auc=True``. If an exact tie
        persists (or ``tie_break_by_roc_auc=False``), the first candidate in
        ``ParameterGrid(self.param_grid)`` is kept; order regularization grids from
        stronger to weaker regularization when parsimony is desired on ties.
        """
        self._reset_fitted_state()
        fit_t0 = time.perf_counter_ns()
        fit_c0 = time.process_time_ns()

        if not isinstance(X_outer_train, pd.DataFrame):
            X_outer_train = pd.DataFrame(X_outer_train)
        if X_outer_train.shape[1] == 0:
            raise InvalidNestedCVError("Outer training debe contener al menos una feature.")
        if X_outer_train.columns.duplicated().any():
            raise InvalidNestedCVError("Outer training contiene columnas duplicadas.")
        feature_names = [str(col) for col in X_outer_train.columns]
        if len(set(feature_names)) != len(feature_names):
            raise InvalidNestedCVError(
                "Outer training contiene nombres de columna ambiguos tras conversión a str."
            )

        y = np.asarray(y_outer_train)
        _validate_binary(y, "Outer training")
        if len(X_outer_train) != len(y):
            raise InvalidNestedCVError(
                "X_outer_train y y_outer_train deben tener exactamente el mismo número de filas."
            )
        ids = _validate_non_missing_ids(
            sample_ids, "sample_ids de outer training", len(y), require_unique=True
        )
        groups_array: Optional[np.ndarray] = None
        if groups_outer_train is not None:
            groups_array = _validate_non_missing_ids(
                groups_outer_train, "groups de outer training", len(y), require_unique=False
            )
        splits = [
            (np.asarray(tr, dtype=int), np.asarray(val, dtype=int)) for tr, val in inner_splits
        ]
        if len(splits) < 2:
            raise InvalidNestedCVError("Se requieren al menos dos inner folds predefinidos.")
        for fold, (train_idx, val_idx) in enumerate(splits):
            if (
                train_idx.ndim != 1
                or val_idx.ndim != 1
                or len(train_idx) == 0
                or len(val_idx) == 0
            ):
                raise InvalidNestedCVError(
                    f"Inner fold {fold} debe tener índices unidimensionales no vacíos."
                )
            if (
                np.any(train_idx < 0)
                or np.any(val_idx < 0)
                or np.any(train_idx >= len(y))
                or np.any(val_idx >= len(y))
            ):
                raise InvalidNestedCVError(f"Inner fold {fold} contiene índices fuera de rango.")
            if len(np.unique(train_idx)) != len(train_idx) or len(np.unique(val_idx)) != len(
                val_idx
            ):
                raise InvalidNestedCVError(f"Inner fold {fold} contiene índices duplicados.")
            if np.intersect1d(train_idx, val_idx).size:
                raise InvalidNestedCVError("Inner train y validation se solapan.")
            if set(np.unique(y[train_idx])) != {0, 1} or set(np.unique(y[val_idx])) != {0, 1}:
                raise InvalidNestedCVError(
                    f"Inner fold {fold} debe contener ambas clases en entrenamiento y validación."
                )
            if groups_array is not None and not set(groups_array[train_idx]).isdisjoint(
                groups_array[val_idx]
            ):
                raise InvalidNestedCVError("Los grupos se solapan dentro de inner-CV.")
        coverage = np.concatenate([val for _, val in splits])
        if len(coverage) != len(y) or not np.array_equal(np.sort(coverage), np.arange(len(y))):
            raise InvalidNestedCVError(
                "Los pliegues de validación de inner-CV deben ser mutuamente disjuntos y cubrir exactamente range(len(y))."
            )
        canonical = [
            {"train": tr.tolist(), "validation": val.tolist()} for tr, val in splits
        ]
        inner_split_hash = hashlib.sha256(
            json.dumps(canonical, separators=(",", ":"), sort_keys=True).encode("utf-8")
        ).hexdigest()

        if not isinstance(self.param_grid, dict) or not self.param_grid:
            raise InvalidNestedCVError(
                "param_grid debe provenir explícitamente de la configuración autoritativa."
            )
        candidates = list(ParameterGrid(self.param_grid))
        if not candidates:
            raise InvalidNestedCVError("El grid de hiperparámetros está vacío.")

        inner_t0 = time.perf_counter_ns()
        inner_c0 = time.process_time_ns()

        n_candidates = len(candidates)
        n_splits_len = len(splits)
        audit_by_cand: List[List[Dict[str, Any]]] = [[] for _ in range(n_candidates)]
        models_by_cand: List[List[_FittedRoute]] = [[] for _ in range(n_candidates)]
        auprcs_by_cand: List[List[float]] = [[] for _ in range(n_candidates)]
        rocs_by_cand: List[List[float]] = [[] for _ in range(n_candidates)]
        pos_w_by_cand: List[List[int]] = [[] for _ in range(n_candidates)]
        pair_w_by_cand: List[List[int]] = [[] for _ in range(n_candidates)]
        selected_by_cand: List[List[List[int]]] = [[] for _ in range(n_candidates)]

        inner_prep_total_ms = 0.0
        inner_prep_total_cpu_ms = 0.0
        inner_classifier_search_ms = 0.0
        inner_classifier_search_cpu_ms = 0.0

        has_custom_transform = (
            type(self)._transform_and_score is not _ORIGINAL_TRANSFORM_AND_SCORE
            or "_transform_and_score" in self.__dict__
        )

        if self.cache_inner_fold_prep:
            keep_inner_transformers = self.retain_inner_models or has_custom_transform
            for fold, (train_idx, val_idx) in enumerate(splits):
                X_val_fold = X_outer_train.iloc[val_idx]
                prepared = self._prepare_fold_route(
                    X_outer_train.iloc[train_idx],
                    y[train_idx],
                    None if has_custom_transform else X_val_fold,
                    stage=STAGE_INNER_FIT,
                    fold=fold,
                    source_sample_ids=ids[train_idx],
                    keep_transformers=keep_inner_transformers,
                )
                pt = prepared.prep_timing
                inner_prep_total_ms += pt["prep_total_ms"]
                inner_prep_total_cpu_ms += pt["prep_total_cpu_ms"]
                y_inner_fold = y[val_idx]
                n_pos = int(np.sum(y_inner_fold == 1))
                n_neg = int(np.sum(y_inner_fold == 0))
                fold_prevalence = float(n_pos / len(y_inner_fold))

                for cand_idx, params in enumerate(candidates):
                    clf, clf_ms, clf_cpu_ms = self._fit_classifier_on_prepared(
                        prepared, params
                    )
                    row_timing = {
                        "preprocess_ms": pt["preprocess_ms"],
                        "preprocess_cpu_ms": pt["preprocess_cpu_ms"],
                        "select_ms": pt["select_ms"],
                        "select_cpu_ms": pt["select_cpu_ms"],
                        "resample_ms": pt["resample_ms"],
                        "resample_cpu_ms": pt["resample_cpu_ms"],
                        "val_transform_ms": pt["val_transform_ms"],
                        "val_transform_cpu_ms": pt["val_transform_cpu_ms"],
                        "classifier_fit_ms": clf_ms,
                        "classifier_fit_cpu_ms": clf_cpu_ms,
                        "val_score_ms": 0.0,
                        "val_score_cpu_ms": 0.0,
                        "route_total_ms": (
                            pt["preprocess_ms"]
                            + pt["select_ms"]
                            + pt["resample_ms"]
                            + clf_ms
                        ),
                        "route_total_cpu_ms": (
                            pt["preprocess_cpu_ms"]
                            + pt["select_cpu_ms"]
                            + pt["resample_cpu_ms"]
                            + clf_cpu_ms
                        ),
                    }
                    row_sampler_metrics = dict(prepared.sampler_metrics)
                    row_sampler_metrics["timing"] = dict(row_timing)
                    row_sampler_metrics.update(row_timing)

                    fitted_obj: Optional[_FittedRoute] = None
                    if keep_inner_transformers:
                        assert (
                            prepared.preprocessor is not None
                            and prepared.selector is not None
                        )
                        fitted_obj = _FittedRoute(
                            preprocessor=prepared.preprocessor,
                            selector=prepared.selector,
                            classifier=clf,
                            sampler_metrics=row_sampler_metrics,
                            selected_feature_indices=list(
                                prepared.selected_feature_indices
                            ),
                            timing=row_timing,
                        )
                    score_t0 = time.perf_counter_ns()
                    score_c0 = time.process_time_ns()
                    if has_custom_transform:
                        assert fitted_obj is not None
                        val_scores = self._transform_and_score(fitted_obj, X_val_fold)
                    else:
                        assert prepared.X_val_selected is not None
                        val_scores = _raw_scores(clf, prepared.X_val_selected)
                    score_t1 = time.perf_counter_ns()
                    score_c1 = time.process_time_ns()
                    val_score_ms = _elapsed_ms(score_t0, score_t1)
                    val_score_cpu_ms = _elapsed_ms(score_c0, score_c1)
                    row_timing["val_score_ms"] = val_score_ms
                    row_timing["val_score_cpu_ms"] = val_score_cpu_ms
                    row_sampler_metrics["val_score_ms"] = val_score_ms
                    row_sampler_metrics["val_score_cpu_ms"] = val_score_cpu_ms
                    row_sampler_metrics["timing"]["val_score_ms"] = val_score_ms
                    row_sampler_metrics["timing"]["val_score_cpu_ms"] = val_score_cpu_ms

                    inner_classifier_search_ms += clf_ms + val_score_ms
                    inner_classifier_search_cpu_ms += clf_cpu_ms + val_score_cpu_ms

                    if len(val_scores) != len(val_idx) or not np.all(np.isfinite(val_scores)):
                        raise InvalidNestedCVError(
                            f"Inner fold {fold} produjo scores inválidos o incompletos."
                        )

                    fold_auprc = float(average_precision_score(y_inner_fold, val_scores))
                    fold_roc_auc = float(roc_auc_score(y_inner_fold, val_scores))
                    fold_auprc_lift = float(fold_auprc / fold_prevalence)
                    fold_auprc_norm = float(
                        (fold_auprc - fold_prevalence) / (1.0 - fold_prevalence)
                    )

                    auprcs_by_cand[cand_idx].append(fold_auprc)
                    rocs_by_cand[cand_idx].append(fold_roc_auc)
                    pos_w_by_cand[cand_idx].append(n_pos)
                    pair_w_by_cand[cand_idx].append(n_pos * n_neg)
                    selected_by_cand[cand_idx].append(
                        list(prepared.selected_feature_indices)
                    )
                    if self.retain_inner_models:
                        assert fitted_obj is not None
                        models_by_cand[cand_idx].append(fitted_obj)

                    audit_by_cand[cand_idx].append(
                        {
                            "candidate_params": dict(params),
                            "fold": fold,
                            "fold_auprc": fold_auprc,
                            "fold_roc_auc": fold_roc_auc,
                            "fold_prevalence": fold_prevalence,
                            "fold_auprc_lift": fold_auprc_lift,
                            "fold_auprc_norm": fold_auprc_norm,
                            "train_indices": train_idx.tolist(),
                            "validation_indices": val_idx.tolist(),
                            "preprocessor_fit_indices": train_idx.tolist(),
                            "selector_fit_source_indices": train_idx.tolist(),
                            "sampler_fit_source_indices": train_idx.tolist(),
                            "preprocessor_fit_sample_ids": list(
                                prepared.preprocessor_fit_sample_ids
                            ),
                            "sampler_fit_sample_ids": row_sampler_metrics[
                                "source_sample_ids_sha256"
                            ],
                            "selector_fit_population": row_sampler_metrics[
                                "selector_fit_population"
                            ],
                            "selector_fit_n_rows": row_sampler_metrics[
                                "selector_fit_n_rows"
                            ],
                            "operation_order": row_sampler_metrics["operation_order"],
                            "selected_feature_indices": list(
                                prepared.selected_feature_indices
                            ),
                            "timing": row_timing,
                            "sampler_metrics": row_sampler_metrics,
                            "prep_cache_hit": bool(cand_idx > 0),
                        }
                    )
                del prepared
        else:
            for cand_idx, params in enumerate(candidates):
                for fold, (train_idx, val_idx) in enumerate(splits):
                    fitted = self._fit_route(
                        X_outer_train.iloc[train_idx],
                        y[train_idx],
                        params,
                        stage=STAGE_INNER_FIT,
                        fold=fold,
                        source_sample_ids=ids[train_idx],
                    )
                    X_val_fold = X_outer_train.iloc[val_idx]
                    if has_custom_transform:
                        val_transform_ms = 0.0
                        val_transform_cpu_ms = 0.0
                        score_t0 = time.perf_counter_ns()
                        score_c0 = time.process_time_ns()
                        val_scores = self._transform_and_score(fitted, X_val_fold)
                        score_t1 = time.perf_counter_ns()
                        score_c1 = time.process_time_ns()
                        val_score_ms = _elapsed_ms(score_t0, score_t1)
                        val_score_cpu_ms = _elapsed_ms(score_c0, score_c1)
                    else:
                        val_t0 = time.perf_counter_ns()
                        val_c0 = time.process_time_ns()
                        X_val_prepared = fitted.preprocessor.transform(X_val_fold)
                        X_val_selected = np.asarray(
                            fitted.selector.transform(X_val_prepared), dtype=float
                        )
                        val_t1 = time.perf_counter_ns()
                        val_c1 = time.process_time_ns()
                        val_transform_ms = _elapsed_ms(val_t0, val_t1)
                        val_transform_cpu_ms = _elapsed_ms(val_c0, val_c1)

                        score_t0 = time.perf_counter_ns()
                        score_c0 = time.process_time_ns()
                        val_scores = _raw_scores(fitted.classifier, X_val_selected)
                        score_t1 = time.perf_counter_ns()
                        score_c1 = time.process_time_ns()
                        val_score_ms = _elapsed_ms(score_t0, score_t1)
                        val_score_cpu_ms = _elapsed_ms(score_c0, score_c1)

                    ft = fitted.timing
                    inner_prep_total_ms += (
                        ft["preprocess_ms"]
                        + ft["select_ms"]
                        + ft["resample_ms"]
                        + val_transform_ms
                    )
                    inner_prep_total_cpu_ms += (
                        ft["preprocess_cpu_ms"]
                        + ft["select_cpu_ms"]
                        + ft["resample_cpu_ms"]
                        + val_transform_cpu_ms
                    )
                    inner_classifier_search_ms += ft["classifier_fit_ms"] + val_score_ms
                    inner_classifier_search_cpu_ms += (
                        ft["classifier_fit_cpu_ms"] + val_score_cpu_ms
                    )

                    if len(val_scores) != len(val_idx) or not np.all(np.isfinite(val_scores)):
                        raise InvalidNestedCVError(
                            f"Inner fold {fold} produjo scores inválidos o incompletos."
                        )

                    y_inner_fold = y[val_idx]
                    n_pos = int(np.sum(y_inner_fold == 1))
                    n_neg = int(np.sum(y_inner_fold == 0))
                    fold_prevalence = float(n_pos / len(y_inner_fold))
                    fold_auprc = float(average_precision_score(y_inner_fold, val_scores))
                    fold_roc_auc = float(roc_auc_score(y_inner_fold, val_scores))
                    fold_auprc_lift = float(fold_auprc / fold_prevalence)
                    fold_auprc_norm = float(
                        (fold_auprc - fold_prevalence) / (1.0 - fold_prevalence)
                    )

                    auprcs_by_cand[cand_idx].append(fold_auprc)
                    rocs_by_cand[cand_idx].append(fold_roc_auc)
                    pos_w_by_cand[cand_idx].append(n_pos)
                    pair_w_by_cand[cand_idx].append(n_pos * n_neg)
                    selected_by_cand[cand_idx].append(
                        list(fitted.selected_feature_indices)
                    )
                    if self.retain_inner_models:
                        models_by_cand[cand_idx].append(fitted)

                    row_timing = {
                        **ft,
                        "val_transform_ms": val_transform_ms,
                        "val_transform_cpu_ms": val_transform_cpu_ms,
                        "val_score_ms": val_score_ms,
                        "val_score_cpu_ms": val_score_cpu_ms,
                    }
                    fit_ids_list = (
                        fitted.preprocessor.fit_sample_ids_.tolist()
                        if fitted.preprocessor.fit_sample_ids_ is not None
                        else []
                    )
                    audit_by_cand[cand_idx].append(
                        {
                            "candidate_params": dict(params),
                            "fold": fold,
                            "fold_auprc": fold_auprc,
                            "fold_roc_auc": fold_roc_auc,
                            "fold_prevalence": fold_prevalence,
                            "fold_auprc_lift": fold_auprc_lift,
                            "fold_auprc_norm": fold_auprc_norm,
                            "train_indices": train_idx.tolist(),
                            "validation_indices": val_idx.tolist(),
                            "preprocessor_fit_indices": train_idx.tolist(),
                            "selector_fit_source_indices": train_idx.tolist(),
                            "sampler_fit_source_indices": train_idx.tolist(),
                            "preprocessor_fit_sample_ids": fit_ids_list,
                            "sampler_fit_sample_ids": fitted.sampler_metrics[
                                "source_sample_ids_sha256"
                            ],
                            "selector_fit_population": fitted.sampler_metrics[
                                "selector_fit_population"
                            ],
                            "selector_fit_n_rows": fitted.sampler_metrics[
                                "selector_fit_n_rows"
                            ],
                            "operation_order": fitted.sampler_metrics["operation_order"],
                            "selected_feature_indices": list(
                                fitted.selected_feature_indices
                            ),
                            "timing": row_timing,
                            "sampler_metrics": dict(fitted.sampler_metrics),
                            "prep_cache_hit": False,
                        }
                    )

        best_score = -np.inf
        best_roc_score = -np.inf
        best_params: Optional[Dict[str, Any]] = None
        best_audit: List[Dict[str, Any]] = []
        best_inner_models: List[_FittedRoute] = []
        best_fold_auprcs: List[float] = []
        best_fold_roc_aucs: List[float] = []
        best_inner_selected_indices: List[List[int]] = []
        all_search_audit: List[Dict[str, Any]] = []

        for cand_idx, params in enumerate(candidates):
            candidate_audit = audit_by_cand[cand_idx]
            fold_auprcs = auprcs_by_cand[cand_idx]
            fold_roc_aucs = rocs_by_cand[cand_idx]
            score = float(np.average(fold_auprcs, weights=pos_w_by_cand[cand_idx]))
            roc_score = float(np.average(fold_roc_aucs, weights=pair_w_by_cand[cand_idx]))
            for audit_row in candidate_audit:
                audit_row["candidate_fold_weighted_auprc"] = score
                audit_row["candidate_fold_weighted_roc_auc"] = roc_score
            all_search_audit.extend(candidate_audit)

            is_better = (
                best_params is None
                or (score > best_score + _TIE_ATOL)
                or (
                    self.tie_break_by_roc_auc
                    and abs(score - best_score) <= _TIE_ATOL
                    and roc_score > best_roc_score + _TIE_ATOL
                )
            )
            if is_better:
                best_score = score
                best_roc_score = roc_score
                best_params = dict(params)
                best_audit = candidate_audit
                best_inner_models = models_by_cand[cand_idx]
                best_fold_auprcs = fold_auprcs
                best_fold_roc_aucs = fold_roc_aucs
                best_inner_selected_indices = selected_by_cand[cand_idx]

        if best_params is None:
            raise InvalidNestedCVError("Ningún candidato produjo evaluación interna válida.")

        inner_t1 = time.perf_counter_ns()
        inner_c1 = time.process_time_ns()
        inner_cv_total_ms = _elapsed_ms(inner_t0, inner_t1)
        inner_cv_total_cpu_ms = _elapsed_ms(inner_c0, inner_c1)
        inner_cv_mean_fold_ms = float(
            inner_cv_total_ms / max(n_candidates * n_splits_len, 1)
        )

        outer_t0 = time.perf_counter_ns()
        outer_c0 = time.process_time_ns()
        fitted_route = self._fit_route(
            X_outer_train,
            y,
            best_params,
            stage=STAGE_OUTER_REFIT,
            fold=0,
            source_sample_ids=ids,
        )
        outer_t1 = time.perf_counter_ns()
        outer_c1 = time.process_time_ns()
        outer_refit_ms = _elapsed_ms(outer_t0, outer_t1)
        outer_refit_cpu_ms = _elapsed_ms(outer_c0, outer_c1)

        selected_indices = list(fitted_route.selected_feature_indices)
        selected_feature_names = [feature_names[idx] for idx in selected_indices]
        inner_phi, inner_jaccard = _compute_inner_stability(
            best_inner_selected_indices, len(feature_names)
        )

        fit_t1 = time.perf_counter_ns()
        fit_c1 = time.process_time_ns()
        total_fit_ms = _elapsed_ms(fit_t0, fit_t1)
        total_fit_cpu_ms = _elapsed_ms(fit_c0, fit_c1)
        outer_timing = fitted_route.timing

        # Compute in-sample outer training discrimination strictly after timing_ using raw route transforms
        X_outer_prep = fitted_route.preprocessor.transform(X_outer_train)
        X_outer_sel = fitted_route.selector.transform(X_outer_prep)
        outer_train_scores = _raw_scores(fitted_route.classifier, X_outer_sel)
        self.outer_train_auprc_ = float(average_precision_score(y, outer_train_scores))
        self.outer_train_roc_auc_ = float(roc_auc_score(y, outer_train_scores))

        self.inner_split_hash_ = inner_split_hash
        self.n_inner_splits_ = int(n_splits_len)
        self.n_features_in_ = int(X_outer_train.shape[1])
        self.feature_names_in_ = feature_names
        self.best_params_ = best_params
        self.best_inner_auprc_ = best_score
        self.best_inner_roc_auc_ = best_roc_score
        self.inner_fold_auprcs_ = best_fold_auprcs
        self.inner_fold_roc_aucs_ = best_fold_roc_aucs
        self.audit_ = best_audit
        self.search_audit_ = all_search_audit
        self.best_inner_models_ = best_inner_models if self.retain_inner_models else []
        self.fitted_route_ = fitted_route
        self.selected_indices_ = selected_indices
        self.selected_feature_names_ = selected_feature_names
        self.inner_selected_indices_ = best_inner_selected_indices
        self.inner_stability_nogueira_ = inner_phi
        self.inner_stability_jaccard_ = inner_jaccard
        self.timing_ = {
            "inner_prep_total_ms": inner_prep_total_ms,
            "inner_prep_total_cpu_ms": inner_prep_total_cpu_ms,
            "inner_classifier_search_ms": inner_classifier_search_ms,
            "inner_classifier_search_cpu_ms": inner_classifier_search_cpu_ms,
            "inner_cv_total_ms": inner_cv_total_ms,
            "inner_cv_total_cpu_ms": inner_cv_total_cpu_ms,
            "inner_cv_mean_fold_ms": inner_cv_mean_fold_ms,
            "outer_refit_ms": outer_refit_ms,
            "outer_refit_cpu_ms": outer_refit_cpu_ms,
            "outer_preprocess_ms": outer_timing["preprocess_ms"],
            "outer_select_ms": outer_timing["select_ms"],
            "outer_resample_ms": outer_timing["resample_ms"],
            "outer_classifier_fit_ms": outer_timing["classifier_fit_ms"],
            "outer_preprocess_cpu_ms": outer_timing["preprocess_cpu_ms"],
            "outer_select_cpu_ms": outer_timing["select_cpu_ms"],
            "outer_resample_cpu_ms": outer_timing["resample_cpu_ms"],
            "outer_classifier_fit_cpu_ms": outer_timing["classifier_fit_cpu_ms"],
            "total_fit_ms": total_fit_ms,
            "total_fit_cpu_ms": total_fit_cpu_ms,
        }
        return self

    @property
    def sampler_metrics_(self) -> Dict[str, Any]:
        if self.fitted_route_ is None:
            raise RuntimeError("El estimador no ha sido ajustado.")
        return self.fitted_route_.sampler_metrics

    def _validate_outer_test_frame(self, X_outer_test: pd.DataFrame) -> pd.DataFrame:
        if self.fitted_route_ is None:
            raise RuntimeError("El estimador no ha sido ajustado.")
        if not isinstance(X_outer_test, pd.DataFrame):
            X_outer_test = pd.DataFrame(X_outer_test)
        if X_outer_test.columns.duplicated().any():
            raise InvalidNestedCVError("Outer test contiene columnas duplicadas.")
        test_cols = [str(col) for col in X_outer_test.columns]
        if test_cols != self.feature_names_in_:
            raise InvalidNestedCVError(
                "Outer test no coincide exactamente en nombres y orden de columnas con outer training."
            )
        return X_outer_test

    def predict_scores(self, X_outer_test: pd.DataFrame) -> np.ndarray:
        """Return 1D finite ranking scores from the outer-refit route (no calibration)."""
        X_outer_test = self._validate_outer_test_frame(X_outer_test)
        assert self.fitted_route_ is not None
        pred_t0 = time.perf_counter_ns()
        scores = np.asarray(
            self._transform_and_score(self.fitted_route_, X_outer_test), dtype=float
        )
        pred_t1 = time.perf_counter_ns()
        predict_ms = _elapsed_ms(pred_t0, pred_t1)
        self.last_predict_ms_ = predict_ms
        self.last_predict_ms_per_sample_ = float(
            predict_ms / max(len(X_outer_test), 1)
        )
        return scores

    def predict_proba_positive(self, X_outer_test: pd.DataFrame) -> Optional[np.ndarray]:
        """Return positive-class probabilities when classifier exposes predict_proba (e.g. LR/RF), else None."""
        X_outer_test = self._validate_outer_test_frame(X_outer_test)
        assert self.fitted_route_ is not None
        clf = self.fitted_route_.classifier
        if not hasattr(clf, "predict_proba"):
            return None
        X_prepared = self.fitted_route_.preprocessor.transform(X_outer_test)
        X_selected = self.fitted_route_.selector.transform(X_prepared)
        proba_mat = np.asarray(clf.predict_proba(X_selected), dtype=float)
        if proba_mat.ndim != 2 or proba_mat.shape[0] != len(X_outer_test):
            raise ValueError("predict_proba produjo una matriz de forma inválida.")
        classes = getattr(clf, "classes_", None)
        if classes is not None:
            matches = np.flatnonzero(np.asarray(classes) == 1)
            if len(matches) != 1:
                raise ValueError(
                    "El clasificador no expone exactamente una columna para la clase positiva (1)."
                )
            pos_col = int(matches[0])
        elif proba_mat.shape[1] >= 2:
            pos_col = 1
        else:
            raise ValueError("predict_proba debe devolver al menos dos columnas.")
        probs = np.asarray(proba_mat[:, pos_col], dtype=float)
        if not np.all(np.isfinite(probs)):
            raise ValueError("predict_proba produjo probabilidades no finitas.")
        if np.any((probs < -1e-12) | (probs > 1.0 + 1e-12)):
            raise ValueError("predict_proba produjo probabilidades fuera de [0, 1].")
        return np.clip(probs, 0.0, 1.0)


_ORIGINAL_TRANSFORM_AND_SCORE = RouteAwareNestedEstimator._transform_and_score
