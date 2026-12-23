"""
Módulo de remuestreo geométrico instrumentado.
Implementa el ajuste dinámico de vecinos de seguridad (k_neighbors = min(k_default, n_min - 1)),
medición aislada de RAM/tiempo con psutil/tracemalloc y la prohibición absoluta
de fallbacks silenciosos (No Silent ROS Fallback).
"""

import hashlib
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from imblearn.under_sampling import RandomUnderSampler
from imblearn.over_sampling import RandomOverSampler, SMOTE
from sklearn.neighbors import NearestNeighbors
from sklearn.utils import check_random_state
from ..utils.hpc_logger import measure_hpc_resources, GeometricResamplingError


class _AdasynGeometricFailure(RuntimeError):
    """Internal ADASYN singularity carrying geometric diagnostics."""

    def __init__(self, message: str, diagnostics: Dict[str, Any]) -> None:
        super().__init__(message)
        self.diagnostics = dict(diagnostics)


def _hamilton_allocate(weights: np.ndarray, total: int) -> np.ndarray:
    """Allocate exact integer sample counts summing to ``total`` over positive weights."""
    w = np.asarray(weights, dtype=float)
    counts = np.zeros(len(w), dtype=int)
    total_i = int(total)
    if total_i <= 0 or len(w) == 0:
        return counts
    pos_idx = np.flatnonzero(w > 0.0)
    if len(pos_idx) == 0:
        raise RuntimeError("No hay pesos positivos para asignar muestras sintéticas ADASYN.")
    w_pos = w[pos_idx]
    w_sum = float(np.sum(w_pos))
    if not np.isfinite(w_sum) or w_sum <= 0.0:
        raise RuntimeError("Suma de pesos inválida en asignación Hamilton de ADASYN.")
    w_norm = w_pos / w_sum
    exact = w_norm * float(total_i)
    base = np.floor(exact).astype(int)
    # Defensive clamp against tiny IEEE-754 overshoot if sum(base) > total_i
    excess = int(np.sum(base)) - total_i
    if excess > 0:
        order_trim = sorted(range(len(pos_idx)), key=lambda i: (-base[i], -w_norm[i], int(pos_idx[i])))
        for i in order_trim[:excess]:
            if base[i] > 0:
                base[i] -= 1
    counts[pos_idx] = base
    remainder = total_i - int(np.sum(counts))
    if remainder > 0:
        frac = exact - base
        order = sorted(
            range(len(pos_idx)),
            key=lambda i: (-float(frac[i]), -float(w_norm[i]), int(pos_idx[i])),
        )
        for i in order[:remainder]:
            counts[pos_idx[i]] += 1
    return counts


def _fit_resample_adasyn_hamilton(
    X: np.ndarray,
    y: np.ndarray,
    *,
    k_neighbors: int,
    random_state: Any,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Run He et al. (2008) ADASYN with exact Hamilton quota allocation (zero np.rint bug)."""
    classes, counts = np.unique(y, return_counts=True)
    maj_idx = int(np.argmax(counts))
    min_idx = int(np.argmin(counts))
    min_class = classes[min_idx]
    G = int(counts[maj_idx] - counts[min_idx])
    if G <= 0:
        return (
            X.copy(),
            y.copy(),
            {
                "allocation_method": "HAMILTON_LARGEST_REMAINDER",
                "n_synthetic_requested": 0,
                "n_boundary_minority": None,
                "mean_majority_neighbor_ratio": None,
                "adasyn_failure_reason": None,
            },
        )

    min_indices = np.flatnonzero(y == min_class)
    X_min = X[min_indices]
    n_k = int(k_neighbors)

    nn_full = NearestNeighbors(n_neighbors=n_k + 1)
    nn_full.fit(X)
    nns_full = nn_full.kneighbors(X_min, return_distance=False)[:, 1:]
    delta = np.sum(y[nns_full] != min_class, axis=1)
    ratio_nn = delta.astype(float) / float(n_k)
    n_boundary = int(np.sum(delta > 0))
    mean_maj_ratio = float(np.mean(ratio_nn))

    if float(np.sum(ratio_nn)) <= 0.0:
        diag = {
            "allocation_method": "HAMILTON_LARGEST_REMAINDER",
            "n_synthetic_requested": int(G),
            "n_boundary_minority": 0,
            "mean_majority_neighbor_ratio": 0.0,
            "adasyn_failure_reason": "ZERO_MAJORITY_NEIGHBORS_SEPARABLE",
        }
        raise _AdasynGeometricFailure(
            "Not any neighbours belong to the majority class. "
            "ADASYN is not suited for this separable fold (zero boundary minority points).",
            diag,
        )

    n_samples_generate = _hamilton_allocate(ratio_nn, G)
    nn_min = NearestNeighbors(n_neighbors=n_k + 1)
    nn_min.fit(X_min)
    nns_min = nn_min.kneighbors(X_min, return_distance=False)[:, 1:]

    rng = check_random_state(random_state)
    rows = np.repeat(np.arange(len(min_indices)), n_samples_generate)
    cols = rng.randint(0, n_k, size=G)
    steps = rng.uniform(size=(G, 1))
    diffs = X_min[nns_min[rows, cols]] - X_min[rows]
    X_new = (X_min[rows] + steps * diffs).astype(X.dtype, copy=False)
    y_new = np.full(G, fill_value=min_class, dtype=y.dtype)

    return (
        np.vstack([X, X_new]),
        np.hstack([y, y_new]),
        {
            "allocation_method": "HAMILTON_LARGEST_REMAINDER",
            "n_synthetic_requested": int(G),
            "n_boundary_minority": int(n_boundary),
            "mean_majority_neighbor_ratio": float(mean_maj_ratio),
            "adasyn_failure_reason": None,
        },
    )

class ResamplingEngine:
    """
    Motor de remuestreo balanceado instrumentado para las Rutas E1 y E2.
    """
    SUPPORTED_METHODS = {"RUS", "ROS", "SMOTE", "ADASYN", "NONE", "CW", "CLASS_WEIGHT"}

    def __init__(
        self,
        method: str = "SMOTE",
        k_neighbors_default: int = 5,
        random_state: int = 42,
        *,
        allow_explicit_ros: bool = False,
        track_memory: bool = False,
    ) -> None:
        self.method = method.upper()
        if self.method not in self.SUPPORTED_METHODS:
            raise ValueError(
                f"Método de remuestreo no reconocido: '{method}'. "
                "Use RUS, ROS, SMOTE, ADASYN, NONE o CW."
            )
        if (
            isinstance(k_neighbors_default, bool)
            or not isinstance(k_neighbors_default, (int, np.integer))
            or int(k_neighbors_default) < 1
        ):
            raise ValueError("k_neighbors_default debe ser un entero positivo.")
        if self.method == "ROS" and not allow_explicit_ros:
            raise ValueError(
                "ROS requiere allow_explicit_ros=True; no puede activarse por fallback."
            )
        self.k_neighbors_default = int(k_neighbors_default)
        self.random_state = random_state
        self.allow_explicit_ros = bool(allow_explicit_ros)
        self.track_memory = bool(track_memory)
        self.last_hpc_metrics: Dict[str, Any] = {}
        self.fit_sample_ids_: Optional[np.ndarray] = None

    def _validate_input(
        self, X: np.ndarray, y: np.ndarray, source_sample_ids: Optional[Sequence[str]]
    ) -> Tuple[np.ndarray, np.ndarray]:
        X_array = np.asarray(X, dtype=float)
        y_array = np.asarray(y)
        if X_array.ndim != 2 or y_array.ndim != 1 or len(X_array) != len(y_array):
            raise ValueError("X/y inválidos para remuestreo.")
        if len(y_array) == 0 or X_array.shape[1] == 0 or not np.all(np.isfinite(X_array)):
            raise ValueError("El remuestreo requiere una matriz finita y no vacía.")
        if source_sample_ids is not None:
            raw_ids = np.asarray(source_sample_ids, dtype=object)
            if raw_ids.ndim != 1 or len(raw_ids) != len(y_array):
                raise ValueError(
                    "source_sample_ids debe identificar de forma única la población de entrenamiento."
                )
            cleaned_ids = []
            for item in raw_ids:
                if isinstance(item, (list, tuple, dict, set, np.ndarray, pd.Series, pd.Index)):
                    raise ValueError("source_sample_ids contiene elementos no escalares inválidos.")
                na_flag = pd.isna(item)
                if not isinstance(na_flag, (bool, np.bool_)) or item is None or bool(na_flag):
                    raise ValueError(
                        "source_sample_ids no admite valores ausentes (None/NaN/pd.NA)."
                    )
                text = str(item).strip()
                if not text:
                    raise ValueError("source_sample_ids no admite identificadores vacíos.")
                cleaned_ids.append(text)
            ids = np.asarray(cleaned_ids, dtype=str)
            if len(np.unique(ids)) != len(ids):
                raise ValueError(
                    "source_sample_ids debe identificar de forma única la población de entrenamiento."
                )
            self.fit_sample_ids_ = ids.copy()
        else:
            self.fit_sample_ids_ = None
        return X_array, y_array

    def _record_source_identity(self, metrics: Dict[str, Any]) -> None:
        if self.fit_sample_ids_ is None:
            metrics["source_sample_count"] = None
            metrics["source_sample_ids_sha256"] = None
            return
        encoded = "\n".join(self.fit_sample_ids_.tolist()).encode("utf-8")
        metrics["source_sample_count"] = int(len(self.fit_sample_ids_))
        metrics["source_sample_ids_sha256"] = hashlib.sha256(encoded).hexdigest()

    def fit_resample(
        self,
        X: np.ndarray,
        y: np.ndarray,
        source_sample_ids: Optional[Sequence[str]] = None,
    ) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
        """
        Ejecuta el remuestreo envuelto en monitoreo de recursos HPC.
        Si el método es geométrico (SMOTE/ADASYN) y falla algebraicamente tras el ajuste,
        lanza GeometricResamplingError. PROHIBIDO camuflar el fallo con ROS.
        """
        X, y = self._validate_input(X, y, source_sample_ids)
        # Si no requiere remuestreo o se maneja por pesos de clase en el clasificador
        if self.method in ["NONE", "CW", "CLASS_WEIGHT"]:
            self.last_hpc_metrics = {
                "duration_ms": 0.0,
                "cpu_duration_ms": 0.0,
                "python_alloc_peak_delta_bytes": 0,
                "rss_delta_bytes": 0,
                "memory_measurement": "NO_RESAMPLING",
                "status": "NO_RESAMPLING",
                "n_samples_before": int(len(y)),
                "n_samples_after": int(len(y)),
                "n_synthetic_samples": 0,
                "n_features_at_resampling": int(X.shape[1]),
            }
            self._record_source_identity(self.last_hpc_metrics)
            return X, y, self.last_hpc_metrics

        classes, counts = np.unique(y, return_counts=True)
        if len(classes) < 2:
            self.last_hpc_metrics = {
                "status": "FAILED_OTHER",
                "failure_type": "SINGLE_CLASS_TRAINING_FOLD",
                "n_samples_before": int(len(y)),
                "n_features_at_resampling": int(X.shape[1]),
            }
            self._record_source_identity(self.last_hpc_metrics)
            raise ValueError("El pliegue de entrenamiento solo contiene una clase. Remuestreo imposible.")

        n_minority = int(np.min(counts))
        geometric_method = self.method in ["SMOTE", "ADASYN"]
        if geometric_method and n_minority <= 1:
            self.last_hpc_metrics = {
                "status": "FAILED_GEOMETRIC_UNSUITABLE",
                "failure_type": "INSUFFICIENT_MINORITY_NEIGHBORS",
                "n_minority": int(n_minority),
                "n_samples_before": int(len(y)),
                "n_features_at_resampling": int(X.shape[1]),
                "adasyn_failure_reason": (
                    "INSUFFICIENT_MINORITY_NEIGHBORS" if self.method == "ADASYN" else None
                ),
            }
            self._record_source_identity(self.last_hpc_metrics)
            err_insufficient = GeometricResamplingError(
                f"No hay suficientes vecinos para {self.method} (n_minority={n_minority})."
            )
            err_insufficient.diagnostics = dict(self.last_hpc_metrics)  # type: ignore[attr-defined]
            raise err_insufficient

        # Ajuste dinámico de seguridad de vecinos
        k_neighbors_actual = (
            int(min(self.k_neighbors_default, n_minority - 1)) if geometric_method else None
        )

        # Selección de algoritmo
        sampler = None
        if self.method == "RUS":
            sampler = RandomUnderSampler(random_state=self.random_state)
        elif self.method == "ROS":
            sampler = RandomOverSampler(random_state=self.random_state)
        elif self.method == "SMOTE":
            sampler = SMOTE(k_neighbors=k_neighbors_actual, random_state=self.random_state)
        elif self.method != "ADASYN":
            raise ValueError(f"Método de remuestreo no reconocido: '{self.method}'.")

        # Envolver EXCLUSIVAMENTE fit_resample con medición de tiempo (y memoria opcional)
        metrics: Dict[str, Any] = {}
        try:
            adasyn_diag: Dict[str, Any] = {}
            with measure_hpc_resources(track_memory=self.track_memory) as metrics:
                if self.method == "ADASYN":
                    assert k_neighbors_actual is not None
                    X_res, y_res, adasyn_diag = _fit_resample_adasyn_hamilton(
                        X,
                        y,
                        k_neighbors=k_neighbors_actual,
                        random_state=self.random_state,
                    )
                else:
                    assert sampler is not None
                    X_res, y_res = sampler.fit_resample(X, y)
            metrics["status"] = "SUCCESS"
            metrics["sampler_requested_explicitly"] = self.method != "ROS" or self.allow_explicit_ros
            metrics["k_neighbors_used"] = int(k_neighbors_actual) if self.method in ["SMOTE", "ADASYN"] else None
            metrics["n_samples_before"] = int(len(y))
            metrics["n_samples_after"] = int(len(y_res))
            metrics["n_synthetic_samples"] = int(max(0, len(y_res) - len(y))) if self.method in ["SMOTE", "ADASYN"] else 0
            metrics["n_features_at_resampling"] = int(X.shape[1])
            metrics["structural_zero_resampling"] = bool(
                self.method in {"SMOTE", "ADASYN", "ROS", "RUS"}
                and len(y_res) == len(y)
                and np.array_equal(y_res, y)
            )
            if adasyn_diag:
                metrics.update(adasyn_diag)
            self.last_hpc_metrics = metrics
            self._record_source_identity(metrics)
            return X_res, y_res, metrics

        except Exception as e:
            metrics["status"] = "FAILED_GEOMETRIC_UNSUITABLE" if self.method in ["SMOTE", "ADASYN"] else "FAILED_OTHER"
            metrics["failure_type"] = type(e).__name__
            metrics["n_samples_before"] = int(len(y))
            metrics["n_features_at_resampling"] = int(X.shape[1])
            if isinstance(e, _AdasynGeometricFailure):
                metrics.update(e.diagnostics)
            elif self.method == "ADASYN":
                metrics.setdefault("adasyn_failure_reason", type(e).__name__)
            self.last_hpc_metrics = metrics
            self._record_source_identity(metrics)
            if self.method in ["SMOTE", "ADASYN"]:
                err_geom = GeometricResamplingError(
                    f"Fallo geométrico en '{self.method}' con k={k_neighbors_actual} (n_min={n_minority}): {str(e)}"
                )
                err_geom.diagnostics = dict(metrics)  # type: ignore[attr-defined]
                raise err_geom from e
            raise
