"""
Módulo de preprocesamiento, selección de características y medición de solapamiento (Jaccard).
Implementa imputación mediana, filtrado de varianza nula/casi nula, estandarización
y selectores (ANOVA, MI, LASSO, ELASTICNET).
"""

import math
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, Union

import numpy as np
import pandas as pd
import sklearn
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import f_classif, mutual_info_classif
from sklearn.linear_model import LogisticRegression

_VARIANCE_POLICIES = {"KEEP", "DROP_INNER_TRAIN_ONLY", "FAIL_DATASET"}
_SKLEARN_MAJOR_MINOR = tuple(int(part) for part in sklearn.__version__.split(".")[:2])
_DEFAULT_MI_N_BINS: int = 5
_DEFAULT_MI_MILLER_MADOW: bool = True


class PreprocessingValidationError(ValueError):
    """Raised when fold-local preprocessing cannot be fitted reproducibly."""


def _validate_non_missing_sample_ids(
    sample_ids: Sequence[Any], expected_len: int
) -> np.ndarray:
    """Validate 1D scalar sample_ids without None/NaN/pd.NA, blanks, or duplicates."""
    raw = np.asarray(sample_ids, dtype=object)
    if raw.ndim != 1 or len(raw) != expected_len:
        raise PreprocessingValidationError(
            "Los sample_ids del preprocesador deben ser únicos y corresponder a X."
        )
    cleaned: List[str] = []
    for item in raw:
        if isinstance(item, (list, tuple, dict, set, np.ndarray, pd.Series, pd.Index)):
            raise PreprocessingValidationError(
                "Los sample_ids del preprocesador contienen elementos no escalares inválidos."
            )
        na_flag = pd.isna(item)
        if not isinstance(na_flag, (bool, np.bool_)) or item is None or bool(na_flag):
            raise PreprocessingValidationError(
                "Los sample_ids del preprocesador no admiten valores ausentes (None/NaN/pd.NA)."
            )
        text = str(item).strip()
        if not text:
            raise PreprocessingValidationError(
                "Los sample_ids del preprocesador no admiten identificadores vacíos."
            )
        cleaned.append(text)
    ids = np.asarray(cleaned, dtype=str)
    if len(np.unique(ids)) != len(ids):
        raise PreprocessingValidationError(
            "Los sample_ids del preprocesador deben ser únicos y corresponder a X."
        )
    return ids


def _make_l1_logistic(c_value: float, random_state: int) -> LogisticRegression:
    # Unpenalized intercept approximation (intercept_scaling=1e4) prevents
    # majority-class bias from shrinking the intercept under class imbalance,
    # while tol=1e-6 ensures coordinate-descent convergence is column-order invariant.
    if _SKLEARN_MAJOR_MINOR >= (1, 8):
        return LogisticRegression(
            l1_ratio=1.0,
            solver="liblinear",
            C=c_value,
            intercept_scaling=1e4,
            tol=1e-6,
            random_state=random_state,
            max_iter=2000,
        )
    return LogisticRegression(
        penalty="l1",
        solver="liblinear",
        C=c_value,
        intercept_scaling=1e4,
        tol=1e-6,
        random_state=random_state,
        max_iter=2000,
    )


class RadiomicsPreprocessor(BaseEstimator, TransformerMixin):
    """
    Pipeline unificado y reproducible de imputación mediana, filtrado de constantes
    y escalado estándar Z-score.
    Asegura que no exista fuga de parámetros entre train y test al ajustarse sólo en train.

    Nota sobre NZV: ``near_zero_variance_threshold`` (por defecto ``1e-8``) se evalúa
    en escala cruda pre-estandarización (dependiente de unidades físicas) antes del
    escalado Z-score; la conveniencia de mantener ``KEEP`` frente a un criterio
    adimensional se evalúa en simulación pre-freeze.
    """

    def __init__(
        self,
        constant_feature_policy: str = "DROP_INNER_TRAIN_ONLY",
        near_zero_variance_policy: str = "KEEP",
        near_zero_variance_threshold: float = 1e-8,
    ) -> None:
        const_policy = str(constant_feature_policy).upper()
        nzv_policy = str(near_zero_variance_policy).upper()
        if const_policy not in _VARIANCE_POLICIES:
            raise ValueError(
                f"constant_feature_policy inválida: '{constant_feature_policy}'."
            )
        if nzv_policy not in _VARIANCE_POLICIES:
            raise ValueError(
                f"near_zero_variance_policy inválida: '{near_zero_variance_policy}'."
            )
        if (
            isinstance(near_zero_variance_threshold, bool)
            or not np.isfinite(float(near_zero_variance_threshold))
            or float(near_zero_variance_threshold) < 0.0
        ):
            raise ValueError("near_zero_variance_threshold debe ser un número finito >= 0.")
        self.constant_feature_policy = const_policy
        self.near_zero_variance_policy = nzv_policy
        self.near_zero_variance_threshold = float(near_zero_variance_threshold)
        self.imputer = SimpleImputer(strategy="median")
        self.scaler = StandardScaler()
        self.feature_names_in_: Optional[List[str]] = None
        self._fit_was_dataframe_: bool = False
        self.fit_sample_ids_: Optional[np.ndarray] = None
        self.kept_feature_mask_: Optional[np.ndarray] = None
        self.kept_feature_indices_: Optional[np.ndarray] = None
        self.dropped_constant_indices_: List[int] = []
        self.dropped_nzv_indices_: List[int] = []

    @staticmethod
    def _numeric_array(
        X: Union[pd.DataFrame, np.ndarray], *, allow_all_nan: bool = False
    ) -> np.ndarray:
        array = np.asarray(X, dtype=float)
        if array.ndim != 2 or array.shape[0] == 0 or array.shape[1] == 0:
            raise PreprocessingValidationError("X debe ser una matriz no vacía.")
        if np.isinf(array).any():
            raise PreprocessingValidationError("X contiene valores infinitos no imputables.")
        if not allow_all_nan and np.all(np.isnan(array), axis=0).any():
            columns = np.flatnonzero(np.all(np.isnan(array), axis=0)).tolist()
            raise PreprocessingValidationError(
                f"El conjunto de entrenamiento contiene features completamente ausentes: {columns}."
            )
        return array

    def fit(
        self,
        X: Union[pd.DataFrame, np.ndarray],
        y: Optional[np.ndarray] = None,
        sample_ids: Optional[Sequence[str]] = None,
    ) -> "RadiomicsPreprocessor":
        """Fit imputation, variance filtering, and scaling only on training identities."""
        if isinstance(X, pd.DataFrame):
            if X.columns.duplicated().any():
                raise PreprocessingValidationError(
                    "X contiene columnas duplicadas en preprocesamiento."
                )
            col_names = [str(col) for col in X.columns]
            if len(set(col_names)) != len(col_names):
                raise PreprocessingValidationError(
                    "X contiene nombres de columna ambiguos tras conversión a str."
                )
            self._fit_was_dataframe_ = True
            self.feature_names_in_ = col_names
        else:
            self._fit_was_dataframe_ = False
            self.feature_names_in_ = None
        array = self._numeric_array(X, allow_all_nan=False)
        if not self._fit_was_dataframe_:
            self.feature_names_in_ = [f"feat_{i}" for i in range(array.shape[1])]
        if sample_ids is not None:
            self.fit_sample_ids_ = _validate_non_missing_sample_ids(
                sample_ids, len(array)
            ).copy()
        else:
            self.fit_sample_ids_ = None

        X_imp = self.imputer.fit_transform(array)
        variances = np.var(X_imp, axis=0)

        constant_mask = variances == 0.0
        if constant_mask.any() and self.constant_feature_policy == "FAIL_DATASET":
            cols = np.flatnonzero(constant_mask).tolist()
            raise PreprocessingValidationError(
                f"El entrenamiento contiene features constantes bajo política FAIL_DATASET: {cols}."
            )
        drop_constant = (
            constant_mask
            if self.constant_feature_policy == "DROP_INNER_TRAIN_ONLY"
            else np.zeros(X_imp.shape[1], dtype=bool)
        )

        if self.constant_feature_policy == "KEEP":
            nzv_mask = variances <= self.near_zero_variance_threshold
        else:
            nzv_mask = (variances > 0.0) & (variances <= self.near_zero_variance_threshold)
        if nzv_mask.any() and self.near_zero_variance_policy == "FAIL_DATASET":
            cols = np.flatnonzero(nzv_mask).tolist()
            raise PreprocessingValidationError(
                f"El entrenamiento contiene features con varianza casi nula: {cols}."
            )
        drop_nzv = (
            nzv_mask & ~drop_constant
            if self.near_zero_variance_policy == "DROP_INNER_TRAIN_ONLY"
            else np.zeros(X_imp.shape[1], dtype=bool)
        )

        self.dropped_constant_indices_ = np.flatnonzero(drop_constant).tolist()
        self.dropped_nzv_indices_ = np.flatnonzero(drop_nzv).tolist()
        self.kept_feature_mask_ = ~(drop_constant | drop_nzv)
        self.kept_feature_indices_ = np.flatnonzero(self.kept_feature_mask_)
        if len(self.kept_feature_indices_) == 0:
            raise PreprocessingValidationError(
                "No quedan features válidas tras aplicar el filtrado de varianza."
            )

        self.scaler.fit(X_imp[:, self.kept_feature_mask_])
        return self

    def transform(self, X: Union[pd.DataFrame, np.ndarray]) -> np.ndarray:
        if self.feature_names_in_ is None or self.kept_feature_mask_ is None:
            raise RuntimeError("El preprocesador no ha sido ajustado.")
        if self._fit_was_dataframe_ and isinstance(X, pd.DataFrame):
            if X.columns.duplicated().any():
                raise PreprocessingValidationError(
                    "X contiene columnas duplicadas en transform."
                )
            if [str(col) for col in X.columns] != self.feature_names_in_:
                raise PreprocessingValidationError(
                    "Los nombres u orden de columnas en transform no coinciden con fit."
                )
        array = self._numeric_array(X, allow_all_nan=True)
        if array.shape[1] != len(self.feature_names_in_):
            raise PreprocessingValidationError("El número de features cambió entre fit y transform.")
        X_imp = self.imputer.transform(array)[:, self.kept_feature_mask_]
        transformed = self.scaler.transform(X_imp)
        if not np.all(np.isfinite(transformed)):
            raise PreprocessingValidationError("El preprocesamiento produjo valores no finitos.")
        return transformed

    def fit_transform(
        self,
        X: Union[pd.DataFrame, np.ndarray],
        y: Optional[np.ndarray] = None,
        sample_ids: Optional[Sequence[str]] = None,
        **fit_params: object,
    ) -> np.ndarray:
        return self.fit(X, y, sample_ids=sample_ids).transform(X)


def _compute_quantile_discrete_mi_detailed(
    X: np.ndarray,
    y: np.ndarray,
    *,
    n_bins: int = _DEFAULT_MI_N_BINS,
    apply_miller_madow: bool = _DEFAULT_MI_MILLER_MADOW,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Compute fixed-bin quantile discrete MI with Kish effective-n Miller-Madow ranking."""
    if isinstance(n_bins, bool) or not isinstance(n_bins, (int, np.integer)) or int(n_bins) < 2:
        raise ValueError("n_bins debe ser un entero >= 2.")
    if not isinstance(apply_miller_madow, bool):
        raise ValueError("apply_miller_madow debe ser un booleano.")
    n_bins_int = int(n_bins)

    n_samples, n_features = X.shape
    raw_scores = np.zeros(n_features, dtype=float)
    rank_scores = np.full(n_features, -np.inf, dtype=float)
    y_int = np.asarray(y, dtype=int)
    p_y1 = float(np.mean(y_int == 1))
    p_y0 = 1.0 - p_y1

    # Kish effective sample size prevents duplicate rows (e.g. ROS) from under-correcting bias.
    _, row_counts = np.unique(X, axis=0, return_counts=True)
    n_eff = float((n_samples ** 2) / float(np.sum(row_counts.astype(float) ** 2)))

    if p_y1 <= 0.0 or p_y0 <= 0.0:
        return raw_scores, rank_scores, n_eff

    q_grid = np.linspace(0.0, 1.0, n_bins_int + 1)[1:-1]
    n_f = float(n_samples)
    for j in range(n_features):
        col = X[:, j]
        if np.ptp(col) <= 0.0:
            continue
        edges = np.unique(np.quantile(col, q_grid))
        if len(edges) == 0:
            med = float(np.median(col))
            bins = (col > med).astype(int)
            if np.ptp(bins) == 0:
                bins = (col >= med).astype(int)
            n_b = int(np.max(bins)) + 1
        else:
            bins = np.searchsorted(edges, col, side="right")
            n_b = len(edges) + 1
        c1 = np.bincount(bins[y_int == 1], minlength=n_b).astype(float)
        c0 = np.bincount(bins[y_int == 0], minlength=n_b).astype(float)
        tot = c0 + c1
        m_x = int(np.sum(tot > 0.0))
        mi = 0.0
        for b in range(n_b):
            if tot[b] <= 0.0:
                continue
            pb = tot[b] / n_f
            if c1[b] > 0.0:
                p1b = c1[b] / n_f
                mi += p1b * float(np.log(p1b / (pb * p_y1)))
            if c0[b] > 0.0:
                p0b = c0[b] / n_f
                mi += p0b * float(np.log(p0b / (pb * p_y0)))
        mi_val = max(0.0, float(mi))
        raw_scores[j] = mi_val
        if apply_miller_madow:
            # Untruncated ranking correction preserves effective_k_ eligibility parity across routes.
            rank_scores[j] = mi_val - (max(0, m_x - 1) / (2.0 * n_eff))
        else:
            rank_scores[j] = mi_val
    return raw_scores, rank_scores, n_eff


def _compute_quantile_discrete_mi(
    X: np.ndarray,
    y: np.ndarray,
    *,
    n_bins: int = _DEFAULT_MI_N_BINS,
) -> np.ndarray:
    """Compute deterministic permutation-invariant fixed-bin quantile-binned discrete MI."""
    raw_scores, _, _ = _compute_quantile_discrete_mi_detailed(
        X, y, n_bins=n_bins, apply_miller_madow=False
    )
    return raw_scores


def _solve_elasticnet_active_set(
    X: np.ndarray,
    y_f: np.ndarray,
    lam: float,
    l1_ratio: float,
    w_init: np.ndarray,
    b_init: float,
    *,
    tol: float = 1e-7,
    max_outer: int = 50,
    working_set_batch: int = 32,
) -> Tuple[np.ndarray, float, int, bool, float]:
    """Solve split-variable ElasticNet logistic regression via active-set L-BFGS-B with KKT checks."""
    n, p = X.shape
    n_f = float(n)
    l1_pen = float(lam * l1_ratio)
    l2_pen = float(lam * (1.0 - l1_ratio))

    w = np.asarray(w_init, dtype=float).copy()
    b = float(b_init)
    active: Set[int] = set(np.flatnonzero(np.abs(w) > 1e-12).tolist())

    lin = X @ w + b
    r = (expit(lin) - y_f) / n_f
    g = X.T @ r + l2_pen * w
    viol = np.abs(g) - l1_pen
    if not active:
        top = np.flatnonzero(viol > tol)
        if len(top) > 0:
            batch = max(int(working_set_batch), 32)
            order = top[np.argsort(-viol[top], kind="mergesort")]
            cutoff = float(viol[order[min(batch, len(order)) - 1]])
            tied = top[viol[top] >= cutoff - 1e-12]
            active.update(int(j) for j in tied)

    total_iters = 0
    converged = False
    kkt_residual = float("inf")
    for _ in range(max_outer):
        if not active:
            p1 = float(np.clip(np.mean(y_f), 1e-12, 1.0 - 1e-12))
            b = float(np.log(p1 / (1.0 - p1)))
            w.fill(0.0)
            lin = np.full(n, b, dtype=float)
            r = (expit(lin) - y_f) / n_f
            g = X.T @ r
            gb_err = abs(float(np.sum(r)))
            max_inact = float(np.max(np.maximum(0.0, np.abs(g) - l1_pen))) if p > 0 else 0.0
            kkt_residual = max(gb_err, max_inact)
            converged = kkt_residual <= tol
            break

        act_idx = np.array(sorted(active), dtype=int)
        m = len(act_idx)
        Xa = X[:, act_idx]
        wa = w[act_idx]
        x0 = np.empty(2 * m + 1, dtype=float)
        x0[0] = b
        x0[1 : m + 1] = np.maximum(wa, 0.0)
        x0[m + 1 :] = np.maximum(-wa, 0.0)
        bounds = [(None, None)] + [(0.0, None)] * (2 * m)

        def fun_and_grad(params: np.ndarray) -> Tuple[float, np.ndarray]:
            b_val = float(params[0])
            u = params[1 : m + 1]
            v = params[m + 1 :]
            wv = u - v
            lin_a = Xa @ wv + b_val
            loss = float(np.mean(np.logaddexp(0.0, lin_a) - y_f * lin_a))
            loss += l1_pen * float(np.sum(u) + np.sum(v)) + 0.5 * l2_pen * float(
                np.dot(u, u) + np.dot(v, v)
            )
            pr = expit(lin_a)
            diff = (pr - y_f) / n_f
            gb = float(np.sum(diff))
            gw = Xa.T @ diff
            grad = np.empty(2 * m + 1, dtype=float)
            grad[0] = gb
            grad[1 : m + 1] = gw + l1_pen + l2_pen * u
            grad[m + 1 :] = -gw + l1_pen + l2_pen * v
            return loss, grad

        res = minimize(
            fun_and_grad,
            x0,
            jac=True,
            method="L-BFGS-B",
            bounds=bounds,
            options={"ftol": 1e-14, "gtol": 1e-10, "maxiter": 500},
        )
        total_iters += int(getattr(res, "nit", 0))
        b = float(res.x[0])
        wa_new = res.x[1 : m + 1] - res.x[m + 1 :]
        wa_new[np.abs(wa_new) <= 1e-12] = 0.0
        w.fill(0.0)
        w[act_idx] = wa_new

        lin = X @ w + b
        r = (expit(lin) - y_f) / n_f
        g = X.T @ r + l2_pen * w
        gb_err = abs(float(np.sum(r)))
        act_mask = w != 0.0
        res_act = (
            float(np.max(np.abs(g[act_mask] + l1_pen * np.sign(w[act_mask]))))
            if np.any(act_mask)
            else 0.0
        )
        inact_viol = np.where(~act_mask, np.abs(g) - l1_pen, -np.inf)
        max_inact = float(np.max(inact_viol)) if np.any(~act_mask) else 0.0
        kkt_residual = max(gb_err, res_act, max(0.0, max_inact))

        # Global KKT residual checks intercept, all active coordinates, and all inactive coordinates.
        if kkt_residual <= tol:
            converged = True
            break
        new_viol = np.flatnonzero(inact_viol > tol)
        if len(new_viol) == 0:
            res_polish = minimize(
                fun_and_grad,
                res.x,
                jac=True,
                method="L-BFGS-B",
                bounds=bounds,
                options={"ftol": 0.0, "gtol": 1e-11, "maxiter": 1500},
            )
            total_iters += int(getattr(res_polish, "nit", 0))
            b = float(res_polish.x[0])
            wa_new = res_polish.x[1 : m + 1] - res_polish.x[m + 1 :]
            wa_new[np.abs(wa_new) <= 1e-12] = 0.0
            w.fill(0.0)
            w[act_idx] = wa_new
            lin = X @ w + b
            r = (expit(lin) - y_f) / n_f
            g = X.T @ r + l2_pen * w
            gb_err = abs(float(np.sum(r)))
            act_mask = w != 0.0
            res_act = (
                float(np.max(np.abs(g[act_mask] + l1_pen * np.sign(w[act_mask]))))
                if np.any(act_mask)
                else 0.0
            )
            inact_viol = np.where(~act_mask, np.abs(g) - l1_pen, -np.inf)
            max_inact = float(np.max(inact_viol)) if np.any(~act_mask) else 0.0
            kkt_residual = max(gb_err, res_act, max(0.0, max_inact))
            new_viol = np.flatnonzero(inact_viol > tol)
            if len(new_viol) == 0:
                converged = bool(kkt_residual <= tol)
                break
        batch = max(int(working_set_batch), 32)
        ord_v = new_viol[np.argsort(-inact_viol[new_viol], kind="mergesort")]
        cutoff = float(inact_viol[ord_v[min(batch, len(ord_v)) - 1]])
        tied = new_viol[inact_viol[new_viol] >= cutoff - 1e-12]
        active.update(int(j) for j in tied)
    return w, b, total_iters, converged, float(kkt_residual)


class FeatureSelector(BaseEstimator, TransformerMixin):
    """
    Selector de características unificado que soporta ANOVA, Mutual Information (MI),
    LASSO (L1 puro) y ELASTICNET (camino de regularización ElasticNet con Active-Set KKT
    sin relleno por índice de columna).
    """

    def __init__(
        self,
        method: str = "ANOVA",
        k: int = 32,
        random_state: int = 42,
        mi_strategy: str = "auto",
        l1_ratio: float = 0.5,
        mi_n_bins: int = _DEFAULT_MI_N_BINS,
        mi_miller_madow: bool = _DEFAULT_MI_MILLER_MADOW,
    ) -> None:
        raw_method = str(method).strip().upper()
        if raw_method in {"ELASTICNET", "ELASTIC_NET", "ENET"}:
            norm_method = "ELASTICNET"
        else:
            norm_method = raw_method
        if isinstance(l1_ratio, bool) or not isinstance(l1_ratio, (int, float, np.number)):
            raise ValueError("l1_ratio debe ser un número finito en (0, 1].")
        l1_ratio_val = float(l1_ratio)
        if not math.isfinite(l1_ratio_val) or not (0.0 < l1_ratio_val <= 1.0):
            raise ValueError("l1_ratio debe ser un número finito en (0, 1].")
        if norm_method == "ELASTICNET" and not (0.0 < l1_ratio_val < 1.0):
            raise ValueError("ELASTICNET requiere 0 < l1_ratio < 1.")
        if (
            isinstance(mi_n_bins, bool)
            or not isinstance(mi_n_bins, (int, np.integer))
            or int(mi_n_bins) < 2
        ):
            raise ValueError("mi_n_bins debe ser un entero >= 2.")
        if not isinstance(mi_miller_madow, bool):
            raise ValueError("mi_miller_madow debe ser un booleano.")

        self.method = norm_method
        self.k = k
        self.random_state = random_state
        self.l1_ratio = l1_ratio_val
        self.mi_n_bins = int(mi_n_bins)
        self.mi_miller_madow = bool(mi_miller_madow)
        strategy_norm = str(mi_strategy).strip().lower()
        if strategy_norm not in {"auto", "quantile_discrete", "knn"}:
            raise ValueError(
                f"mi_strategy inválida: '{mi_strategy}'. Use 'auto', 'quantile_discrete' o 'knn'."
            )
        self.mi_strategy = strategy_norm
        self.mi_strategy_used_: Optional[str] = None
        self.mi_n_bins_used_: Optional[int] = None
        self.mi_miller_madow_used_: Optional[bool] = None
        self.mi_n_eff_: Optional[float] = None
        self.selector_ = None
        self.selected_indices_: List[int] = []
        self.n_features_in_: Optional[int] = None
        self.n_nonzero_candidates_: Optional[int] = None
        self.effective_k_: Optional[int] = None
        self.fallback_used_: bool = False
        self.fallback_c_: Optional[float] = None
        self.fallback_l1_ratio_: Optional[float] = None
        self.lasso_converged_: Optional[bool] = None
        self.lasso_max_n_iter_: Optional[int] = None
        self.l1_ratio_used_: Optional[float] = None
        self.penalized_converged_: Optional[bool] = None
        self.penalized_max_n_iter_: Optional[int] = None
        self.penalized_max_kkt_residual_: Optional[float] = None
        self.duplicate_row_fraction_: Optional[float] = None

    def _fit_anova(self, X: np.ndarray, y: np.ndarray, k_actual: int) -> None:
        n_features = X.shape[1]
        nonconstant = np.flatnonzero(np.ptp(X, axis=0) > 0.0)
        if len(nonconstant) == 0:
            raise PreprocessingValidationError(
                "Todas las features son constantes para selección ANOVA."
            )
        f_scores = np.full(n_features, -np.inf, dtype=float)
        with np.errstate(divide="ignore", invalid="ignore"):
            raw_f, _ = f_classif(X[:, nonconstant], y)
        # +inf indica separación perfecta entre clases (varianza intra-clase nula);
        # conservarlo como máxima prioridad y descartar únicamente NaN / -inf.
        valid_raw = np.isfinite(raw_f) | np.isposinf(raw_f)
        f_scores[nonconstant] = np.where(valid_raw, raw_f, -np.inf)
        valid = np.flatnonzero(np.isfinite(f_scores) | np.isposinf(f_scores))
        if len(valid) == 0:
            raise PreprocessingValidationError(
                "ANOVA no produjo estadísticos F válidos en las features disponibles."
            )
        count = min(k_actual, len(valid))
        ranked = valid[np.argsort(-f_scores[valid], kind="mergesort")[:count]]
        self.selected_indices_ = sorted(int(idx) for idx in ranked)
        self.n_nonzero_candidates_ = int(len(valid))
        self.selector_ = SimpleNamespace(scores_=f_scores)

    def _fit_mi(self, X: np.ndarray, y: np.ndarray, k_actual: int) -> None:
        n_samples, n_features = X.shape
        nonconstant = np.flatnonzero(np.ptp(X, axis=0) > 0.0)
        if len(nonconstant) == 0:
            raise PreprocessingValidationError(
                "Todas las features son constantes para selección MI."
            )
        resolved_strategy = (
            "quantile_discrete" if self.mi_strategy == "auto" else self.mi_strategy
        )
        self.mi_strategy_used_ = resolved_strategy
        if resolved_strategy == "quantile_discrete":
            raw_mi, rank_mi, n_eff = _compute_quantile_discrete_mi_detailed(
                X[:, nonconstant],
                y,
                n_bins=self.mi_n_bins,
                apply_miller_madow=self.mi_miller_madow,
            )
            self.mi_n_bins_used_ = int(self.mi_n_bins)
            self.mi_miller_madow_used_ = bool(self.mi_miller_madow)
            self.mi_n_eff_ = float(n_eff)
        else:
            n_neighbors = min(3, max(1, n_samples - 1))
            raw_mi = mutual_info_classif(
                X[:, nonconstant],
                y,
                n_neighbors=n_neighbors,
                random_state=self.random_state,
            )
            rank_mi = np.asarray(raw_mi, dtype=float)
            self.mi_n_bins_used_ = None
            self.mi_miller_madow_used_ = False
            self.mi_n_eff_ = None
        scores = np.zeros(n_features, dtype=float)
        scores[nonconstant] = np.where(
            np.isfinite(raw_mi) & (raw_mi > 0.0), raw_mi, 0.0
        )
        rank_scores = np.full(n_features, -np.inf, dtype=float)
        rank_scores[nonconstant] = np.where(
            np.isfinite(rank_mi), rank_mi, -np.inf
        )
        valid = np.flatnonzero(scores > 0.0)
        if len(valid) == 0:
            raise PreprocessingValidationError(
                "MI no produjo ninguna feature con información mutua positiva (> 0.0)."
            )
        count = min(k_actual, len(valid))
        # Break exact discrete-MI ties deterministically using column-permutation-invariant
        # column statistics derived solely from (X[:, j], y) so column order never affects selection.
        y_centered = np.asarray(y, dtype=float) - float(np.mean(y))
        y_norm = float(np.linalg.norm(y_centered))
        X_val = X[:, valid]
        X_centered = X_val - np.mean(X_val, axis=0, keepdims=True)
        x_norms = np.linalg.norm(X_centered, axis=0)
        denom = x_norms * (y_norm if y_norm > 0.0 else 1.0)
        abs_corr = np.where(
            denom > 0.0,
            np.abs((X_centered.T @ y_centered) / np.where(denom > 0.0, denom, 1.0)),
            0.0,
        )
        col_std = np.std(X_val, axis=0)
        order = np.lexsort((-col_std, -abs_corr, -rank_scores[valid]))
        ranked = valid[order[:count]]
        self.selected_indices_ = sorted(int(idx) for idx in ranked)
        self.n_nonzero_candidates_ = int(len(valid))
        self.selector_ = SimpleNamespace(
            scores_=scores,
            rank_scores_=rank_scores,
            n_bins_=self.mi_n_bins_used_,
            n_eff_=self.mi_n_eff_,
        )

    def _fit_lasso(self, X: np.ndarray, y: np.ndarray, k_actual: int) -> None:
        self.fallback_used_ = False
        self.fallback_c_ = None
        n_samples, n_features = X.shape
        X_centered = X - np.mean(X, axis=0)
        y_centered = y - np.mean(y)
        lam_max = float(np.max(np.abs(X_centered.T @ y_centered)) / n_samples)
        if not np.isfinite(lam_max) or lam_max <= 0.0:
            raise PreprocessingValidationError(
                "No existe señal lineal L1 sobre features no constantes para LASSO."
            )
        lambdas = np.geomspace(lam_max * 0.95, lam_max * 1e-3, 24)
        entry_step = np.full(n_features, np.inf, dtype=float)
        entry_mag = np.zeros(n_features, dtype=float)
        last_coefs = np.zeros(n_features, dtype=float)
        last_model = None
        all_converged = True
        max_n_iter = 0

        for step, lam in enumerate(lambdas):
            c_value = float(1.0 / (n_samples * lam))
            model = _make_l1_logistic(c_value, self.random_state)
            model.fit(X, y)
            if hasattr(model, "n_iter_"):
                step_iter = int(np.max(model.n_iter_))
                max_n_iter = max(max_n_iter, step_iter)
                if step_iter >= int(getattr(model, "max_iter", 2000)):
                    all_converged = False
            coefs = np.abs(model.coef_.ravel())
            entered = (coefs > 1e-12) & np.isinf(entry_step)
            entry_step[entered] = float(step)
            entry_mag[entered] = coefs[entered]
            last_coefs = coefs
            last_model = model
            if int(np.sum(coefs > 1e-12)) >= k_actual:
                break

        if not np.any(~np.isinf(entry_step)):
            c_relaxed = float(10.0 / (n_samples * lambdas[-1]))
            self.fallback_used_ = True
            self.fallback_c_ = c_relaxed
            model = _make_l1_logistic(c_relaxed, self.random_state)
            model.fit(X, y)
            if hasattr(model, "n_iter_"):
                step_iter = int(np.max(model.n_iter_))
                max_n_iter = max(max_n_iter, step_iter)
                if step_iter >= int(getattr(model, "max_iter", 2000)):
                    all_converged = False
            coefs = np.abs(model.coef_.ravel())
            entered = coefs > 1e-12
            entry_step[entered] = float(len(lambdas))
            entry_mag[entered] = coefs[entered]
            last_coefs = coefs
            last_model = model

        self.lasso_converged_ = bool(all_converged)
        self.lasso_max_n_iter_ = int(max_n_iter)
        self.l1_ratio_used_ = 1.0
        self.penalized_converged_ = self.lasso_converged_
        self.penalized_max_n_iter_ = self.lasso_max_n_iter_

        active_final = np.flatnonzero(last_coefs > 1e-12)
        candidates = (
            active_final
            if len(active_final) > 0
            else np.flatnonzero(~np.isinf(entry_step))
        )
        if len(candidates) == 0:
            raise PreprocessingValidationError(
                "LASSO no seleccionó ninguna feature con coeficiente distinto de cero."
            )
        ordered = sorted(
            (int(j) for j in candidates),
            key=lambda j: (entry_step[j], -entry_mag[j], -last_coefs[j]),
        )
        self.selected_indices_ = sorted(ordered[: min(k_actual, len(ordered))])
        self.n_nonzero_candidates_ = int(len(candidates))
        self.selector_ = last_model

    def _fit_elasticnet(self, X: np.ndarray, y: np.ndarray, k_actual: int) -> None:
        self.fallback_used_ = False
        self.fallback_c_ = None
        self.fallback_l1_ratio_ = None
        n_samples, n_features = X.shape
        nonconstant = np.flatnonzero(np.ptp(X, axis=0) > 0.0)
        if len(nonconstant) == 0:
            raise PreprocessingValidationError(
                "Todas las features son constantes para selección ELASTICNET."
            )
        X_nc = X[:, nonconstant]
        n_nc = int(X_nc.shape[1])
        k_target = min(k_actual, n_nc)

        y_f = np.asarray(y, dtype=float)
        X_centered = X_nc - np.mean(X_nc, axis=0)
        y_centered = y_f - float(np.mean(y_f))
        grad_max = float(np.max(np.abs(X_centered.T @ y_centered)) / float(n_samples))
        if not np.isfinite(grad_max) or grad_max <= 0.0:
            raise PreprocessingValidationError(
                "No existe señal lineal sobre features no constantes para ELASTICNET."
            )

        lam_max = grad_max / float(self.l1_ratio)
        lambdas = np.geomspace(lam_max * 0.95, lam_max * 1e-4, 32)
        w = np.zeros(n_nc, dtype=float)
        p1 = float(np.clip(np.mean(y_f), 1e-12, 1.0 - 1e-12))
        b = float(np.log(p1 / (1.0 - p1)))

        entry_step = np.full(n_nc, np.inf, dtype=float)
        entry_mag = np.zeros(n_nc, dtype=float)
        last_coefs = np.zeros(n_nc, dtype=float)
        last_lam = float(lambdas[0])
        all_converged = True
        max_n_iter = 0
        max_kkt_residual = 0.0

        for step, lam in enumerate(lambdas):
            lam_f = float(lam)
            w, b, step_iters, conv, kkt_res = _solve_elasticnet_active_set(
                X_nc,
                y_f,
                lam_f,
                self.l1_ratio,
                w,
                b,
            )
            max_n_iter = max(max_n_iter, int(step_iters))
            max_kkt_residual = max(max_kkt_residual, float(kkt_res))
            all_converged = all_converged and bool(conv)
            coefs = np.abs(w)
            entered = (coefs > 1e-12) & np.isinf(entry_step)
            entry_step[entered] = float(step)
            entry_mag[entered] = coefs[entered]
            last_coefs = coefs
            last_lam = lam_f
            if int(np.sum(coefs > 1e-12)) >= k_target:
                break

        if int(np.sum(last_coefs > 1e-12)) < k_target:
            for mult in (1e-1, 1e-2, 1e-3):
                lam_rel = float(lambdas[-1] * mult)
                self.fallback_used_ = True
                self.fallback_c_ = float(1.0 / (float(n_samples) * lam_rel))
                w, b, step_iters, conv, kkt_res = _solve_elasticnet_active_set(
                    X_nc,
                    y_f,
                    lam_rel,
                    self.l1_ratio,
                    w,
                    b,
                )
                max_n_iter = max(max_n_iter, int(step_iters))
                max_kkt_residual = max(max_kkt_residual, float(kkt_res))
                all_converged = all_converged and bool(conv)
                coefs = np.abs(w)
                entered = (coefs > 1e-12) & np.isinf(entry_step)
                entry_step[entered] = float(len(lambdas))
                entry_mag[entered] = coefs[entered]
                last_coefs = coefs
                last_lam = lam_rel
                if int(np.sum(coefs > 1e-12)) >= k_target:
                    break

        if int(np.sum(last_coefs > 1e-12)) < k_target:
            lam_l2_anchor = float(lam_max * 1e-2)
            w_cont = np.zeros(n_nc, dtype=float)
            b_cont = float(np.log(p1 / (1.0 - p1)))
            alpha_grid = [
                a
                for a in (0.35, 0.2, 0.1, 0.05, 0.02, 0.01, 3e-3, 1e-3, 3e-4, 1e-4, 1e-5, 1e-6)
                if a < self.l1_ratio
            ]
            for cont_idx, alpha_c in enumerate(alpha_grid):
                lam_c = float(lam_l2_anchor / (1.0 - alpha_c))
                self.fallback_used_ = True
                self.fallback_c_ = float(1.0 / (float(n_samples) * lam_c))
                self.fallback_l1_ratio_ = float(alpha_c)
                w_cont, b_cont, step_iters, conv, kkt_res = _solve_elasticnet_active_set(
                    X_nc,
                    y_f,
                    lam_c,
                    float(alpha_c),
                    w_cont,
                    b_cont,
                )
                max_n_iter = max(max_n_iter, int(step_iters))
                max_kkt_residual = max(max_kkt_residual, float(kkt_res))
                all_converged = all_converged and bool(conv)
                coefs_c = np.abs(w_cont)
                entered = (coefs_c > 1e-12) & np.isinf(entry_step)
                entry_step[entered] = float(len(lambdas) + 1 + cont_idx)
                entry_mag[entered] = coefs_c[entered]
                w = w_cont
                b = b_cont
                last_coefs = coefs_c
                last_lam = lam_c
                if int(np.sum(coefs_c > 1e-12)) >= k_target:
                    break

        self.lasso_converged_ = bool(all_converged)
        self.lasso_max_n_iter_ = int(max_n_iter)
        self.l1_ratio_used_ = float(self.l1_ratio)
        self.penalized_converged_ = bool(all_converged)
        self.penalized_max_n_iter_ = int(max_n_iter)
        self.penalized_max_kkt_residual_ = float(max_kkt_residual)

        active_final = np.flatnonzero(last_coefs > 1e-12)
        candidates = (
            active_final
            if len(active_final) > 0
            else np.flatnonzero(~np.isinf(entry_step))
        )
        if len(candidates) == 0:
            raise PreprocessingValidationError(
                "ELASTICNET no seleccionó ninguna feature con coeficiente distinto de cero."
            )
        ordered = sorted(
            (int(j) for j in candidates),
            key=lambda j: (
                entry_step[j],
                -round(float(entry_mag[j]), 9),
                -round(float(last_coefs[j]), 9),
            ),
        )
        chosen_nc = ordered[: min(k_target, len(ordered))]
        self.selected_indices_ = sorted(int(nonconstant[j]) for j in chosen_nc)
        self.n_nonzero_candidates_ = int(len(candidates))

        full_w = np.zeros(n_features, dtype=float)
        full_w[nonconstant] = w
        self.selector_ = SimpleNamespace(
            coef_=full_w.reshape(1, -1),
            intercept_=np.array([b], dtype=float),
            l1_ratio=float(self.l1_ratio),
            lambda_=float(last_lam),
        )

    def fit(self, X: np.ndarray, y: np.ndarray) -> "FeatureSelector":
        """Fit selection on exactly the population supplied by the route."""
        self.fallback_used_ = False
        self.fallback_c_ = None
        self.fallback_l1_ratio_ = None
        self.lasso_converged_ = None
        self.lasso_max_n_iter_ = None
        self.l1_ratio_used_ = None
        self.penalized_converged_ = None
        self.penalized_max_n_iter_ = None
        self.penalized_max_kkt_residual_ = None
        self.mi_strategy_used_ = None
        self.mi_n_bins_used_ = None
        self.mi_miller_madow_used_ = None
        self.mi_n_eff_ = None
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        if X.ndim != 2 or y.ndim != 1 or len(X) != len(y) or X.shape[1] == 0:
            raise PreprocessingValidationError("X/y inválidos para selección de features.")
        if not np.all(np.isfinite(X)) or set(np.unique(y)) != {0, 1}:
            raise PreprocessingValidationError(
                "La selección requiere datos finitos y etiquetas binarias con ambas clases."
            )
        if self.k < 1:
            raise PreprocessingValidationError("k debe ser un entero positivo.")
        _, unique_row_idx = np.unique(X, axis=0, return_index=True)
        self.duplicate_row_fraction_ = float(1.0 - (len(unique_row_idx) / float(len(X))))
        n_features = X.shape[1]
        k_actual = min(self.k, n_features)
        self.n_features_in_ = int(n_features)

        if self.method == "ANOVA":
            self._fit_anova(X, y, k_actual)
        elif self.method in ["MI", "MUTUALINFO", "MUTUAL_INFORMATION"]:
            self._fit_mi(X, y, k_actual)
        elif self.method == "LASSO":
            self._fit_lasso(X, y, k_actual)
        elif self.method == "ELASTICNET":
            self._fit_elasticnet(X, y, k_actual)
        else:
            raise ValueError(
                f"Método de selección no soportado: '{self.method}'. "
                "Use ANOVA, MI, LASSO o ELASTICNET."
            )

        self.effective_k_ = int(len(self.selected_indices_))
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.selector_ is None or self.n_features_in_ is None:
            raise RuntimeError("El selector no ha sido ajustado (fit) antes de transform.")
        X_arr = np.asarray(X, dtype=float)
        if X_arr.ndim != 2 or X_arr.shape[1] != self.n_features_in_:
            raise PreprocessingValidationError(
                "El número de features en transform no coincide con fit."
            )
        return X_arr[:, self.selected_indices_]

    def get_selected_indices(self) -> List[int]:
        """Retorna la lista de índices (columna) seleccionados por el método."""
        return list(self.selected_indices_)


def compute_jaccard_similarity(selected_e1: Union[List[int], Set[int]],
                               selected_e2: Union[List[int], Set[int]]) -> float:
    """
    Calcula el índice de similitud de Jaccard entre los conjuntos de variables
    seleccionados en el pliegue exterior bajo la Ruta E1 vs. la Ruta E2:
        J(S_E1, S_E2) = |S_E1 inter S_E2| / |S_E1 union S_E2|
    """
    def normalize(value):
        return value.strip().casefold() if isinstance(value, str) else value

    set_e1 = {normalize(value) for value in selected_e1}
    set_e2 = {normalize(value) for value in selected_e2}

    union = set_e1.union(set_e2)
    if not union:
        return 1.0  # Si ambos seleccionaron 0 características

    intersection = set_e1.intersection(set_e2)
    return round(len(intersection) / len(union), 6)


def compute_fold_selection_stability(
    selected_per_fold: Sequence[Sequence[int]],
    n_features: int,
) -> Dict[str, float]:
    """Compute cross-fold Jaccard and chance-corrected Nogueira (2018) stability."""
    if isinstance(n_features, bool) or not isinstance(n_features, int) or n_features < 1:
        raise ValueError("n_features debe ser un entero positivo.")
    m_folds = len(selected_per_fold)
    if m_folds < 2:
        raise ValueError("La estabilidad entre pliegues requiere al menos 2 pliegues.")

    Z = np.zeros((m_folds, n_features), dtype=float)
    fold_sets: List[Set[int]] = []
    for fold_idx, raw_indices in enumerate(selected_per_fold):
        seen: Set[int] = set()
        for idx in raw_indices:
            if (
                isinstance(idx, bool)
                or not isinstance(idx, (int, np.integer))
                or int(idx) < 0
                or int(idx) >= n_features
            ):
                raise ValueError(
                    f"Índice de feature inválido {idx!r} en el pliegue {fold_idx} para n_features={n_features}."
                )
            idx_int = int(idx)
            if idx_int in seen:
                raise ValueError(
                    f"Índice de feature duplicado {idx_int} en el pliegue {fold_idx}."
                )
            seen.add(idx_int)
        if seen:
            Z[fold_idx, list(seen)] = 1.0
        fold_sets.append(seen)

    pairwise_jaccards = [
        compute_jaccard_similarity(fold_sets[i], fold_sets[j])
        for i in range(m_folds)
        for j in range(i + 1, m_folds)
    ]

    p_hat = np.mean(Z, axis=0)
    s2_j = (m_folds / (m_folds - 1.0)) * p_hat * (1.0 - p_hat)
    k_bar = float(np.sum(p_hat))
    denom = (k_bar / n_features) * (1.0 - k_bar / n_features)
    if denom <= 1e-15:
        nogueira = 1.0 if float(np.sum(s2_j)) <= 1e-15 else 0.0
    else:
        nogueira = float(np.clip(1.0 - (float(np.mean(s2_j)) / denom), -1.0, 1.0))

    return {
        "n_folds": int(m_folds),
        "n_features": int(n_features),
        "mean_effective_k": float(np.mean(np.sum(Z, axis=1))),
        "std_effective_k": float(np.std(np.sum(Z, axis=1), ddof=1)),
        "mean_pairwise_jaccard": float(np.mean(pairwise_jaccards)),
        "std_pairwise_jaccard": (
            float(np.std(pairwise_jaccards, ddof=1)) if len(pairwise_jaccards) > 1 else 0.0
        ),
        "nogueira_stability": round(nogueira, 6),
    }
