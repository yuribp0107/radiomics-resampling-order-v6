"""
Módulo de cálculo de métricas y agregación Out-Of-Fold (OOF).
Calcula discriminación ponderada por pliegue (invariante a escala/desplazamiento entre folds)
y métricas completas de calibración sobre predicciones OOF concatenadas.
"""

import hashlib
import json
import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import brentq, minimize
from scipy.special import expit
from sklearn.metrics import average_precision_score, roc_auc_score, brier_score_loss, log_loss

from ..scientific_contract import improvement_delta


def _validate_binary_probs(y_true: np.ndarray, probs: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    y_arr = np.asarray(y_true)
    p_arr = np.asarray(probs, dtype=float)
    if y_arr.ndim != 1 or p_arr.ndim != 1 or len(y_arr) != len(p_arr) or len(y_arr) == 0:
        raise ValueError("y_true y probs deben ser vectores no vacíos de igual longitud.")
    if not set(np.unique(y_arr)).issubset({0, 1}) or len(np.unique(y_arr)) != 2:
        raise ValueError("Las métricas requieren etiquetas binarias 0/1 con ambas clases presentes.")
    if not np.all(np.isfinite(p_arr)) or np.any((p_arr < 0.0) | (p_arr > 1.0)):
        raise ValueError("Las probabilidades de calibración deben ser finitas y pertenecer a [0, 1].")
    return y_arr, p_arr


def compute_expected_calibration_error(
    y_true: np.ndarray,
    probs: np.ndarray,
    n_bins: int = 10,
    strategy: str = "uniform",
) -> float:
    """Calcula el Expected Calibration Error (ECE) con bins uniformes o por cuantiles."""
    y_true = np.asarray(y_true)
    probs = np.asarray(probs, dtype=float)
    if y_true.ndim != 1 or probs.ndim != 1 or len(y_true) != len(probs) or len(y_true) == 0:
        raise ValueError("y_true y probs deben ser vectores no vacíos de igual longitud.")
    if n_bins < 1:
        raise ValueError("n_bins debe ser un entero positivo.")
    if strategy not in {"uniform", "quantile"}:
        raise ValueError("strategy debe ser 'uniform' o 'quantile'.")
    if not np.all(np.isfinite(probs)) or np.any((probs < 0.0) | (probs > 1.0)):
        raise ValueError("Las probabilidades de calibración deben ser finitas y pertenecer a [0, 1].")

    if strategy == "uniform":
        bin_boundaries = np.linspace(0.0, 1.0, n_bins + 1)
    else:
        bin_boundaries = np.unique(np.quantile(probs, np.linspace(0.0, 1.0, n_bins + 1)))
        if len(bin_boundaries) < 2:
            return float(abs(np.mean(y_true) - np.mean(probs)))

    ece = 0.0
    n_edges = len(bin_boundaries)
    for i in range(n_edges - 1):
        if i < n_edges - 2:
            in_bin = (probs >= bin_boundaries[i]) & (probs < bin_boundaries[i + 1])
        else:
            in_bin = (probs >= bin_boundaries[i]) & (probs <= bin_boundaries[i + 1])
        prop_in_bin = float(np.mean(in_bin))
        if prop_in_bin > 0.0:
            accuracy_in_bin = float(np.mean(y_true[in_bin]))
            avg_confidence_in_bin = float(np.mean(probs[in_bin]))
            ece += abs(accuracy_in_bin - avg_confidence_in_bin) * prop_in_bin

    return float(ece)


def compute_brier_skill_score(y_true: np.ndarray, probs: np.ndarray) -> float:
    """Calcula el Brier Skill Score (BSS = 1 - Brier / (p * (1 - p)))."""
    y_arr, p_arr = _validate_binary_probs(y_true, probs)
    prevalence = float(np.mean(y_arr))
    brier_null = prevalence * (1.0 - prevalence)
    brier = float(brier_score_loss(y_arr, p_arr))
    return float(1.0 - brier / brier_null)


def compute_calibration_intercept_and_slope(
    y_true: np.ndarray,
    probs: np.ndarray,
    *,
    return_diagnostics: bool = False,
) -> Any:
    """Calcula Calibration-in-the-Large (CITL) y Calibration Slope sin penalización L2."""
    y_arr, p_arr = _validate_binary_probs(y_true, probs)
    y_float = y_arr.astype(float)
    clipped = np.clip(p_arr, 1e-6, 1.0 - 1e-6)
    logits = np.log(clipped / (1.0 - clipped))
    target_sum = float(np.sum(y_float))

    def citl_residual(alpha: float) -> float:
        return float(np.sum(expit(alpha + logits)) - target_sum)

    low_val = citl_residual(-20.0)
    high_val = citl_residual(20.0)
    if low_val * high_val <= 0.0:
        citl = float(brentq(citl_residual, -20.0, 20.0))
        citl_status = "VALID"
        citl_bound_saturated = False
    else:
        citl = float("nan")
        citl_status = "BOUND_SATURATED"
        citl_bound_saturated = True

    if float(np.std(logits)) <= 1e-12:
        slope = float("nan")
        diag = {
            "converged": False,
            "slope_bound_saturated": False,
            "cal_slope_status": "CONSTANT_PREDICTIONS",
            "citl_status": citl_status,
            "citl_bound_saturated": citl_bound_saturated,
        }
        return (citl, slope, diag) if return_diagnostics else (citl, slope)

    def nll_and_grad(params: np.ndarray) -> Tuple[float, np.ndarray]:
        a, b = float(params[0]), float(params[1])
        linear = a + b * logits
        pred = expit(linear)
        loss = float(np.sum(np.logaddexp(0.0, linear) - y_float * linear))
        diff = pred - y_float
        grad = np.array([float(np.sum(diff)), float(np.dot(diff, logits))], dtype=float)
        return loss, grad

    bounds = [(-20.0, 20.0), (-20.0, 20.0)]
    init_a = citl if np.isfinite(citl) else 0.0
    res = minimize(
        nll_and_grad,
        x0=np.array([init_a, 1.0], dtype=float),
        jac=True,
        method="L-BFGS-B",
        bounds=bounds,
    )
    if not res.success or not np.all(np.isfinite(res.x)):
        res = minimize(
            nll_and_grad,
            x0=np.array([init_a, 0.0], dtype=float),
            jac=True,
            method="L-BFGS-B",
            bounds=bounds,
        )
    converged = bool(res.success and np.all(np.isfinite(res.x)))
    if not converged:
        slope = float("nan")
        slope_bound_saturated = False
        cal_slope_status = "NON_CONVERGENT"
    else:
        raw_slope = float(res.x[1])
        slope_bound_saturated = bool(abs(raw_slope) >= 19.99)
        if slope_bound_saturated:
            slope = float("nan")
            cal_slope_status = "SEPARATION_BOUND_SATURATED"
        else:
            slope = raw_slope
            cal_slope_status = "VALID"
    diag = {
        "converged": converged,
        "slope_bound_saturated": slope_bound_saturated,
        "cal_slope_status": cal_slope_status,
        "citl_status": citl_status,
        "citl_bound_saturated": citl_bound_saturated,
    }
    if return_diagnostics:
        return citl, slope, diag
    return citl, slope


def compute_stratos_ridge_calibration_slope(
    y_true: np.ndarray,
    probs: np.ndarray,
    *,
    ridge_lambda: float = 0.10,
) -> Tuple[float, Dict[str, Any]]:
    """Compute STRATOS L2-regularized calibration slope shrinking beta_1 toward 1.0."""
    y_arr, p_arr = _validate_binary_probs(y_true, probs)
    if (
        isinstance(ridge_lambda, bool)
        or not isinstance(ridge_lambda, (int, float))
        or not math.isfinite(float(ridge_lambda))
        or float(ridge_lambda) <= 0.0
    ):
        raise ValueError("ridge_lambda debe ser un número finito positivo.")
    lam = float(ridge_lambda)
    y_float = y_arr.astype(float)
    clipped = np.clip(p_arr, 1e-6, 1.0 - 1e-6)
    logits = np.log(clipped / (1.0 - clipped))
    if float(np.std(logits)) <= 1e-12:
        return (
            float("nan"),
            {
                "converged": False,
                "status": "CONSTANT_PREDICTIONS",
                "ridge_lambda": lam,
            },
        )

    def nll_and_grad(params: np.ndarray) -> Tuple[float, np.ndarray]:
        a, b = float(params[0]), float(params[1])
        linear = a + b * logits
        pred = expit(linear)
        penalty = 0.5 * lam * (b - 1.0) ** 2
        loss = float(np.sum(np.logaddexp(0.0, linear) - y_float * linear) + penalty)
        diff = pred - y_float
        grad = np.array(
            [
                float(np.sum(diff)),
                float(np.dot(diff, logits) + lam * (b - 1.0)),
            ],
            dtype=float,
        )
        return loss, grad

    bounds = [(-20.0, 20.0), (-20.0, 20.0)]
    res = minimize(
        nll_and_grad,
        x0=np.array([0.0, 1.0], dtype=float),
        jac=True,
        method="L-BFGS-B",
        bounds=bounds,
    )
    if not res.success or not np.all(np.isfinite(res.x)):
        res = minimize(
            nll_and_grad,
            x0=np.array([0.0, 0.0], dtype=float),
            jac=True,
            method="L-BFGS-B",
            bounds=bounds,
        )
    converged = bool(res.success and np.all(np.isfinite(res.x)))
    if not converged:
        return (
            float("nan"),
            {
                "converged": False,
                "status": "NON_CONVERGENT",
                "ridge_lambda": lam,
            },
        )
    raw_slope = float(res.x[1])
    if abs(raw_slope) >= 19.99:
        return (
            float("nan"),
            {
                "converged": True,
                "status": "BOUND_SATURATED",
                "ridge_lambda": lam,
            },
        )
    return (
        raw_slope,
        {
            "converged": True,
            "status": "VALID_STRATOS_RIDGE_L2",
            "ridge_lambda": lam,
        },
    )


def _finite_or_none(value: float) -> Optional[float]:
    return float(value) if np.isfinite(value) else None


def _compute_calibration_suite(y_true: np.ndarray, cal_probs: np.ndarray) -> Dict[str, Any]:
    brier_post = float(brier_score_loss(y_true, cal_probs))
    bss_post = compute_brier_skill_score(y_true, cal_probs)
    logloss_post = float(log_loss(y_true, np.clip(cal_probs, 1e-6, 1 - 1e-6)))
    ece_post = compute_expected_calibration_error(y_true, cal_probs, n_bins=10, strategy="uniform")
    ece_quantile_post = compute_expected_calibration_error(
        y_true, cal_probs, n_bins=5, strategy="quantile"
    )
    citl_post, cal_slope_post, slope_diag = compute_calibration_intercept_and_slope(
        y_true, cal_probs, return_diagnostics=True
    )
    n_pos = int(np.sum(np.asarray(y_true) == 1))
    mle_unstable = (
        (not np.isfinite(cal_slope_post))
        or abs(float(cal_slope_post)) > 5.0
        or n_pos < 20
    )
    slope_ridge, ridge_diag = compute_stratos_ridge_calibration_slope(
        y_true, cal_probs, ridge_lambda=0.10
    )
    used_ridge = bool(mle_unstable and np.isfinite(slope_ridge))
    rec_slope = (
        _finite_or_none(slope_ridge) if mle_unstable else _finite_or_none(cal_slope_post)
    )
    if used_ridge:
        stratos_status = "VALID_STRATOS_RIDGE_L2"
    elif (not mle_unstable) and np.isfinite(cal_slope_post):
        stratos_status = "VALID_MLE"
    else:
        stratos_status = str(ridge_diag["status"])
    return {
        "brier_postcal": brier_post,
        "bss_postcal": bss_post,
        "logloss_postcal": logloss_post,
        "ece_postcal": ece_post,
        "ece_quantile_postcal": ece_quantile_post,
        "citl_postcal": _finite_or_none(citl_post),
        "citl_status": str(slope_diag["citl_status"]),
        "citl_bound_saturated": bool(slope_diag["citl_bound_saturated"]),
        "cal_slope_postcal": _finite_or_none(cal_slope_post),
        "cal_slope_status": str(slope_diag["cal_slope_status"]),
        "cal_slope_converged": bool(slope_diag["converged"]),
        "cal_slope_bound_saturated": bool(slope_diag["slope_bound_saturated"]),
        "cal_slope_stratos_ridge": _finite_or_none(slope_ridge),
        "cal_slope_stratos_ridge_status": str(ridge_diag["status"]),
        "cal_slope_stratos_used_ridge": used_ridge,
        "cal_slope_stratos_recommended": rec_slope,
        "cal_slope_stratos_status": stratos_status,
    }


def compute_metrics(y_true: np.ndarray, raw_scores: np.ndarray, cal_probs: np.ndarray) -> Dict[str, Any]:
    """
    Calcula el conjunto estricto de métricas separando discriminación (pre-score)
    y calibración (post-score calibrado).
    """
    y_true = np.asarray(y_true)
    raw_scores = np.asarray(raw_scores, dtype=float)
    cal_probs = np.asarray(cal_probs, dtype=float)
    arrays = (y_true, raw_scores, cal_probs)
    if any(array.ndim != 1 for array in arrays) or len({len(array) for array in arrays}) != 1 or len(y_true) == 0:
        raise ValueError("y_true, raw_scores y cal_probs deben ser vectores no vacíos de igual longitud.")
    if not set(np.unique(y_true)).issubset({0, 1}) or len(np.unique(y_true)) != 2:
        raise ValueError("Las métricas OOF requieren etiquetas binarias 0/1 y ambas clases presentes.")
    if not np.all(np.isfinite(raw_scores)):
        raise ValueError("Los scores de discriminación deben ser finitos.")
    if not np.all(np.isfinite(cal_probs)) or np.any((cal_probs < 0.0) | (cal_probs > 1.0)):
        raise ValueError("Las probabilidades calibradas deben ser finitas y pertenecer a [0, 1].")

    auprc_pre = float(average_precision_score(y_true, raw_scores))
    rocauc_pre = float(roc_auc_score(y_true, raw_scores))
    prevalence = float(np.mean(y_true == 1))
    minority_prevalence = float(min(prevalence, 1.0 - prevalence))
    positive_is_minority = bool(prevalence <= 0.5 + 1e-12)
    auprc_minority_precal = (
        auprc_pre
        if positive_is_minority
        else float(average_precision_score(1 - y_true, -raw_scores))
    )
    auprc_precal_lift = float(auprc_pre / prevalence)
    calibration = _compute_calibration_suite(y_true, cal_probs)
    return {
        "prevalence": prevalence,
        "minority_prevalence": minority_prevalence,
        "positive_is_minority": positive_is_minority,
        "auprc_precal": auprc_pre,
        "auprc_precal_lift": auprc_precal_lift,
        "auprc_minority_precal": auprc_minority_precal,
        "rocauc_precal": rocauc_pre,
        **calibration,
    }


def expected_random_average_precision(n_pos: int, n_total: int) -> float:
    """Compute exact expected Average Precision under uniform random ranking without ties."""
    if isinstance(n_pos, bool) or isinstance(n_total, bool):
        raise ValueError("n_pos y n_total deben ser enteros.")
    m_pos = int(n_pos)
    m_tot = int(n_total)
    if m_tot < 2 or m_pos < 1 or m_pos >= m_tot:
        raise ValueError("Se requiere 1 <= n_pos < n_total y n_total >= 2.")
    harmonic_m = sum(1.0 / float(k) for k in range(1, m_tot + 1))
    if m_pos == 1:
        return float(harmonic_m / float(m_tot))
    term1 = float(m_pos - 1) / float(m_tot)
    term2 = harmonic_m / float(m_tot)
    term3 = (float(m_pos - 1) * (harmonic_m - 1.0)) / float(m_tot * (m_tot - 1))
    return float(term1 + term2 - term3)


def compute_fold_aware_ranking_metrics(
    y_true: np.ndarray,
    raw_scores: np.ndarray,
    outer_folds: np.ndarray,
) -> Dict[str, Any]:
    """
    Calcula discriminación pre-calibración por pliegue exterior (ponderada por positivos/pares)
    sin calibración, garantizando invarianza ante escala/desplazamiento entre folds.
    """
    y_true = np.asarray(y_true)
    raw_scores = np.asarray(raw_scores, dtype=float)
    folds = np.asarray(outer_folds)
    arrays = (y_true, raw_scores, folds)
    if (
        any(array.ndim != 1 for array in arrays)
        or len({len(array) for array in arrays}) != 1
        or len(y_true) == 0
    ):
        raise ValueError(
            "y_true, raw_scores y outer_folds deben ser vectores de igual longitud."
        )
    if not np.issubdtype(folds.dtype, np.integer):
        raise ValueError("outer_folds debe ser un vector entero.")
    if not set(np.unique(y_true)).issubset({0, 1}) or len(np.unique(y_true)) != 2:
        raise ValueError(
            "Las métricas OOF requieren etiquetas binarias 0/1 y ambas clases presentes."
        )
    if not np.all(np.isfinite(raw_scores)):
        raise ValueError("Los scores de discriminación deben ser finitos.")

    fold_aps: List[float] = []
    fold_rand_aps: List[float] = []
    ap_weights: List[int] = []
    fold_neg_aps: List[float] = []
    neg_ap_weights: List[int] = []
    fold_aucs: List[float] = []
    auc_weights: List[int] = []
    for fold in np.unique(folds):
        mask = folds == fold
        y_fold = y_true[mask]
        raw_fold = raw_scores[mask]
        if set(np.unique(y_fold)) != {0, 1}:
            raise ValueError(
                f"El pliegue OOF {int(fold)} no contiene ambas clases 0 y 1 para discriminación."
            )
        n_pos = int(np.sum(y_fold == 1))
        n_neg = int(np.sum(y_fold == 0))
        fold_aps.append(float(average_precision_score(y_fold, raw_fold)))
        fold_rand_aps.append(expected_random_average_precision(n_pos, len(y_fold)))
        ap_weights.append(n_pos)
        fold_neg_aps.append(float(average_precision_score(1 - y_fold, -raw_fold)))
        neg_ap_weights.append(n_neg)
        fold_aucs.append(float(roc_auc_score(y_fold, raw_fold)))
        auc_weights.append(n_pos * n_neg)

    auprc_pre = float(np.average(fold_aps, weights=ap_weights))
    expected_random_finite = float(np.average(fold_rand_aps, weights=ap_weights))
    rocauc_pre = float(np.average(fold_aucs, weights=auc_weights))
    prevalence = float(np.mean(y_true == 1))
    minority_prevalence = float(min(prevalence, 1.0 - prevalence))
    positive_is_minority = bool(prevalence <= 0.5 + 1e-12)
    auprc_minority_precal = (
        auprc_pre
        if positive_is_minority
        else float(np.average(fold_neg_aps, weights=neg_ap_weights))
    )
    auprc_precal_lift = float(auprc_pre / prevalence)
    auprc_precal_finite_lift = float(auprc_pre / expected_random_finite)
    auprc_precal_norm = float((auprc_pre - prevalence) / (1.0 - prevalence))
    return {
        "prevalence": prevalence,
        "minority_prevalence": minority_prevalence,
        "positive_is_minority": positive_is_minority,
        "auprc_precal": auprc_pre,
        "auprc_precal_lift": auprc_precal_lift,
        "expected_random_auprc_finite": expected_random_finite,
        "auprc_precal_finite_lift": auprc_precal_finite_lift,
        "auprc_precal_norm": auprc_precal_norm,
        "auprc_minority_precal": auprc_minority_precal,
        "rocauc_precal": rocauc_pre,
    }


def compute_fold_aware_oof_metrics(
    y_true: np.ndarray,
    raw_scores: np.ndarray,
    cal_probs: np.ndarray,
    outer_folds: np.ndarray,
) -> Dict[str, Any]:
    """
    Calcula discriminación pre-calibración por pliegue exterior (ponderada por positivos/pares)
    para garantizar invarianza ante escala/desplazamiento de decision_function entre folds,
    y calcula calibración sobre las probabilidades OOF concatenadas.
    """
    y_true = np.asarray(y_true)
    raw_scores = np.asarray(raw_scores, dtype=float)
    cal_probs = np.asarray(cal_probs, dtype=float)
    folds = np.asarray(outer_folds)
    arrays = (y_true, raw_scores, cal_probs, folds)
    if any(array.ndim != 1 for array in arrays) or len({len(array) for array in arrays}) != 1 or len(y_true) == 0:
        raise ValueError("y_true, raw_scores, cal_probs y outer_folds deben ser vectores de igual longitud.")
    if not np.all(np.isfinite(cal_probs)) or np.any((cal_probs < 0.0) | (cal_probs > 1.0)):
        raise ValueError("Las probabilidades calibradas deben ser finitas y pertenecer a [0, 1].")

    ranking = compute_fold_aware_ranking_metrics(y_true, raw_scores, folds)
    auprc_pre = float(ranking["auprc_precal"])
    calibration = _compute_calibration_suite(y_true, cal_probs)
    auprc_cal_concat = float(average_precision_score(y_true, cal_probs))
    auprc_precal_minus_cal = float(auprc_pre - auprc_cal_concat)
    return {
        **ranking,
        "auprc_cal_concatenated": auprc_cal_concat,
        "auprc_precal_minus_cal": auprc_precal_minus_cal,
        **calibration,
    }


def require_identical_baseline_digests(
    bundles: Sequence[Mapping[str, Any]],
) -> str:
    """Fail closed before reusing R0 results from multiple sampler bundles."""
    if len(bundles) < 2:
        raise ValueError("La reutilización baseline requiere al menos dos bundles.")
    digests = []
    for position, bundle in enumerate(bundles):
        digest = bundle.get("baseline_digest_sha256")
        if (
            not isinstance(digest, str)
            or len(digest) != 64
            or any(character not in "0123456789abcdef" for character in digest)
        ):
            raise ValueError(f"Bundle {position} carece de un digest baseline SHA-256 válido.")
        digests.append(digest)
    if len(set(digests)) != 1:
        raise ValueError("Los bundles de samplers no tienen resultados R0 idénticos.")
    return digests[0]


_ALWAYS_FINITE_ROUTE_METRICS = (
    "prevalence",
    "minority_prevalence",
    "auprc_precal",
    "auprc_precal_lift",
    "auprc_minority_precal",
    "rocauc_precal",
    "auprc_cal_concatenated",
    "auprc_precal_minus_cal",
    "brier_postcal",
    "bss_postcal",
    "logloss_postcal",
    "ece_postcal",
    "ece_quantile_postcal",
)
_BOOL_RATE_ROUTE_METRICS = (
    "positive_is_minority",
    "cal_slope_converged",
    "cal_slope_bound_saturated",
    "citl_bound_saturated",
)
_SECONDARY_CALIBRATION_KEYS = (
    "brier_postcal",
    "bss_postcal",
    "logloss_postcal",
    "ece_postcal",
    "ece_quantile_postcal",
    "citl_postcal",
    "citl_mean_valid",
    "citl_status",
    "citl_valid_repeats",
    "citl_total_repeats",
    "citl_missing_repeats",
    "citl_invalid_reasons",
    "citl_bound_saturated",
    "cal_slope_postcal",
    "cal_slope_mean_valid",
    "cal_slope_status",
    "cal_slope_valid_repeats",
    "cal_slope_total_repeats",
    "cal_slope_missing_repeats",
    "cal_slope_invalid_reasons",
    "cal_slope_converged",
    "cal_slope_bound_saturated",
)


def _summarize_diagnostic_repeat_series(
    repeats: Sequence[Mapping[str, Any]],
    prefix: str,
    value_key: str,
    status_key: str,
    out_value_key: Optional[str] = None,
) -> Dict[str, Any]:
    """Summarize diagnostic calibration slope/CITL across repeats without silent zero-imputation."""
    total_repeats = len(repeats)
    valid_values: List[float] = []
    invalid_reasons: Dict[str, int] = {}
    for row in repeats:
        raw_val = row.get(value_key)
        status = str(row.get(status_key, "UNKNOWN"))
        if raw_val is not None and np.isfinite(float(raw_val)):
            valid_values.append(float(raw_val))
        else:
            reason = status if status != "VALID" else "NON_FINITE"
            invalid_reasons[reason] = invalid_reasons.get(reason, 0) + 1
    n_valid = len(valid_values)
    if n_valid == total_repeats and not invalid_reasons:
        agg_status = "VALID"
    elif n_valid > 0:
        agg_status = "PARTIAL_VALID"
    else:
        agg_status = "ALL_REPEATS_INVALID"
    dest_key = out_value_key or value_key
    return {
        dest_key: float(np.median(valid_values)) if valid_values else None,
        f"{prefix}_mean_valid": float(np.mean(valid_values)) if valid_values else None,
        f"{prefix}_valid_repeats": n_valid,
        f"{prefix}_total_repeats": total_repeats,
        f"{prefix}_missing_repeats": total_repeats - n_valid,
        status_key: agg_status,
        f"{prefix}_invalid_reasons": invalid_reasons,
    }


def _aggregate_route_repeats(repeats: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Aggregate repeat metrics while preserving diagnostic missingness without silent zeros."""
    aggregated: Dict[str, Any] = {
        metric: float(np.mean([row[metric] for row in repeats]))
        for metric in _ALWAYS_FINITE_ROUTE_METRICS
    }
    for key in _BOOL_RATE_ROUTE_METRICS:
        aggregated[key] = float(np.mean([1.0 if bool(row[key]) else 0.0 for row in repeats]))

    for prefix, value_key, status_key in (
        ("citl", "citl_postcal", "citl_status"),
        ("cal_slope", "cal_slope_postcal", "cal_slope_status"),
    ):
        aggregated.update(
            _summarize_diagnostic_repeat_series(repeats, prefix, value_key, status_key)
        )
    return aggregated


def _aggregate_calibration_repeats(repeats: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Aggregate secondary OOF calibration metrics (raw or prior-shift) across repeats."""
    key_map = (
        ("brier_postcal", "brier"),
        ("bss_postcal", "bss"),
        ("logloss_postcal", "logloss"),
        ("ece_postcal", "ece_uniform"),
        ("ece_quantile_postcal", "ece_quantile"),
    )
    aggregated: Dict[str, Any] = {
        out_k: float(np.mean([float(row[src_k]) for row in repeats]))
        for src_k, out_k in key_map
    }
    for key in ("cal_slope_converged", "cal_slope_bound_saturated", "citl_bound_saturated"):
        aggregated[key] = float(np.mean([1.0 if bool(row[key]) else 0.0 for row in repeats]))
    aggregated.update(
        _summarize_diagnostic_repeat_series(
            repeats, "citl", "citl_postcal", "citl_status", out_value_key="citl"
        )
    )
    aggregated.update(
        _summarize_diagnostic_repeat_series(
            repeats,
            "cal_slope",
            "cal_slope_postcal",
            "cal_slope_status",
            out_value_key="cal_slope",
        )
    )
    aggregated.update(
        _summarize_diagnostic_repeat_series(
            repeats,
            "cal_slope_stratos",
            "cal_slope_stratos_recommended",
            "cal_slope_stratos_status",
            out_value_key="cal_slope_stratos",
        )
    )
    aggregated["cal_slope_stratos_ridge_rate"] = float(
        np.mean([1.0 if bool(row.get("cal_slope_stratos_used_ridge")) else 0.0 for row in repeats])
    )
    ridge_vals = [
        float(row["cal_slope_stratos_ridge"])
        for row in repeats
        if row.get("cal_slope_stratos_ridge") is not None
        and np.isfinite(float(row["cal_slope_stratos_ridge"]))
    ]
    aggregated["cal_slope_stratos_ridge_median"] = (
        float(np.median(ridge_vals)) if ridge_vals else None
    )
    return aggregated


_ALWAYS_FINITE_RANKING_METRICS = (
    "prevalence",
    "minority_prevalence",
    "auprc_precal",
    "auprc_precal_lift",
    "expected_random_auprc_finite",
    "auprc_precal_finite_lift",
    "auprc_precal_norm",
    "auprc_minority_precal",
    "rocauc_precal",
)
_RANKING_BOOL_RATE_METRICS = ("positive_is_minority",)


def _aggregate_ranking_route_repeats(repeats: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Aggregate calibration-free ranking metrics across repeats."""
    aggregated: Dict[str, Any] = {
        metric: float(np.mean([row[metric] for row in repeats]))
        for metric in _ALWAYS_FINITE_RANKING_METRICS
    }
    for key in _RANKING_BOOL_RATE_METRICS:
        aggregated[key] = float(np.mean([1.0 if bool(row[key]) else 0.0 for row in repeats]))
    return aggregated


class ConcatenatedOOFAggregator:
    """
    Agregador Out-Of-Fold (OOF) por repetición, estrictamente calibration-free,
    que calcula discriminación pre-calibración ponderada por pliegue exterior
    (invariante ante escala/desplazamiento entre folds).
    """
    ALLOWED_ROUTES = ("R0_NONE", "R0_CW", "E1", "E2")

    def __init__(
        self,
        n_repeats: int = 5,
        n_samples: int = 0,
        routes: Sequence[str] = ("E1", "E2"),
    ):
        self.n_repeats = n_repeats
        self.n_samples = n_samples
        normalized_routes = tuple(str(route).upper() for route in routes)
        if (
            not normalized_routes
            or len(set(normalized_routes)) != len(normalized_routes)
            or set(normalized_routes).difference(self.ALLOWED_ROUTES)
        ):
            raise ValueError(
                "routes debe ser un subconjunto único de R0_NONE, R0_CW, E1 y E2."
            )
        if not {"E1", "E2"}.issubset(normalized_routes):
            raise ValueError("La agregación pareada requiere al menos E1 y E2.")
        self.routes = normalized_routes
        self.storage: Dict[
            str,
            Dict[
                int,
                List[
                    Tuple[
                        np.ndarray,
                        np.ndarray,
                        np.ndarray,
                        np.ndarray,
                        np.ndarray,
                    ]
                ],
            ],
        ] = {route: {r: [] for r in range(n_repeats)} for route in self.routes}

    def add_fold_prediction(
        self,
        route: str,
        repeat_idx: int,
        test_indices: np.ndarray,
        y_true_fold: np.ndarray,
        raw_scores_fold: np.ndarray,
        sample_ids_fold: Optional[np.ndarray] = None,
        outer_fold: Optional[int] = None,
    ) -> None:
        """Almacena las predicciones OOF crudas (calibration-free) de un pliegue exterior."""
        route_up = route.upper()
        if route_up not in self.storage:
            raise ValueError(
                f"Ruta desconocida: '{route}'. Rutas activas: {list(self.routes)}."
            )
        if repeat_idx not in self.storage[route_up]:
            raise ValueError(f"Repetición fuera de rango: {repeat_idx}.")

        test_indices = np.asarray(test_indices)
        y_true_fold = np.asarray(y_true_fold)
        raw_scores_fold = np.asarray(raw_scores_fold, dtype=float)
        sample_ids_fold = (
            np.asarray([f"index:{int(i)}" for i in test_indices], dtype=str)
            if sample_ids_fold is None
            else np.asarray(sample_ids_fold, dtype=str)
        )
        if outer_fold is None or isinstance(outer_fold, bool) or int(outer_fold) < 0:
            raise ValueError("outer_fold es obligatorio y debe ser un entero no negativo.")
        outer_folds = np.full(len(test_indices), int(outer_fold), dtype=int)
        arrays = (
            test_indices,
            y_true_fold,
            raw_scores_fold,
            sample_ids_fold,
            outer_folds,
        )
        if any(array.ndim != 1 for array in arrays) or len({len(array) for array in arrays}) != 1:
            raise ValueError("Los índices, etiquetas y scores OOF deben ser vectores de igual longitud.")
        if len(test_indices) == 0:
            raise ValueError("No se admite un pliegue OOF vacío.")
        if not np.issubdtype(test_indices.dtype, np.integer):
            raise ValueError("Los índices OOF deben ser enteros.")
        if np.any(test_indices < 0) or np.any(test_indices >= self.n_samples):
            raise ValueError("Los índices OOF están fuera del rango del dataset.")
        if set(np.unique(y_true_fold)).difference({0, 1}):
            raise ValueError("Las etiquetas OOF deben estar codificadas como 0/1.")
        if not np.all(np.isfinite(raw_scores_fold)):
            raise ValueError("Los scores OOF deben ser finitos.")
        if any(not value.strip() for value in sample_ids_fold):
            raise ValueError("Los identificadores OOF no pueden estar vacíos.")
        existing = [item[0] for item in self.storage[route_up][repeat_idx]]
        existing_indices = np.concatenate(existing) if existing else np.array([], dtype=int)
        if len(np.unique(test_indices)) != len(test_indices) or np.intersect1d(existing_indices, test_indices).size:
            raise ValueError(f"Predicciones OOF duplicadas para ruta {route_up}, repetición {repeat_idx}.")
        existing_ids = [item[3] for item in self.storage[route_up][repeat_idx]]
        existing_ids_array = np.concatenate(existing_ids) if existing_ids else np.array([], dtype=str)
        if len(np.unique(sample_ids_fold)) != len(sample_ids_fold) or np.intersect1d(existing_ids_array, sample_ids_fold).size:
            raise ValueError(f"Identificadores OOF duplicados para ruta {route_up}, repetición {repeat_idx}.")

        self.storage[route_up][repeat_idx].append(tuple(array.copy() for array in arrays))

    def _concatenate_repeat(
        self, route: str, repeat_idx: int
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        route_up = route.upper()
        if route_up not in self.storage or repeat_idx not in self.storage[route_up]:
            raise ValueError(f"Ruta o repetición inválida: {route}, {repeat_idx}.")
        folds_data = self.storage[route_up][repeat_idx]
        if not folds_data:
            raise ValueError(f"No hay predicciones OOF almacenadas para ruta '{route}' en repetición {repeat_idx}.")

        all_indices = np.concatenate([fold[0] for fold in folds_data])
        if len(all_indices) != self.n_samples or not np.array_equal(np.sort(all_indices), np.arange(self.n_samples)):
            raise ValueError(
                f"Cobertura OOF incompleta o duplicada para ruta {route_up}, repetición {repeat_idx}: "
                f"se esperaban {self.n_samples} índices únicos."
            )
        sort_order = np.argsort(all_indices)
        return (
            all_indices[sort_order],
            np.concatenate([fold[1] for fold in folds_data])[sort_order],
            np.concatenate([fold[2] for fold in folds_data])[sort_order],
            np.concatenate([fold[3] for fold in folds_data])[sort_order],
            np.concatenate([fold[4] for fold in folds_data])[sort_order],
        )

    def compute_repeat_oof_metrics(self, route: str, repeat_idx: int) -> Dict[str, Any]:
        """Reconstituye la repetición r y computa discriminación ponderada por pliegue."""
        _, y_sorted, raw_sorted, _, folds_sorted = self._concatenate_repeat(
            route, repeat_idx
        )
        return compute_fold_aware_ranking_metrics(y_sorted, raw_sorted, folds_sorted)

    def compute_paired_deltas(self) -> Dict[str, Any]:
        """Validate exact parity, then compute calibration-free route metrics and contrasts."""
        metrics_per_repeat: Dict[str, List[Dict[str, Any]]] = {
            route: [] for route in self.routes
        }
        reference_route = self.routes[0]
        for repeat in range(self.n_repeats):
            reference = self._concatenate_repeat(reference_route, repeat)
            for route in self.routes:
                observed = self._concatenate_repeat(route, repeat)
                if any(
                    not np.array_equal(reference[position], observed[position])
                    for position in (0, 1, 3, 4)
                ):
                    raise ValueError(
                        "Las rutas no tienen exactamente los mismos identificadores, "
                        f"índices, folds y etiquetas OOF en repetición {repeat}: "
                        f"{reference_route} != {route}."
                    )
                metrics_per_repeat[route].append(
                    self.compute_repeat_oof_metrics(route, repeat)
                )

        route_metrics = {
            route: _aggregate_ranking_route_repeats(repeats)
            for route, repeats in metrics_per_repeat.items()
        }
        e1_auprc = [row["auprc_precal"] for row in metrics_per_repeat["E1"]]
        e2_auprc = [row["auprc_precal"] for row in metrics_per_repeat["E2"]]
        auprc_deltas = [right - left for left, right in zip(e1_auprc, e2_auprc)]
        rocauc_deltas = [
            right["rocauc_precal"] - left["rocauc_precal"]
            for left, right in zip(metrics_per_repeat["E1"], metrics_per_repeat["E2"])
        ]
        result: Dict[str, Any] = {
            "Delta_AUPRC": float(np.mean(auprc_deltas)),
            "mean_delta_auprc": float(np.mean(auprc_deltas)),
            "std_delta_auprc": (
                float(np.std(auprc_deltas, ddof=1)) if len(auprc_deltas) > 1 else 0.0
            ),
            "mean_delta_rocauc": float(np.mean(rocauc_deltas)),
            "deltas_auprc_per_repeat": [float(value) for value in auprc_deltas],
            "e1_auprc_mean": float(np.mean(e1_auprc)),
            "e2_auprc_mean": float(np.mean(e2_auprc)),
            "primary_endpoint": "AUPRC_PRECAL_FOLD_WEIGHTED_OOF",
            "calibration_mode": "CALIBRATION_FREE",
            "route_metrics": route_metrics,
            "route_metrics_per_repeat": metrics_per_repeat,
        }
        contrasts: Dict[str, Tuple[str, str]] = {"E2-E1": ("E2", "E1")}
        if set(self.routes) == set(self.ALLOWED_ROUTES):
            contrasts.update(
                {
                    "E1-NONE": ("E1", "R0_NONE"),
                    "E2-NONE": ("E2", "R0_NONE"),
                    "CW-NONE": ("R0_CW", "R0_NONE"),
                    "E1-CW": ("E1", "R0_CW"),
                    "E2-CW": ("E2", "R0_CW"),
                }
            )
            result["baseline_digest_sha256"] = self.compute_baseline_digest()

        metric_to_contract = (
            ("auprc_precal", "AUPRC"),
            ("rocauc_precal", "AUC"),
        )
        descriptive: Dict[str, Dict[str, Any]] = {}
        for label, (intervention, reference_name) in contrasts.items():
            per_repeat = []
            for intervention_metrics, reference_metrics in zip(
                metrics_per_repeat[intervention], metrics_per_repeat[reference_name]
            ):
                per_repeat.append(
                    {
                        metric_key: improvement_delta(
                            contract_metric,
                            intervention_metrics[metric_key],
                            reference_metrics[metric_key],
                        )
                        for metric_key, contract_metric in metric_to_contract
                    }
                )
            descriptive[label] = {
                "positive_means": "INTERVENTION_IMPROVEMENT",
                "mean": {
                    metric: float(np.mean([row[metric] for row in per_repeat]))
                    for metric in per_repeat[0]
                },
                "per_repeat": per_repeat,
            }
        result["descriptive_contrasts"] = descriptive
        return result

    def compute_baseline_digest(self) -> str:
        """Digest canonical R0 predictions for safe comparison across sampler bundles."""
        if not {"R0_NONE", "R0_CW"}.issubset(self.routes):
            raise ValueError("El digest baseline requiere R0_NONE y R0_CW.")
        records = []
        for route in ("R0_NONE", "R0_CW"):
            for repeat in range(self.n_repeats):
                indices, labels, raw, ids, folds = self._concatenate_repeat(
                    route, repeat
                )
                for values in zip(indices, labels, raw, ids, folds):
                    index, label, raw_score, sample_id, fold = values
                    records.append(
                        {
                            "route": route,
                            "repeat": repeat,
                            "index": int(index),
                            "label": int(label),
                            "raw_hex": float(raw_score).hex(),
                            "sample_id": str(sample_id),
                            "outer_fold": int(fold),
                        }
                    )
        payload = json.dumps(records, separators=(",", ":"), sort_keys=True)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


FoldAwareOOFAggregator = ConcatenatedOOFAggregator


class SecondaryCalibrationOOFAggregator:
    """
    Secondary OOF calibration aggregator for probabilistic classifiers (e.g. LR, RF).
    Evaluates Brier, BSS, Log-Loss, ECE, CITL, and Calibration Slope on concatenated
    outer-OOF probabilities both raw and after fold-local analytic prior-shift adjustment.
    """

    ALLOWED_ROUTES = ("R0_NONE", "R0_CW", "E1", "E2")

    def __init__(
        self,
        n_repeats: int = 5,
        n_samples: int = 0,
        routes: Sequence[str] = ("R0_NONE", "R0_CW", "E1", "E2"),
    ) -> None:
        if isinstance(n_repeats, bool) or int(n_repeats) < 1:
            raise ValueError("n_repeats debe ser un entero positivo.")
        if isinstance(n_samples, bool) or int(n_samples) < 2:
            raise ValueError("n_samples debe ser un entero >= 2.")
        normalized_routes = tuple(str(route).upper() for route in routes)
        if (
            not normalized_routes
            or len(set(normalized_routes)) != len(normalized_routes)
            or set(normalized_routes).difference(self.ALLOWED_ROUTES)
        ):
            raise ValueError(
                "routes debe ser un subconjunto único de R0_NONE, R0_CW, E1 y E2."
            )
        self.n_repeats = int(n_repeats)
        self.n_samples = int(n_samples)
        self.routes = normalized_routes
        self.storage: Dict[
            str,
            Dict[int, List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]],
        ] = {route: {r: [] for r in range(self.n_repeats)} for route in self.routes}

    def add_fold_probabilities(
        self,
        route: str,
        repeat_idx: int,
        test_indices: np.ndarray,
        y_true_fold: np.ndarray,
        raw_probs_fold: np.ndarray,
        prior_shift_probs_fold: np.ndarray,
    ) -> None:
        """Store raw and fold-local prior-shift probabilities for one outer test fold."""
        route_up = str(route).upper()
        if route_up not in self.storage:
            raise ValueError(f"Ruta desconocida en calibración: '{route}'.")
        if repeat_idx not in self.storage[route_up]:
            raise ValueError(f"Repetición fuera de rango en calibración: {repeat_idx}.")

        idx_arr = np.asarray(test_indices)
        y_arr = np.asarray(y_true_fold)
        raw_arr = np.asarray(raw_probs_fold, dtype=float)
        ps_arr = np.asarray(prior_shift_probs_fold, dtype=float)
        arrays = (idx_arr, y_arr, raw_arr, ps_arr)
        if any(a.ndim != 1 for a in arrays) or len({len(a) for a in arrays}) != 1 or len(idx_arr) == 0:
            raise ValueError("Los vectores de calibración OOF deben ser 1D no vacíos de igual longitud.")
        if not np.issubdtype(idx_arr.dtype, np.integer):
            raise ValueError("test_indices debe ser un vector entero.")
        if np.any(idx_arr < 0) or np.any(idx_arr >= self.n_samples):
            raise ValueError("test_indices fuera del rango del dataset.")
        if set(np.unique(y_arr)).difference({0, 1}):
            raise ValueError("y_true_fold debe ser binario 0/1.")
        for label, vec in (("raw_probs_fold", raw_arr), ("prior_shift_probs_fold", ps_arr)):
            if not np.all(np.isfinite(vec)) or np.any((vec < 0.0) | (vec > 1.0)):
                raise ValueError(f"{label} debe contener valores finitos en [0, 1].")
        existing = [item[0] for item in self.storage[route_up][repeat_idx]]
        existing_indices = np.concatenate(existing) if existing else np.array([], dtype=int)
        if len(np.unique(idx_arr)) != len(idx_arr) or np.intersect1d(existing_indices, idx_arr).size:
            raise ValueError(f"Probabilidades OOF duplicadas para ruta {route_up}, repetición {repeat_idx}.")
        self.storage[route_up][repeat_idx].append(tuple(arr.copy() for arr in arrays))

    def _concatenate_repeat(
        self, route: str, repeat_idx: int
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        folds_data = self.storage[route][repeat_idx]
        if not folds_data:
            raise ValueError(f"Sin probabilidades OOF para ruta {route}, repetición {repeat_idx}.")
        all_idx = np.concatenate([f[0] for f in folds_data])
        if len(all_idx) != self.n_samples or not np.array_equal(np.sort(all_idx), np.arange(self.n_samples)):
            raise ValueError(
                f"Cobertura incompleta de probabilidades OOF para ruta {route}, repetición {repeat_idx}."
            )
        order = np.argsort(all_idx)
        return (
            all_idx[order],
            np.concatenate([f[1] for f in folds_data])[order],
            np.concatenate([f[2] for f in folds_data])[order],
            np.concatenate([f[3] for f in folds_data])[order],
        )

    def compute_summary(self) -> Dict[str, Any]:
        """Compute raw and prior-shift OOF calibration summaries and paired route contrasts."""
        route_entries: Dict[str, Dict[str, Any]] = {}
        for route in self.routes:
            raw_repeats: List[Dict[str, Any]] = []
            ps_repeats: List[Dict[str, Any]] = []
            for rep in range(self.n_repeats):
                _, y_sorted, raw_sorted, ps_sorted = self._concatenate_repeat(route, rep)
                raw_repeats.append(_compute_calibration_suite(y_sorted, raw_sorted))
                ps_repeats.append(_compute_calibration_suite(y_sorted, ps_sorted))
            raw_agg = _aggregate_calibration_repeats(raw_repeats)
            ps_agg = _aggregate_calibration_repeats(ps_repeats)
            abs_citl_red: Optional[float] = None
            if raw_agg["citl"] is not None and ps_agg["citl"] is not None:
                abs_citl_red = float(abs(raw_agg["citl"]) - abs(ps_agg["citl"]))
            route_entries[route] = {
                "raw": raw_agg,
                "prior_shift": ps_agg,
                "recalibration_gain_bss": float(ps_agg["bss"] - raw_agg["bss"]),
                "recalibration_gain_brier": float(raw_agg["brier"] - ps_agg["brier"]),
                "recalibration_abs_citl_reduction": abs_citl_red,
            }

        if "R0_NONE" in route_entries:
            base_raw = route_entries["R0_NONE"]["raw"]
            base_ps = route_entries["R0_NONE"]["prior_shift"]
            for entry in route_entries.values():
                for mode_key, base_m in (("raw", base_raw), ("prior_shift", base_ps)):
                    m = entry[mode_key]
                    entry[f"delta_brier_vs_r0_none_{mode_key}"] = float(m["brier"] - base_m["brier"])
                    entry[f"delta_bss_vs_r0_none_{mode_key}"] = float(m["bss"] - base_m["bss"])
                    entry[f"delta_abs_citl_vs_r0_none_{mode_key}"] = (
                        float(abs(m["citl"]) - abs(base_m["citl"]))
                        if m["citl"] is not None and base_m["citl"] is not None
                        else None
                    )

        contrast_defs: Dict[str, Tuple[str, str]] = {}
        if {"E1", "E2"}.issubset(route_entries):
            contrast_defs["E2-E1"] = ("E2", "E1")
        if {"R0_NONE", "E1", "E2"}.issubset(route_entries):
            contrast_defs["E1-NONE"] = ("E1", "R0_NONE")
            contrast_defs["E2-NONE"] = ("E2", "R0_NONE")
        if {"R0_NONE", "R0_CW"}.issubset(route_entries):
            contrast_defs["CW-NONE"] = ("R0_CW", "R0_NONE")
        if {"R0_CW", "E1", "E2"}.issubset(route_entries):
            contrast_defs["E1-CW"] = ("E1", "R0_CW")
            contrast_defs["E2-CW"] = ("E2", "R0_CW")

        contrasts: Dict[str, Dict[str, Any]] = {}
        for label, (interv_r, ref_r) in contrast_defs.items():
            c_entry: Dict[str, Any] = {}
            for mode_key in ("raw", "prior_shift"):
                im = route_entries[interv_r][mode_key]
                rm = route_entries[ref_r][mode_key]
                c_entry[mode_key] = {
                    "delta_brier_improvement": improvement_delta("BRIER", im["brier"], rm["brier"]),
                    "delta_brier_diff": float(im["brier"] - rm["brier"]),
                    "delta_bss": improvement_delta("BSS", im["bss"], rm["bss"]),
                    "delta_logloss_improvement": improvement_delta("LOG_LOSS", im["logloss"], rm["logloss"]),
                    "delta_ece_quantile_improvement": improvement_delta(
                        "ECE_QUANTILE", im["ece_quantile"], rm["ece_quantile"]
                    ),
                    "delta_abs_citl_diff": (
                        float(abs(im["citl"]) - abs(rm["citl"]))
                        if im["citl"] is not None and rm["citl"] is not None
                        else None
                    ),
                }
            contrasts[label] = c_entry

        return {
            "applicable": True,
            "reason": None,
            "n_repeats": int(self.n_repeats),
            "n_samples": int(self.n_samples),
            "routes": route_entries,
            "contrasts": contrasts,
        }


def _validate_bootstrap_args(
    y_true: np.ndarray,
    cal_probs: Optional[np.ndarray],
    *,
    outer_folds: Optional[np.ndarray],
    groups: Optional[Sequence[str]],
    n_bootstrap: int,
    alpha: float,
) -> Tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray]]:
    if cal_probs is not None:
        y_arr, p_arr = _validate_binary_probs(y_true, cal_probs)
    else:
        y_arr = np.asarray(y_true)
        if y_arr.ndim != 1 or len(y_arr) == 0:
            raise ValueError("y_true debe ser un vector no vacío.")
        if not set(np.unique(y_arr)).issubset({0, 1}) or len(np.unique(y_arr)) != 2:
            raise ValueError("Las métricas requieren etiquetas binarias 0/1 con ambas clases presentes.")
        p_arr = None
    folds_arr: Optional[np.ndarray] = None
    if outer_folds is not None:
        folds_arr = np.asarray(outer_folds)
        if folds_arr.ndim != 1 or len(folds_arr) != len(y_arr) or not np.issubdtype(folds_arr.dtype, np.integer):
            raise ValueError("outer_folds debe ser un vector entero 1D de igual longitud que y_true.")
    groups_arr: Optional[np.ndarray] = None
    if groups is not None:
        raw_groups = np.asarray(groups, dtype=str)
        if raw_groups.ndim != 1 or len(raw_groups) != len(y_arr):
            raise ValueError("groups debe ser un vector 1D de igual longitud que y_true.")
        groups_arr = np.asarray([value.strip() for value in raw_groups], dtype=str)
        if any(not value for value in groups_arr):
            raise ValueError("groups no admite identificadores vacíos.")
    if isinstance(n_bootstrap, bool) or not isinstance(n_bootstrap, int) or n_bootstrap < 100:
        raise ValueError("n_bootstrap debe ser un entero >= 100.")
    if isinstance(alpha, bool) or not np.isfinite(float(alpha)) or not 0.0 < float(alpha) < 0.5:
        raise ValueError("alpha debe cumplir 0 < alpha < 0.5.")
    return y_arr, p_arr, folds_arr, groups_arr


def _validate_raw_vector(raw_scores: np.ndarray, expected_len: int, name: str = "raw_scores") -> np.ndarray:
    raw_arr = np.asarray(raw_scores, dtype=float)
    if raw_arr.ndim != 1 or len(raw_arr) != expected_len or not np.all(np.isfinite(raw_arr)):
        raise ValueError(f"{name} debe ser un vector 1D finito de longitud {expected_len}.")
    return raw_arr


def _prepare_oof_bootstrap_sampler(
    y_arr: np.ndarray,
    groups_arr: Optional[np.ndarray],
    seed: int,
    folds_arr: Optional[np.ndarray] = None,
):
    rng = np.random.default_rng(int(seed))
    if groups_arr is None:
        if folds_arr is not None:
            unique_folds = np.unique(folds_arr)
            fold_strata: List[Tuple[np.ndarray, np.ndarray]] = []
            for fold in unique_folds:
                mask = folds_arr == fold
                fold_strata.append(
                    (
                        np.flatnonzero(mask & (y_arr == 1)),
                        np.flatnonzero(mask & (y_arr == 0)),
                    )
                )
            if fold_strata and all(len(p) >= 1 and len(n) >= 1 for p, n in fold_strata):
                def draw_within_fold_stratified() -> np.ndarray:
                    parts: List[np.ndarray] = []
                    for pos_f, neg_f in fold_strata:
                        parts.append(rng.choice(pos_f, size=len(pos_f), replace=True))
                        parts.append(rng.choice(neg_f, size=len(neg_f), replace=True))
                    return np.concatenate(parts)

                return "stratified_bootstrap", draw_within_fold_stratified, "within_outer_fold"

        pos_idx = np.flatnonzero(y_arr == 1)
        neg_idx = np.flatnonzero(y_arr == 0)

        def draw_stratified() -> np.ndarray:
            p_draw = rng.choice(pos_idx, size=len(pos_idx), replace=True)
            n_draw = rng.choice(neg_idx, size=len(neg_idx), replace=True)
            return np.concatenate([p_draw, n_draw])

        return "stratified_bootstrap", draw_stratified, "global"

    _, group_inv = np.unique(groups_arr, return_inverse=True)
    n_groups = int(np.max(group_inv)) + 1
    clusters = [np.flatnonzero(group_inv == g) for g in range(n_groups)]
    is_pure = all(len(np.unique(y_arr[idx])) == 1 for idx in clusters)

    if folds_arr is not None and all(len(np.unique(folds_arr[idx])) == 1 for idx in clusters):
        unique_folds = np.unique(folds_arr)
        fold_clusters: Dict[int, List[np.ndarray]] = {int(f): [] for f in unique_folds}
        for idx in clusters:
            fold_clusters[int(folds_arr[idx[0]])].append(idx)
        if is_pure:
            fold_pure_clusters: List[Tuple[List[np.ndarray], List[np.ndarray]]] = []
            for f in unique_folds:
                c_list = fold_clusters[int(f)]
                pos_c_f = [idx for idx in c_list if int(y_arr[idx[0]]) == 1]
                neg_c_f = [idx for idx in c_list if int(y_arr[idx[0]]) == 0]
                fold_pure_clusters.append((pos_c_f, neg_c_f))
            if fold_pure_clusters and all(
                pos_c_f and neg_c_f for pos_c_f, neg_c_f in fold_pure_clusters
            ):
                def draw_within_fold_stratified_cluster() -> np.ndarray:
                    parts: List[np.ndarray] = []
                    for pos_c_f, neg_c_f in fold_pure_clusters:
                        p_sel = rng.integers(0, len(pos_c_f), size=len(pos_c_f))
                        n_sel = rng.integers(0, len(neg_c_f), size=len(neg_c_f))
                        parts.extend(pos_c_f[int(i)] for i in p_sel)
                        parts.extend(neg_c_f[int(i)] for i in n_sel)
                    return np.concatenate(parts)

                return (
                    "stratified_patient_cluster_bootstrap",
                    draw_within_fold_stratified_cluster,
                    "within_outer_fold",
                )
        else:
            fold_cluster_lists = [fold_clusters[int(f)] for f in unique_folds]
            if fold_cluster_lists and all(len(c_list) >= 1 for c_list in fold_cluster_lists):
                def draw_within_fold_cluster() -> np.ndarray:
                    parts: List[np.ndarray] = []
                    for c_list in fold_cluster_lists:
                        sel = rng.integers(0, len(c_list), size=len(c_list))
                        parts.extend(c_list[int(i)] for i in sel)
                    return np.concatenate(parts)

                return "patient_cluster_bootstrap", draw_within_fold_cluster, "within_outer_fold"

    if is_pure:
        pos_clusters = [idx for idx in clusters if int(y_arr[idx[0]]) == 1]
        neg_clusters = [idx for idx in clusters if int(y_arr[idx[0]]) == 0]
        if pos_clusters and neg_clusters:
            n_pos_c = len(pos_clusters)
            n_neg_c = len(neg_clusters)

            def draw_stratified_cluster() -> np.ndarray:
                p_sel = rng.integers(0, n_pos_c, size=n_pos_c)
                n_sel = rng.integers(0, n_neg_c, size=n_neg_c)
                parts = [pos_clusters[int(i)] for i in p_sel] + [neg_clusters[int(i)] for i in n_sel]
                return np.concatenate(parts)

            return "stratified_patient_cluster_bootstrap", draw_stratified_cluster, "global"

    def draw_cluster() -> np.ndarray:
        sel = rng.integers(0, n_groups, size=n_groups)
        return np.concatenate([clusters[int(i)] for i in sel])

    return "patient_cluster_bootstrap", draw_cluster, "global"


def _fast_binary_ap_and_auc(y_vec: np.ndarray, scores_vec: np.ndarray) -> Tuple[float, float]:
    """Exact pure-NumPy average precision (step) and ROC-AUC (trapezoid), tie-aware."""
    order = np.argsort(-scores_vec, kind="mergesort")
    y_s = y_vec[order]
    s_s = scores_vec[order]
    distinct = np.flatnonzero(np.diff(s_s) != 0)
    idx = np.append(distinct, len(s_s) - 1)
    tps = np.cumsum(y_s, dtype=float)[idx]
    n_pos = float(tps[-1])
    n_neg = float(len(y_s)) - n_pos
    if n_pos <= 0.0 or n_neg <= 0.0:
        return (
            float(average_precision_score(y_vec, scores_vec)),
            float(roc_auc_score(y_vec, scores_vec)),
        )
    fps = (idx + 1.0) - tps
    prec = tps / (idx + 1.0)
    prev_tps = np.empty_like(tps)
    prev_tps[0] = 0.0
    prev_tps[1:] = tps[:-1]
    ap = float(np.sum(((tps - prev_tps) / n_pos) * prec))
    prev_fps = np.empty_like(fps)
    prev_fps[0] = 0.0
    prev_fps[1:] = fps[:-1]
    auc = float(np.sum(((fps - prev_fps) / n_neg) * ((tps + prev_tps) / (2.0 * n_pos))))
    return ap, auc


def _fast_calibration_slope(y_arr: np.ndarray, probs: np.ndarray) -> float:
    """Fast damped Newton-Raphson logistic calibration slope with scipy L-BFGS-B fallback."""
    clipped = np.clip(probs, 1e-6, 1.0 - 1e-6)
    logits = np.log(clipped / (1.0 - clipped))
    if float(np.std(logits)) <= 1e-12:
        return float("nan")
    y_f = y_arr.astype(float, copy=False)
    a, b = 0.0, 1.0
    for _ in range(25):
        lin = np.clip(a + b * logits, -30.0, 30.0)
        pr = expit(lin)
        w = pr * (1.0 - pr)
        r = y_f - pr
        g0 = float(np.sum(r))
        g1 = float(np.dot(r, logits))
        h00 = float(np.sum(w))
        h01 = float(np.dot(w, logits))
        h11 = float(np.dot(w, logits * logits))
        det = h00 * h11 - h01 * h01
        if det <= 1e-15 or not np.isfinite(det):
            break
        da = (h11 * g0 - h01 * g1) / det
        db = (-h01 * g0 + h00 * g1) / det
        step = max(abs(da), abs(db))
        if step > 5.0:
            scale = 5.0 / step
            da *= scale
            db *= scale
        a += da
        b += db
        if abs(a) >= 19.99 or abs(b) >= 19.99:
            break
        if max(abs(da), abs(db)) < 1e-7:
            return float(b)
    _, sl = compute_calibration_intercept_and_slope(y_arr, probs)
    return float(sl)


def _compute_discrimination_for_sample(
    y_vec: np.ndarray,
    raw_vec: np.ndarray,
    folds_vec: Optional[np.ndarray],
    expected_folds: Optional[np.ndarray] = None,
) -> Tuple[float, float]:
    if folds_vec is None:
        return _fast_binary_ap_and_auc(y_vec, raw_vec)
    target_folds = (
        np.asarray(expected_folds)
        if expected_folds is not None
        else np.unique(folds_vec)
    )
    if len(target_folds) == 0:
        return float("nan"), float("nan")
    fold_aps: List[float] = []
    ap_weights: List[int] = []
    fold_aucs: List[float] = []
    auc_weights: List[int] = []
    for fold in target_folds:
        mask = folds_vec == fold
        if not np.any(mask):
            return float("nan"), float("nan")
        y_f = y_vec[mask]
        if set(np.unique(y_f)) != {0, 1}:
            return float("nan"), float("nan")
        raw_f = raw_vec[mask]
        n_pos = int(np.sum(y_f == 1))
        n_neg = int(np.sum(y_f == 0))
        ap_f, auc_f = _fast_binary_ap_and_auc(y_f, raw_f)
        fold_aps.append(ap_f)
        ap_weights.append(n_pos)
        fold_aucs.append(auc_f)
        auc_weights.append(n_pos * n_neg)
    return (
        float(np.average(fold_aps, weights=ap_weights)),
        float(np.average(fold_aucs, weights=auc_weights)),
    )


def _finite_quantile_ci(values: Sequence[float], alpha: float) -> Optional[List[float]]:
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if len(arr) < 2:
        return None
    lo, hi = np.quantile(arr, [alpha / 2.0, 1.0 - alpha / 2.0])
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return None
    return [float(lo), float(hi)]


def compute_oof_bootstrap_cis(
    y_true: np.ndarray,
    raw_scores: np.ndarray,
    cal_probs: Optional[np.ndarray] = None,
    *,
    outer_folds: Optional[np.ndarray] = None,
    groups: Optional[Sequence[str]] = None,
    n_bootstrap: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
) -> Dict[str, Any]:
    """Compute stratified or patient-cluster bootstrap confidence intervals on OOF predictions."""
    y_arr, p_arr, folds_arr, groups_arr = _validate_bootstrap_args(
        y_true,
        cal_probs,
        outer_folds=outer_folds,
        groups=groups,
        n_bootstrap=n_bootstrap,
        alpha=alpha,
    )
    raw_arr = _validate_raw_vector(raw_scores, len(y_arr), "raw_scores")
    method, draw_fn, resampling_scope = _prepare_oof_bootstrap_sampler(
        y_arr, groups_arr, seed, folds_arr=folds_arr
    )
    expected_folds = np.unique(folds_arr) if folds_arr is not None else None

    samples: Dict[str, List[float]] = {
        "auprc_precal": [],
        "rocauc_precal": [],
    }
    if p_arr is not None:
        samples.update(
            {
                "brier_postcal": [],
                "bss_postcal": [],
                "logloss_postcal": [],
                "cal_slope_postcal": [],
            }
        )
    valid_draws = 0
    dropped_fold_draws = 0
    for _ in range(n_bootstrap):
        idx = draw_fn()
        y_b = y_arr[idx]
        if set(np.unique(y_b)) != {0, 1}:
            dropped_fold_draws += 1
            continue
        raw_b = raw_arr[idx]
        folds_b = folds_arr[idx] if folds_arr is not None else None
        ap_b, auc_b = _compute_discrimination_for_sample(
            y_b, raw_b, folds_b, expected_folds=expected_folds
        )
        if not (np.isfinite(ap_b) and np.isfinite(auc_b)):
            dropped_fold_draws += 1
            continue
        valid_draws += 1
        samples["auprc_precal"].append(ap_b)
        samples["rocauc_precal"].append(auc_b)
        if p_arr is not None:
            cal_b = p_arr[idx]
            brier_b = float(np.mean((cal_b - y_b) ** 2))
            prev_b = float(np.mean(y_b))
            bss_b = float(1.0 - brier_b / (prev_b * (1.0 - prev_b)))
            p_clip = np.clip(cal_b, 1e-6, 1.0 - 1e-6)
            logloss_b = float(-np.mean(y_b * np.log(p_clip) + (1.0 - y_b) * np.log(1.0 - p_clip)))
            slope_b = _fast_calibration_slope(y_b, cal_b)
            samples["brier_postcal"].append(brier_b)
            samples["bss_postcal"].append(bss_b)
            samples["logloss_postcal"].append(logloss_b)
            if np.isfinite(slope_b):
                samples["cal_slope_postcal"].append(float(slope_b))

    metrics_out = {
        key: {
            "ci": _finite_quantile_ci(vals, alpha),
            "valid_draws": int(sum(1 for v in vals if np.isfinite(v))),
        }
        for key, vals in samples.items()
    }
    drop_rate = float(dropped_fold_draws / n_bootstrap)
    return {
        "method": method,
        "resampling_scope": resampling_scope,
        "n_bootstrap": int(n_bootstrap),
        "valid_draws": int(valid_draws),
        "dropped_fold_draws": int(dropped_fold_draws),
        "dropped_fold_draw_rate": drop_rate,
        "high_drop_rate_warning": bool(drop_rate > 0.05),
        "confidence_level": float(1.0 - alpha),
        "metrics": metrics_out,
    }


def compute_paired_oof_bootstrap_delta(
    y_true: np.ndarray,
    raw_a: np.ndarray,
    raw_b: np.ndarray,
    cal_a: Optional[np.ndarray] = None,
    cal_b: Optional[np.ndarray] = None,
    *,
    outer_folds: Optional[np.ndarray] = None,
    groups: Optional[Sequence[str]] = None,
    n_bootstrap: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
) -> Dict[str, Any]:
    """Compute paired bootstrap CIs and empirical two-sided p-values for (B minus A)."""
    if (cal_a is None) != (cal_b is None):
        raise ValueError("cal_a y cal_b deben suministrarse juntos o ambos como None.")
    y_arr, p_a, folds_arr, groups_arr = _validate_bootstrap_args(
        y_true,
        cal_a,
        outer_folds=outer_folds,
        groups=groups,
        n_bootstrap=n_bootstrap,
        alpha=alpha,
    )
    p_b: Optional[np.ndarray] = None
    if cal_b is not None:
        _, p_b = _validate_binary_probs(y_arr, cal_b)
        if len(p_b) != len(y_arr):
            raise ValueError("cal_b debe tener la misma longitud que y_true.")
    r_a = _validate_raw_vector(raw_a, len(y_arr), "raw_a")
    r_b = _validate_raw_vector(raw_b, len(y_arr), "raw_b")

    expected_folds = np.unique(folds_arr) if folds_arr is not None else None
    ap_a_pt, auc_a_pt = _compute_discrimination_for_sample(
        y_arr, r_a, folds_arr, expected_folds=expected_folds
    )
    ap_b_pt, auc_b_pt = _compute_discrimination_for_sample(
        y_arr, r_b, folds_arr, expected_folds=expected_folds
    )
    point_estimates: Dict[str, float] = {
        "delta_auprc_precal": float(ap_b_pt - ap_a_pt),
        "delta_rocauc_precal": float(auc_b_pt - auc_a_pt),
    }
    if p_a is not None and p_b is not None:
        brier_a_pt = float(brier_score_loss(y_arr, p_a))
        brier_b_pt = float(brier_score_loss(y_arr, p_b))
        point_estimates["delta_brier_postcal"] = float(brier_b_pt - brier_a_pt)

    method, draw_fn, resampling_scope = _prepare_oof_bootstrap_sampler(
        y_arr, groups_arr, seed, folds_arr=folds_arr
    )
    boot_deltas: Dict[str, List[float]] = {key: [] for key in point_estimates}
    valid_draws = 0
    dropped_fold_draws = 0
    for _ in range(n_bootstrap):
        idx = draw_fn()
        y_s = y_arr[idx]
        if set(np.unique(y_s)) != {0, 1}:
            dropped_fold_draws += 1
            continue
        folds_s = folds_arr[idx] if folds_arr is not None else None
        ap_a_s, auc_a_s = _compute_discrimination_for_sample(
            y_s, r_a[idx], folds_s, expected_folds=expected_folds
        )
        ap_b_s, auc_b_s = _compute_discrimination_for_sample(
            y_s, r_b[idx], folds_s, expected_folds=expected_folds
        )
        if not (
            np.isfinite(ap_a_s)
            and np.isfinite(auc_a_s)
            and np.isfinite(ap_b_s)
            and np.isfinite(auc_b_s)
        ):
            dropped_fold_draws += 1
            continue
        valid_draws += 1
        boot_deltas["delta_auprc_precal"].append(float(ap_b_s - ap_a_s))
        boot_deltas["delta_rocauc_precal"].append(float(auc_b_s - auc_a_s))
        if p_a is not None and p_b is not None:
            brier_a_s = float(np.mean((p_a[idx] - y_s) ** 2))
            brier_b_s = float(np.mean((p_b[idx] - y_s) ** 2))
            boot_deltas["delta_brier_postcal"].append(float(brier_b_s - brier_a_s))

    deltas_out: Dict[str, Dict[str, Any]] = {}
    for key, est_val in point_estimates.items():
        d_arr = np.asarray(boot_deltas[key], dtype=float)
        d_arr = d_arr[np.isfinite(d_arr)]
        ci = _finite_quantile_ci(d_arr, alpha)
        if len(d_arr) >= 1:
            n_le = float(np.sum(d_arr <= 0.0))
            n_ge = float(np.sum(d_arr >= 0.0))
            p_val: Optional[float] = float(
                min(1.0, (2.0 * (1.0 + min(n_le, n_ge))) / (len(d_arr) + 1.0))
            )
        else:
            p_val = None
        deltas_out[key] = {
            "estimate": est_val,
            "ci": ci,
            "p_value": p_val,
            "valid_draws": int(len(d_arr)),
        }

    drop_rate = float(dropped_fold_draws / n_bootstrap)
    return {
        "method": method,
        "resampling_scope": resampling_scope,
        "n_bootstrap": int(n_bootstrap),
        "valid_draws": int(valid_draws),
        "dropped_fold_draws": int(dropped_fold_draws),
        "dropped_fold_draw_rate": drop_rate,
        "high_drop_rate_warning": bool(drop_rate > 0.05),
        "confidence_level": float(1.0 - alpha),
        "deltas": deltas_out,
    }
