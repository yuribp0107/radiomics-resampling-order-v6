"""
Módulo de inferencia confirmatoria formal mediante pruebas TOST (Two-One-Sided Tests).
Evalúa si el intervalo de confianza del diferencial de rendimiento pareado (Delta)
cae por completo dentro del margen de equivalencia preestablecido [-delta, +delta].
"""

import numpy as np
from scipy import stats
from typing import Any, Dict, Sequence

def perform_tost_equivalence(
    deltas: Sequence[float], margin: float = 0.01, alpha: float = 0.05
) -> Dict[str, Any]:
    """
    Ejecuta el contraste TOST para H0: |Delta| >= margin vs Ha: |Delta| < margin.

    Retorna:
    - mean_delta: diferencial medio
    - se_delta: error estándar de la media del diferencial
    - ci_lower, ci_upper: intervalo de confianza al (1 - 2*alpha)*100% (ej. 90% para alpha=0.05)
    - p_lower: p-valor de la prueba t unilateral inferior (H01: Delta <= -margin)
    - p_upper: p-valor de la prueba t unilateral superior (H02: Delta >= margin)
    - p_tost: p-valor final TOST = max(p_lower, p_upper)
    - is_equivalent: True si y sólo si el intervalo de confianza está 100% dentro de [-margin, +margin]
    """
    deltas_arr = np.asarray(deltas, dtype=float)
    if deltas_arr.ndim != 1:
        raise ValueError("deltas debe ser un vector unidimensional de diferencias pareadas.")
    if not np.all(np.isfinite(deltas_arr)):
        raise ValueError("deltas no puede contener NaN ni valores infinitos.")
    if isinstance(margin, bool) or not np.isfinite(margin) or margin <= 0:
        raise ValueError("margin debe ser un número finito estrictamente positivo.")
    if isinstance(alpha, bool) or not np.isfinite(alpha) or not 0 < alpha < 0.5:
        raise ValueError("alpha debe cumplir 0 < alpha < 0.5.")
    n = len(deltas_arr)

    if n < 2:
        raise ValueError("Se necesitan al menos 2 unidades experimentales independientes para TOST.")

    mean_delta = float(np.mean(deltas_arr))
    std_delta = float(np.std(deltas_arr, ddof=1))
    se_delta = std_delta / np.sqrt(n)

    # Pruebas unilaterales T de Student con df = n - 1
    df = n - 1

    # H01: mean <= -margin  --->  T = (mean - (-margin)) / SE
    t_lower = (mean_delta + margin) / se_delta if se_delta > 0 else np.inf
    p_lower = 1.0 - stats.t.cdf(t_lower, df) if se_delta > 0 else (0.0 if mean_delta > -margin else 1.0)

    # H02: mean >= margin  --->  T = (mean - margin) / SE
    t_upper = (mean_delta - margin) / se_delta if se_delta > 0 else -np.inf
    p_upper = stats.t.cdf(t_upper, df) if se_delta > 0 else (0.0 if mean_delta < margin else 1.0)

    p_tost = float(max(p_lower, p_upper))

    # Intervalo de confianza de equivalencia TOST al (1 - 2*alpha)
    t_crit = stats.t.ppf(1.0 - alpha, df)
    ci_lower = float(mean_delta - t_crit * se_delta)
    ci_upper = float(mean_delta + t_crit * se_delta)

    # En los límites exactos no se rechaza H0; TOST requiere contención estricta.
    is_equivalent = bool(
        ci_lower > -margin
        and ci_upper < margin
        and p_lower < alpha
        and p_upper < alpha
    )

    return {
        "mean_delta": mean_delta,
        "std_delta": std_delta,
        "se_delta": se_delta,
        "degrees_of_freedom": df,
        "t_lower": float(t_lower) if se_delta > 0 else None,
        "t_upper": float(t_upper) if se_delta > 0 else None,
        "p_lower": float(p_lower),
        "p_upper": float(p_upper),
        "ci_lower": ci_lower,
        "ci_upper": ci_upper,
        "p_value_tost": p_tost,
        "is_equivalent": is_equivalent,
        "margin_delta": margin,
        "alpha": alpha,
        "confidence_level": 1.0 - 2.0 * alpha,
        "n_observations": n,
        "degenerate_variance": bool(se_delta == 0.0),
    }
