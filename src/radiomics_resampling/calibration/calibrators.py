"""
Módulo de calibración post-score con protección para muestras pequeñas (n_pos < 30).
Separación estricta entre scores pre-calibración (para discriminación)
y probabilidades calibradas (para Brier Score / Log-Loss).
"""

from dataclasses import dataclass
import math
from typing import Any, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import brier_score_loss
from ..utils.hpc_logger import IsotonicForbiddenError


class CalibrationFitError(RuntimeError):
    """Raised when leakage-safe score calibration cannot be completed."""


def apply_prior_shift_calibration(
    probs: np.ndarray,
    pi_train: float,
    pi_real: float,
) -> np.ndarray:
    """Apply analytic Saerens / Dal Pozzolo et al. (2015) prior-shift adjustment."""
    arr = np.asarray(probs, dtype=float)
    if arr.ndim != 1 or len(arr) == 0 or not np.all(np.isfinite(arr)):
        raise ValueError("probs debe ser un vector 1D no vacío de valores finitos.")
    pi_tr = float(pi_train)
    pi_re = float(pi_real)
    if (
        not math.isfinite(pi_tr)
        or not math.isfinite(pi_re)
        or not (0.0 < pi_tr < 1.0)
        or not (0.0 < pi_re < 1.0)
    ):
        raise ValueError("pi_train y pi_real deben ser frecuencias finitas en (0, 1).")
    clipped = np.clip(arr, 1e-6, 1.0 - 1e-6)
    shift = math.log(pi_re / (1.0 - pi_re)) - math.log(pi_tr / (1.0 - pi_tr))
    return np.asarray(expit(logit(clipped) + shift), dtype=float)


@dataclass(frozen=True)
class _PriorShiftMapping:
    """Prior-shift recalibration mapping from resampled prior to real cohort prior."""

    pi_train: float
    pi_real: float
    input_is_probability: bool = True

    def predict(self, scores: np.ndarray) -> np.ndarray:
        arr = np.asarray(scores, dtype=float)
        probs = arr if self.input_is_probability else expit(np.clip(arr, -50.0, 50.0))
        return apply_prior_shift_calibration(probs, self.pi_train, self.pi_real)


@dataclass(frozen=True)
class _PlattSigmoidMapping:
    """Affine-scale-invariant Platt sigmoid mapping on raw or logit scores."""

    slope: float
    intercept: float
    mean: float
    scale: float
    input_is_probability: bool = False

    @staticmethod
    def _to_decision_space(scores: np.ndarray, input_is_probability: bool) -> np.ndarray:
        arr = np.asarray(scores, dtype=float)
        if input_is_probability:
            clipped = np.clip(arr, 1e-6, 1.0 - 1e-6)
            return np.asarray(logit(clipped), dtype=float)
        return arr

    @classmethod
    def fit(
        cls,
        scores: np.ndarray,
        y: np.ndarray,
        *,
        input_is_probability: bool = False,
        slope_l2: float = 0.01,
    ) -> "_PlattSigmoidMapping":
        x = cls._to_decision_space(scores, input_is_probability)
        y_float = np.asarray(y, dtype=float)
        n_pos = float(np.sum(y_float == 1.0))
        n_neg = float(np.sum(y_float == 0.0))
        if n_pos <= 0.0 or n_neg <= 0.0:
            raise CalibrationFitError("Platt scaling requiere ambas clases en entrenamiento.")
        mu = float(np.mean(x))
        sd = float(np.std(x))
        prior_logit = float(np.log((n_pos + 1.0) / (n_neg + 1.0)))
        if not np.isfinite(sd) or sd <= 1e-15:
            return cls(
                slope=0.0,
                intercept=prior_logit,
                mean=mu,
                scale=1.0,
                input_is_probability=input_is_probability,
            )
        z = (x - mu) / sd
        prior_logit_mle = float(np.log(n_pos / n_neg))

        def nll_and_grad(params: np.ndarray) -> Tuple[float, np.ndarray]:
            a, b = float(params[0]), float(params[1])
            logits = a * z + b
            probs = expit(logits)
            loss = float(
                np.sum(np.logaddexp(0.0, logits) - y_float * logits)
                + 0.5 * slope_l2 * a * a
            )
            diff = probs - y_float
            grad = np.array(
                [float(np.dot(diff, z) + slope_l2 * a), float(np.sum(diff))],
                dtype=float,
            )
            return loss, grad

        x0 = np.array([1.0, prior_logit_mle], dtype=float)
        bounds = [(0.0, 50.0), (-50.0, 50.0)]
        res = minimize(
            nll_and_grad,
            x0=x0,
            jac=True,
            method="L-BFGS-B",
            bounds=bounds,
            options={"ftol": 1e-12, "gtol": 1e-8},
        )
        if not res.success or not np.all(np.isfinite(res.x)):
            res_fallback = minimize(
                nll_and_grad,
                x0=np.array([0.0, prior_logit_mle], dtype=float),
                jac=True,
                method="L-BFGS-B",
                bounds=bounds,
                options={"ftol": 1e-12, "gtol": 1e-8},
            )
            if not res_fallback.success or not np.all(np.isfinite(res_fallback.x)):
                raise CalibrationFitError("La optimización de Platt scaling no convergió.")
            res = res_fallback
        return cls(
            slope=max(0.0, float(res.x[0])),
            intercept=float(res.x[1]),
            mean=mu,
            scale=sd,
            input_is_probability=input_is_probability,
        )

    def predict(self, scores: np.ndarray) -> np.ndarray:
        x = self._to_decision_space(scores, self.input_is_probability)
        z = (x - self.mean) / self.scale
        probs = np.asarray(expit(self.slope * z + self.intercept), dtype=float)
        return np.clip(probs, 0.0, 1.0)

class PostScoreCalibrator:
    """
    Calibrador que preserva los scores pre-calibración en bruto para evaluación
    de discriminación (AUPRC, AUC) y genera probabilidades calibradas mediante
    Platt Scaling (sigmoid) o Regresión Isotónica (isotonic).

    Protección innegociable: Si n_pos < 30 en el subconjunto que ajusta el
    calibrador, queda PROHIBIDO usar Isotonic y se usa Platt Scaling.
    """
    def __init__(
        self,
        method: str = "AUTO",
        cv_splits: int = 3,
        random_state: int = 42,
        isotonic_min_fit_positives: int = 30,
        input_is_probability: bool = False,
        source_prevalence: Optional[float] = None,
    ) -> None:
        self.method = method.upper()
        if self.method not in {"AUTO", "SELECT_BY_BRIER", "PLATT", "ISOTONIC", "PRIOR_SHIFT"}:
            raise ValueError(f"Método de calibración no soportado: '{method}'.")
        if int(cv_splits) < 2:
            raise ValueError("cv_splits debe ser al menos 2.")
        if int(isotonic_min_fit_positives) < 1:
            raise ValueError("isotonic_min_fit_positives debe ser positivo.")
        if source_prevalence is not None:
            sp_val = float(source_prevalence)
            if not math.isfinite(sp_val) or not (0.0 < sp_val < 1.0):
                raise ValueError("source_prevalence debe ser un número finito en (0, 1).")
            self.source_prevalence: Optional[float] = sp_val
        else:
            self.source_prevalence = None
        self.cv_splits = cv_splits
        self.random_state = random_state
        self.isotonic_min_fit_positives = int(isotonic_min_fit_positives)
        self.input_is_probability = bool(input_is_probability)
        self.calibrated_model_ = None
        self.selected_method_: Optional[str] = None
        self.fit_sample_ids_: Optional[np.ndarray] = None
        self.fit_group_ids_: Optional[np.ndarray] = None
        self.candidate_brier_scores_: dict[str, float] = {}
        self.min_fit_positives_: Optional[int] = None
        self.min_fit_minority_: Optional[int] = None
        self.isotonic_small_sample_warning_: bool = False

    @staticmethod
    def _fit_mapping(
        method: str,
        scores: np.ndarray,
        y: np.ndarray,
        *,
        input_is_probability: bool = False,
        source_prevalence: Optional[float] = None,
    ) -> Any:
        if method == "PLATT":
            return _PlattSigmoidMapping.fit(
                scores, y, input_is_probability=input_is_probability
            )
        if method == "PRIOR_SHIFT":
            if source_prevalence is None:
                raise ValueError(
                    "PRIOR_SHIFT requiere source_prevalence (pi_train en (0, 1))."
                )
            pi_real = float(np.mean(np.asarray(y, dtype=int) == 1))
            return _PriorShiftMapping(
                pi_train=float(source_prevalence),
                pi_real=pi_real,
                input_is_probability=input_is_probability,
            )
        model = IsotonicRegression(out_of_bounds="clip")
        model.fit(scores, y)
        return model

    @staticmethod
    def _predict_mapping(model: Any, method: str, scores: np.ndarray) -> np.ndarray:
        if method in {"PLATT", "PRIOR_SHIFT"}:
            return model.predict(scores)
        return np.asarray(model.predict(scores), dtype=float)

    def fit_scores(
        self,
        raw_oof_scores: np.ndarray,
        y_train: np.ndarray,
        calibration_splits: Sequence[Tuple[np.ndarray, np.ndarray]],
        sample_ids: Optional[Sequence[str]] = None,
        groups: Optional[Sequence[str]] = None,
        *,
        independent_calibration_set: bool = False,
        source_cv_splits: Optional[Sequence[Tuple[np.ndarray, np.ndarray]]] = None,
        source_prevalence: Optional[float] = None,
    ) -> "PostScoreCalibrator":
        """Fit only on inner-OOF scores from original, non-resampled subjects."""
        self.isotonic_small_sample_warning_ = False
        eff_pi_train = (
            source_prevalence if source_prevalence is not None else self.source_prevalence
        )
        if eff_pi_train is not None:
            eff_pi_train = float(eff_pi_train)
            if not math.isfinite(eff_pi_train) or not (0.0 < eff_pi_train < 1.0):
                raise ValueError("source_prevalence debe ser un número finito en (0, 1).")
        if self.method == "PRIOR_SHIFT" and eff_pi_train is None:
            raise ValueError(
                "El calibrador 'PRIOR_SHIFT' requiere source_prevalence en (0, 1)."
            )
        scores = np.asarray(raw_oof_scores, dtype=float)
        y = np.asarray(y_train)
        if scores.ndim != 1 or y.ndim != 1 or len(scores) != len(y) or len(y) == 0:
            raise ValueError("Scores OOF y etiquetas deben ser vectores no vacíos de igual longitud.")
        if not np.all(np.isfinite(scores)) or set(np.unique(y)) != {0, 1}:
            raise ValueError("La calibración requiere scores finitos y etiquetas binarias con ambas clases.")
        ids = (
            np.asarray(sample_ids, dtype=str)
            if sample_ids is not None
            else np.asarray([str(i) for i in range(len(y))], dtype=str)
        )
        if ids.ndim != 1 or len(ids) != len(y) or len(np.unique(ids)) != len(y):
            raise ValueError("Los sample_ids de calibración deben ser únicos y completos.")
        group_array: Optional[np.ndarray] = None
        if groups is not None:
            group_array = np.asarray(groups, dtype=str)
            if group_array.ndim != 1 or len(group_array) != len(y):
                raise ValueError("Los grupos de calibración deben corresponder a las etiquetas.")
            if any(not value.strip() for value in group_array):
                raise ValueError("La calibración agrupada no admite grupos vacíos.")

        splits: List[Tuple[np.ndarray, np.ndarray]] = [
            (np.asarray(tr, dtype=int), np.asarray(val, dtype=int)) for tr, val in calibration_splits
        ]
        if len(splits) != self.cv_splits:
            raise ValueError(
                f"Se esperaban {self.cv_splits} particiones de calibración; se recibieron {len(splits)}."
            )
        if len(splits) < 2:
            raise ValueError("La calibración requiere al menos dos particiones internas predefinidas.")
        coverage = np.concatenate([val for _, val in splits])
        if len(coverage) != len(y) or not np.array_equal(np.sort(coverage), np.arange(len(y))):
            raise ValueError("Las particiones de calibración no cubren cada sujeto original exactamente una vez.")
        for tr_idx, val_idx in splits:
            if (
                np.any(tr_idx < 0)
                or np.any(val_idx < 0)
                or np.any(tr_idx >= len(y))
                or np.any(val_idx >= len(y))
            ):
                raise ValueError("Una partición de calibración contiene índices fuera de rango.")
            if np.intersect1d(tr_idx, val_idx).size:
                raise ValueError("Una partición de calibración mezcla entrenamiento y validación.")
            if set(np.unique(y[tr_idx])) != {0, 1} or set(np.unique(y[val_idx])) != {0, 1}:
                raise ValueError("Cada partición de calibración debe contener ambas clases.")
            if group_array is not None and not set(group_array[tr_idx]).isdisjoint(
                group_array[val_idx]
            ):
                raise ValueError("Una partición de calibración mezcla grupos entre fit y validación.")

        min_fit_positives = min(int(np.sum(y[tr_idx] == 1)) for tr_idx, _ in splits)
        min_fit_negatives = min(int(np.sum(y[tr_idx] == 0)) for tr_idx, _ in splits)
        min_fit_minority = min(min_fit_positives, min_fit_negatives)
        self.min_fit_positives_ = min_fit_positives
        self.min_fit_minority_ = min_fit_minority
        threshold = self.isotonic_min_fit_positives
        total_positives = int(np.sum(y == 1))
        total_negatives = int(np.sum(y == 0))
        isotonic_allowed = (
            min_fit_minority >= threshold
            and min(total_positives, total_negatives) >= threshold
        )
        if self.method == "ISOTONIC" and not isotonic_allowed:
            raise IsotonicForbiddenError(
                "Regresión isotónica prohibida: algún subconjunto que ajusta el calibrador "
                f"tiene clase minoritaria n_min={min_fit_minority} (n_pos={total_positives}, "
                f"n_neg={total_negatives}) < {threshold}."
            )
        if self.method == "PLATT":
            candidates = ["PLATT"]
        elif self.method == "ISOTONIC":
            candidates = ["ISOTONIC"]
        elif self.method == "PRIOR_SHIFT":
            candidates = ["PRIOR_SHIFT"]
        elif self.method in ["AUTO", "SELECT_BY_BRIER"]:
            if not independent_calibration_set:
                raise CalibrationFitError(
                    f"El método '{self.method}' queda bloqueado sobre predicciones OOF sin "
                    "conjunto de calibración independiente (fuga cruzada al reutilizar inner_splits). "
                    "Use 'PLATT' para H1 o suministre independent_calibration_set=True."
                )
            if source_cv_splits is not None:
                cal_val_sets = frozenset(
                    frozenset(val_idx.tolist()) for _, val_idx in splits
                )
                src_val_sets = frozenset(
                    frozenset(np.asarray(val_idx, dtype=int).tolist())
                    for _, val_idx in source_cv_splits
                )
                if cal_val_sets == src_val_sets:
                    raise CalibrationFitError(
                        f"'{self.method}' no puede seleccionar calibrador reutilizando las mismas "
                        "particiones de validación que entrenaron los modelos internos."
                    )
            candidates = ["PLATT", "ISOTONIC"] if isotonic_allowed else ["PLATT"]
        candidate_brier = {}
        for candidate in candidates:
            validation_probs = np.full(len(y), np.nan, dtype=float)
            try:
                for tr_idx, val_idx in splits:
                    mapping = self._fit_mapping(
                        candidate,
                        scores[tr_idx],
                        y[tr_idx],
                        input_is_probability=self.input_is_probability,
                        source_prevalence=eff_pi_train,
                    )
                    validation_probs[val_idx] = self._predict_mapping(
                        mapping, candidate, scores[val_idx]
                    )
            except Exception as exc:
                raise CalibrationFitError(
                    f"El candidato de calibración {candidate} falló en validación interna."
                ) from exc
            if not np.all(np.isfinite(validation_probs)) or np.any(
                (validation_probs < 0.0) | (validation_probs > 1.0)
            ):
                raise CalibrationFitError(
                    f"El candidato {candidate} produjo probabilidades de validación inválidas."
                )
            candidate_brier[candidate] = float(brier_score_loss(y, validation_probs))
        self.candidate_brier_scores_ = dict(candidate_brier)
        self.selected_method_ = min(candidate_brier, key=candidate_brier.get)
        self.isotonic_small_sample_warning_ = bool(
            self.selected_method_ == "ISOTONIC" and min_fit_minority < 100
        )
        try:
            self.calibrated_model_ = self._fit_mapping(
                self.selected_method_,
                scores,
                y,
                input_is_probability=self.input_is_probability,
                source_prevalence=eff_pi_train,
            )
        except Exception as exc:
            raise CalibrationFitError("El ajuste final del calibrador falló.") from exc
        self.fit_sample_ids_ = ids.copy()
        self.fit_group_ids_ = group_array.copy() if group_array is not None else None
        return self

    def predict(self, raw_scores: np.ndarray) -> np.ndarray:
        """Map raw classifier scores to secondary calibrated probabilities."""
        if self.calibrated_model_ is None or self.selected_method_ is None:
            raise RuntimeError("El calibrador debe ajustarse antes de predecir.")
        scores = np.asarray(raw_scores, dtype=float)
        if scores.ndim != 1 or not np.all(np.isfinite(scores)):
            raise ValueError("Los scores a calibrar deben ser un vector finito.")
        probabilities = self._predict_mapping(
            self.calibrated_model_, self.selected_method_, scores
        )
        if not np.all(np.isfinite(probabilities)) or np.any(
            (probabilities < 0.0) | (probabilities > 1.0)
        ):
            raise CalibrationFitError("El calibrador produjo probabilidades inválidas.")
        return probabilities

    def fit_and_calibrate(self, *args: Any, **kwargs: Any) -> None:
        raise RuntimeError(
            "fit_and_calibrate fue retirado porque podía reajustar sobre datos remuestreados. "
            "Use fit_scores con predicciones OOF internas de sujetos originales."
        )
