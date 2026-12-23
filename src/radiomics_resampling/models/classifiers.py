"""
Módulo de clasificadores e inducción interna de hiperparámetros (inner-CV tuning).
Soporta Logistic Regression (LR), Random Forest (RF), Support Vector Machine (SVM)
y XGBoost (XGB), así como el modo Class Weighting (CW).
"""

from typing import Dict

import numpy as np
from sklearn.base import BaseEstimator
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC


class UnsafeLegacyTunerError(RuntimeError):
    """Raised when callers attempt to use the retired non-route-aware tuner."""

class ClassifierFactory:
    """Fábrica para construir clasificadores base estandarizados."""
    @staticmethod
    def get_classifier(
        name: str = "LR", class_weight_mode: bool = False, random_state: int = 42
    ) -> BaseEstimator:
        name_up = name.upper()
        cw = "balanced" if class_weight_mode else None

        if name_up in ["LR", "LOGISTIC_REGRESSION", "LOGISTICREGRESSION"]:
            return LogisticRegression(
                solver="lbfgs", max_iter=2000, class_weight=cw, random_state=random_state
            )
        elif name_up in ["RF", "RANDOM_FOREST", "RANDOMFOREST"]:
            return RandomForestClassifier(
                n_estimators=100, max_depth=None, class_weight=cw, random_state=random_state, n_jobs=1
            )
        elif name_up in ["SVM", "SVC", "SUPPORT_VECTOR_MACHINE"]:
            return SVC(
                # probability=True launches hidden ungrouped internal CV; default False avoids
                # both hidden CV and sklearn 1.9+ FutureWarning on explicit probability=False.
                kernel="rbf", class_weight=cw, random_state=random_state
            )
        elif name_up in ["XGB", "XGBOOST", "GRADIENT_BOOSTING", "GBM"]:
            # XGB es una familia de modelo explícita; no se sustituye bajo la misma etiqueta.
            if class_weight_mode:
                raise NotImplementedError(
                    "sampler='CW' con classifier='XGB' requiere scale_pos_weight calculado "
                    "dentro de cada inner fold; esta combinación queda bloqueada."
                )
            try:
                from xgboost import XGBClassifier
                return XGBClassifier(
                    n_estimators=100, max_depth=4, learning_rate=0.05, random_state=random_state,
                    eval_metric="logloss", n_jobs=1
                )
            except ImportError as exc:
                raise ImportError(
                    "classifier='XGB' requiere la dependencia opcional xgboost; "
                    "no se sustituirá por otra familia bajo la etiqueta XGB."
                ) from exc
        elif name_up in ["DUMMY", "PRIOR", "DUMMY_PRIOR"]:
            return DummyClassifier(strategy="prior", random_state=random_state)
        else:
            raise ValueError(f"Clasificador no reconocido: '{name}'. Use LR, RF, SVM, XGB o DUMMY.")

    @staticmethod
    def get_param_grid(name: str) -> Dict[str, list]:
        """Compatibility tombstone: grids now exist only in experiment config."""
        raise UnsafeLegacyTunerError(
            "Los grids hard-coded fueron retirados. Use configuration.get_model_grid."
        )


class InnerCVTuner:
    """Compatibility tombstone for an unsafe pre-nested-CV public API.

    The former implementation silently used ungrouped CV and skipped validation
    on small folds. It remains importable only to fail closed with migration
    guidance; all training must use ``RouteAwareNestedEstimator``.
    """

    def __init__(
        self,
        classifier_name: str = "LR",
        class_weight_mode: bool = False,
        n_splits: int = 3,
        scoring: str = "auprc",
        random_state: int = 42,
    ) -> None:
        self.classifier_name = classifier_name.upper()
        self.class_weight_mode = class_weight_mode
        self.n_splits = n_splits
        self.scoring = scoring.lower()
        self.random_state = random_state
        self.best_estimator_ = None
        self.best_params_: Dict[str, object] = {}

    def fit(self, X: np.ndarray, y: np.ndarray) -> BaseEstimator:
        raise UnsafeLegacyTunerError(
            "InnerCVTuner fue retirado: no admite grupos ni encapsula selección/remuestreo. "
            "Use radiomics_resampling.training.RouteAwareNestedEstimator con splits predefinidos."
        )
