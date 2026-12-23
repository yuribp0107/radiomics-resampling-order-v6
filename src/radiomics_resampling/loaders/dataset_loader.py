"""
Módulo de carga e independencia epidemiológica de datasets.
Implementa el control estricto por `patient_id` mediante StratifiedGroupKFold
y auditoría de `cohort_family` para prevenir data leakage.
"""

import hashlib
import hmac
import json
import os
import re
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedGroupKFold


class DatasetValidationError(ValueError):
    """Raised when dataset contents contradict their frozen declaration."""


class SplitGeometryError(RuntimeError):
    """Raised when complete, class-supported outer CV cannot be constructed."""


_EXACT_IDENTIFIER_COLUMNS = frozenset(
    {
        "id",
        "patient_id",
        "subject_id",
        "case_id",
        "sample_id",
        "nodule_id",
        "lesion_id",
        "roi_id",
        "study_id",
        "series_id",
        "exam_id",
        "scan_id",
        "row_id",
        "record_id",
        "cohort_id",
        "center_id",
        "site_id",
    }
)
_RADIOMICS_PREFIX_TOKENS = (
    "original_",
    "wavelet-",
    "wavelet_",
    "log-sigma-",
    "log_sigma_",
    "square_",
    "squareroot_",
    "logarithm_",
    "exponential_",
    "gradient_",
    "lbp-",
    "lbp_",
)


def is_identifier_column(column_name: str) -> bool:
    """Identify administrative/linkage ID columns while preserving radiomics features such as *_glcm_Id."""
    low = str(column_name).strip().lower()
    if not low:
        return False
    if low == "glcm_id" or low.endswith("_glcm_id"):
        return False
    if low.startswith(_RADIOMICS_PREFIX_TOKENS):
        return False
    if low in _EXACT_IDENTIFIER_COLUMNS:
        return True
    return low.endswith("_id")


def derive_outer_repeat_seed(
    master_seed: int,
    *,
    repeat: int,
    dataset_id: str = "",
) -> int:
    """Derive a collision-free uint32 seed for grouped outer-CV repeats via SHA-256 + SeedSequence."""
    if isinstance(master_seed, bool) or not isinstance(master_seed, (int, np.integer)):
        raise ValueError("master_seed debe ser un entero válido.")
    if isinstance(repeat, bool) or not isinstance(repeat, (int, np.integer)) or int(repeat) < 0:
        raise ValueError("repeat debe ser un entero >= 0.")
    payload = [
        "outer_repeat_split_v4",
        int(master_seed),
        str(dataset_id or "").strip(),
        int(repeat),
    ]
    digest = hashlib.sha256(
        json.dumps(payload, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    ).digest()
    words = [int.from_bytes(digest[i : i + 4], "big") for i in range(0, 32, 4)]
    return int(np.random.SeedSequence(words).generate_state(1, dtype=np.uint32)[0])


def _permute_group_ids(groups: np.ndarray, random_state: int) -> np.ndarray:
    """Permute unique group IDs via a deterministic bijection (kept for backward compatibility)."""
    unique_groups, group_inv = np.unique(np.asarray(groups, dtype=str), return_inverse=True)
    perm = np.random.default_rng(int(random_state)).permutation(len(unique_groups))
    return perm[group_inv]


def _derive_split_attempt_seed(seed: int, attempt: int) -> List[int]:
    payload = ["stratified_group_kfold_d2_v1", int(seed), int(attempt)]
    digest = hashlib.sha256(
        json.dumps(payload, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    ).digest()
    return [int.from_bytes(digest[i : i + 4], "big") for i in range(0, 32, 4)]


def _stratified_group_kfold_indices(
    y: np.ndarray,
    groups: np.ndarray,
    n_splits: int,
    seed: int,
) -> Optional[List[Tuple[np.ndarray, np.ndarray]]]:
    """Deterministic Delta-SSE Jittered-Size Stratified Group K-Fold (Option D2).

    Randomizes group assignment across repeats even when every group has a distinct
    size (unlike sklearn StratifiedGroupKFold's deterministic descending size sort),
    while minimizing marginal class-count and fold-size SSE.
    """
    y_int = np.asarray(y, dtype=int)
    groups_str = np.asarray(groups, dtype=str)
    n_total = len(y_int)
    unique_groups, group_inv = np.unique(groups_str, return_inverse=True)
    n_groups = len(unique_groups)
    if n_groups < n_splits:
        return None

    group_members = [np.flatnonzero(group_inv == g) for g in range(n_groups)]
    group_pos = np.array([int(np.sum(y_int[idx] == 1)) for idx in group_members], dtype=int)
    group_neg = np.array([int(np.sum(y_int[idx] == 0)) for idx in group_members], dtype=int)
    group_sizes = (group_pos + group_neg).astype(float)
    pos_groups = np.flatnonzero(group_pos > 0)
    neg_only_groups = np.flatnonzero(group_pos == 0)
    neg_containing_groups = np.flatnonzero(group_neg > 0)
    if len(pos_groups) < n_splits or len(neg_containing_groups) < n_splits:
        return None

    total_pos = int(np.sum(y_int == 1))
    total_neg = int(np.sum(y_int == 0))
    target_pos = max(1.0, total_pos / float(n_splits))
    target_neg = max(1.0, total_neg / float(n_splits))
    target_tot = max(1.0, n_total / float(n_splits))
    target_prev = float(total_pos / max(1, n_total))
    all_idx = np.arange(n_total, dtype=int)

    for attempt in range(64):
        rng = np.random.default_rng(_derive_split_attempt_seed(int(seed), attempt))
        p_scores = group_sizes[pos_groups] * rng.uniform(0.55, 1.45, size=len(pos_groups))
        n_scores = group_sizes[neg_only_groups] * rng.uniform(0.55, 1.45, size=len(neg_only_groups))
        p_order = pos_groups[np.argsort(-p_scores, kind="mergesort")]
        n_order = neg_only_groups[np.argsort(-n_scores, kind="mergesort")]
        order = np.concatenate([p_order, n_order]).tolist()

        fold_pos = np.zeros(n_splits, dtype=float)
        fold_neg = np.zeros(n_splits, dtype=float)
        fold_tot = np.zeros(n_splits, dtype=float)
        fold_groups: List[List[int]] = [[] for _ in range(n_splits)]

        for g in order:
            p_g = float(group_pos[g])
            n_g = float(group_neg[g])
            s_g = p_g + n_g
            fold_perm = rng.permutation(n_splits)
            best_f = int(fold_perm[0])
            best_cost = float("inf")
            for f in fold_perm:
                f_int = int(f)
                fp0, fn0, ft0 = fold_pos[f_int], fold_neg[f_int], fold_tot[f_int]
                d_pos = (((fp0 + p_g - target_pos) ** 2) - ((fp0 - target_pos) ** 2)) / (target_pos ** 2)
                d_neg = (((fn0 + n_g - target_neg) ** 2) - ((fn0 - target_neg) ** 2)) / (target_neg ** 2)
                d_tot = (((ft0 + s_g - target_tot) ** 2) - ((ft0 - target_tot) ** 2)) / (target_tot ** 2)
                miss_pos = 100.0 if (p_g > 0 and fp0 > 0 and np.any(fold_pos == 0)) else 0.0
                miss_neg = 100.0 if (n_g > 0 and fn0 > 0 and np.any(fold_neg == 0)) else 0.0
                prev_before = (fp0 / ft0 - target_prev) ** 2 if ft0 > 0 else 0.0
                prev_after = ((fp0 + p_g) / (ft0 + s_g) - target_prev) ** 2 if (ft0 + s_g) > 0 else 0.0
                cost = miss_pos + miss_neg + d_pos + d_neg + 0.5 * d_tot + 0.25 * (prev_after - prev_before)
                if cost < best_cost - 1e-12:
                    best_cost = cost
                    best_f = f_int
            fold_pos[best_f] += p_g
            fold_neg[best_f] += n_g
            fold_tot[best_f] += s_g
            fold_groups[best_f].append(int(g))

        if any(not fg for fg in fold_groups):
            continue
        candidate_splits: List[Tuple[np.ndarray, np.ndarray]] = []
        valid = True
        for f in range(n_splits):
            te = np.sort(np.concatenate([group_members[g] for g in fold_groups[f]]))
            tr = np.setdiff1d(all_idx, te, assume_unique=True)
            if set(np.unique(y_int[tr])) != {0, 1} or set(np.unique(y_int[te])) != {0, 1}:
                valid = False
                break
            candidate_splits.append((tr, te))
        if valid:
            return candidate_splits

    # Last-resort deterministic fallback via sklearn StratifiedGroupKFold
    permuted = _permute_group_ids(groups_str, int(seed))
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=False)
    dummy = np.zeros((n_total, 1), dtype=float)
    fallback_splits = [
        (np.asarray(tr, dtype=int), np.asarray(te, dtype=int))
        for tr, te in sgkf.split(dummy, y_int, permuted)
    ]
    if all(
        set(np.unique(y_int[tr])) == {0, 1} and set(np.unique(y_int[te])) == {0, 1}
        for tr, te in fallback_splits
    ):
        return fallback_splits
    return None


def canonicalize_minority_target(y: np.ndarray) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Orient binary target 0/1 so the minority class is canonical class 1 (or unchanged if <= 50%)."""
    y_arr = np.asarray(y)
    if y_arr.ndim != 1 or len(y_arr) == 0:
        raise DatasetValidationError("El vector objetivo y debe ser 1D no vacío.")
    if not np.issubdtype(y_arr.dtype, np.integer) and not np.issubdtype(y_arr.dtype, np.floating) and not np.issubdtype(y_arr.dtype, np.bool_):
        raise DatasetValidationError("El vector objetivo y debe ser binario 0/1.")
    unique_vals = set(np.unique(y_arr))
    if unique_vals != {0, 1}:
        raise DatasetValidationError("El vector objetivo y debe contener exactamente ambas clases {0, 1}.")
    y_int = y_arr.astype(int)
    original_pos_rate = float(np.mean(y_int == 1))
    inverted = bool(original_pos_rate > 0.5)
    y_canon = (1 - y_int).astype(int) if inverted else y_int.copy()
    metadata: Dict[str, Any] = {
        "policy": "CANONICALIZE_MINORITY_AS_CLASS_1",
        "target_polarity_inverted": inverted,
        "original_positive_class_rate": original_pos_rate,
        "canonical_positive_class_rate": float(np.mean(y_canon == 1)),
        "n_minority": int(np.sum(y_canon == 1)),
        "n_majority": int(np.sum(y_canon == 0)),
    }
    return y_canon, metadata


class DatasetLoader:
    """
    Cargador central de datasets para Radiomics Resampling.
    Verifica metadatos en el manifiesto y aplica agrupamiento por paciente
    cuando hay múltiples nódulos/lesiones por sujeto.
    """
    def __init__(self, manifest_path: str = "docs/manifests/dataset_sampling_manifest.csv",
                 cache_dir: str = "data/radMLBench_cache"):
        self.manifest_path = manifest_path
        self.cache_dir = cache_dir
        self.manifest_df = self._load_manifest()

    def _load_manifest(self) -> pd.DataFrame:
        manifest_file = self.manifest_path
        if not os.path.exists(manifest_file):
            fallback = os.path.join("..", "..", self.manifest_path)
            if os.path.exists(fallback):
                manifest_file = fallback
            else:
                raise FileNotFoundError(
                    f"Manifiesto de datasets no encontrado en: {self.manifest_path}"
                )
        try:
            return pd.read_csv(manifest_file, dtype=str, keep_default_na=False)
        except (pd.errors.ParserError, UnicodeError) as exc:
            raise DatasetValidationError(
                f"El manifiesto no es un CSV parseable: {manifest_file}"
            ) from exc

    def get_dataset_metadata(self, dataset_id: str) -> Dict[str, Any]:
        """Recupera la fila de metadatos del manifiesto para un dataset_id dado."""
        row = self.manifest_df[self.manifest_df["dataset_id"] == dataset_id]
        if row.empty:
            raise ValueError(f"Dataset '{dataset_id}' no está registrado en el manifiesto.")
        if len(row) > 1:
            raise ValueError(f"Dataset '{dataset_id}' aparece duplicado en el manifiesto.")
        return row.iloc[0].to_dict()

    def load_dataset(self, dataset_id: str) -> Tuple[pd.DataFrame, np.ndarray, Optional[np.ndarray]]:
        """
        Carga X (características radiómicas), y (vector binario 0/1) y groups (id de paciente o None).
        """
        meta = self.get_dataset_metadata(dataset_id)

        declared_path = meta.get("expected_file_path")
        if declared_path is not None and not pd.isna(declared_path) and str(declared_path).strip():
            relative_path = str(declared_path).strip()
            relative = Path(relative_path)
            if relative.is_absolute() or ".." in relative.parts:
                raise ValueError(f"expected_file_path inseguro para '{dataset_id}': {relative_path}")
            file_path = os.path.realpath(os.path.join(self.cache_dir, relative_path))
            cache_root = os.path.realpath(self.cache_dir)
            if os.path.commonpath([cache_root, file_path]) != cache_root:
                raise ValueError(f"expected_file_path escapa de cache_dir para '{dataset_id}'.")
        else:
            phase = str(meta.get("phase", "")).strip()
            if phase in {"confirmatory", "pilot_rerun", "confirmatory_candidate"}:
                raise DatasetValidationError(
                    f"expected_file_path es obligatorio para '{dataset_id}' en fase {phase}."
                )
            candidates = [
                os.path.join(self.cache_dir, f"{dataset_id}.csv.gz"),
                os.path.join(self.cache_dir, f"{dataset_id}.csv"),
            ]
            file_path = next((path for path in candidates if os.path.exists(path)), candidates[0])
        if os.path.exists(file_path):
            df = pd.read_csv(file_path)
        else:
            raise FileNotFoundError(
                f"No se pudo cargar '{dataset_id}' desde la ruta declarada: {file_path}. "
                "Las descargas dinámicas están prohibidas en ejecución confirmatoria."
            )
        normalized_columns = [str(column).strip() for column in df.columns]
        if len(set(normalized_columns)) != len(normalized_columns):
            raise DatasetValidationError(
                f"La normalización de espacios en headers crea columnas duplicadas en '{dataset_id}'."
            )
        df.columns = normalized_columns

        # Identificar columna objetivo (asumimos 'target', 'label' o 'class' o la última si no está declarada)
        declared_target = meta.get("target_column")
        if declared_target is not None and not pd.isna(declared_target) and str(declared_target).strip():
            target_col = str(declared_target).strip()
            if target_col not in df.columns:
                raise ValueError(f"target_column declarado '{target_col}' no existe en '{dataset_id}'.")
        else:
            target_cols = [c for c in df.columns if c.lower() in ["target", "label", "class", "outcome"]]
            if len(target_cols) != 1:
                raise ValueError(
                    f"El manifiesto debe declarar target_column sin ambigüedad para '{dataset_id}'."
                )
            target_col = target_cols[0]

        target_numeric = pd.to_numeric(df[target_col], errors="coerce")
        if target_numeric.isna().any() or not target_numeric.isin([0, 1]).all():
            raise ValueError(f"El target de '{dataset_id}' debe estar codificado exactamente como 0/1.")
        y = target_numeric.to_numpy(dtype=int)

        # Verificar si requiere agrupación por paciente
        groups = None
        patient_col_spec = str(meta.get("patient_id_column", "patient_id")).strip()
        strip_lesion_suffix = False
        if patient_col_spec.endswith(":strip_lesion_suffix"):
            patient_col = patient_col_spec[: -len(":strip_lesion_suffix")].strip()
            strip_lesion_suffix = True
        else:
            patient_col = patient_col_spec
        group_token = str(meta.get("requires_group_kfold", "FALSE")).strip().upper()
        if group_token not in {"TRUE", "1", "YES", "FALSE", "0", "NO"}:
            raise DatasetValidationError(
                f"requires_group_kfold inválido para '{dataset_id}': {group_token!r}."
            )
        requires_group = group_token in {"TRUE", "1", "YES"}

        observed_subject_count = len(df)
        if patient_col in df.columns and not pd.isna(df[patient_col]).all():
            raw_patient = df[patient_col]
            patient_series = raw_patient.astype(str).str.strip()
            missing_patient_ids = raw_patient.isna() | patient_series.eq("")
            if strip_lesion_suffix:
                patient_series = patient_series.map(lambda s: re.sub(r"_\d+$", "", s))
            if requires_group:
                if missing_patient_ids.any():
                    raise ValueError(
                        f"El dataset '{dataset_id}' requiere StratifiedGroupKFold pero "
                        f"{int(missing_patient_ids.sum())} filas no tienen un '{patient_col}' válido."
                    )
                groups = patient_series.to_numpy(dtype=str)
            elif not missing_patient_ids.any() and patient_series.duplicated().any():
                raise DatasetValidationError(
                    f"'{dataset_id}' contiene patient_id repetidos pero requires_group_kfold=FALSE."
                )
            if missing_patient_ids.any():
                raise DatasetValidationError(
                    f"'{dataset_id}' contiene valores ausentes en la columna de sujeto '{patient_col}'."
                )
            observed_subject_count = int(patient_series.nunique())
            # Retiramos la columna patient_id de X en cualquier caso
            drop_cols = [target_col, patient_col]
        else:
            if requires_group:
                raise ValueError(
                    f"El dataset '{dataset_id}' requiere StratifiedGroupKFold según manifiesto "
                    f"pero la columna de paciente '{patient_col}' no existe o está vacía."
                )
            drop_cols = [target_col]

        # Excluir columnas con apariencia de identificador incluso en smoke tests,
        # preservando características radiómicas legítimas como *_glcm_Id.
        drop_cols.extend([
            c for c in df.columns
            if is_identifier_column(c) and c not in drop_cols
        ])
        phase = str(meta.get("phase", "")).strip()
        schema_value = str(meta.get("feature_schema_path", "")).strip()
        schema_hash = str(meta.get("feature_schema_sha256", "")).strip().lower()
        if schema_value and schema_value.upper() not in {"PENDING", "NOT_APPLICABLE"}:
            schema_relative = Path(schema_value)
            manifest_root = Path(self.manifest_path).resolve().parent
            schema_path = (manifest_root / schema_relative).resolve()
            if schema_relative.is_absolute() or ".." in schema_relative.parts or manifest_root not in schema_path.parents:
                raise DatasetValidationError(f"feature_schema_path inseguro para '{dataset_id}'.")
            if not schema_path.is_file():
                raise FileNotFoundError(f"Feature schema ausente para '{dataset_id}': {schema_relative}")
            actual_schema_hash = hashlib.sha256(schema_path.read_bytes()).hexdigest()
            if len(schema_hash) != 64 or actual_schema_hash != schema_hash:
                raise DatasetValidationError(f"SHA-256 del feature schema no coincide para '{dataset_id}'.")
            schema_df = pd.read_csv(schema_path, dtype=str, keep_default_na=False)
            if list(schema_df.columns) != ["feature_name"]:
                raise DatasetValidationError("El feature schema debe tener sólo la columna feature_name.")
            feature_columns = schema_df["feature_name"].astype(str).str.strip().tolist()
            if not feature_columns or len(set(feature_columns)) != len(feature_columns):
                raise DatasetValidationError("El feature schema está vacío o contiene duplicados.")
            absent = sorted(set(feature_columns).difference(df.columns))
            forbidden = sorted(set(feature_columns).intersection(drop_cols))
            if absent or forbidden:
                raise DatasetValidationError(
                    f"Feature schema inválido para '{dataset_id}': ausentes={absent}, prohibidas={forbidden}."
                )
            X = df.loc[:, feature_columns].apply(pd.to_numeric, errors="raise")
        else:
            if phase in {"confirmatory", "pilot_rerun", "confirmatory_candidate"}:
                raise DatasetValidationError(
                    f"'{dataset_id}' requiere feature_schema_path y SHA-256 congelados."
                )
            X = df.drop(columns=[c for c in drop_cols if c in df.columns]).select_dtypes(
                include=[np.number]
            )
        if X.empty:
            raise ValueError(f"'{dataset_id}' no contiene características numéricas elegibles.")
        if X.columns.duplicated().any():
            raise ValueError(f"'{dataset_id}' contiene nombres de características duplicados.")
        if np.isinf(X.to_numpy(dtype=float)).any():
            raise DatasetValidationError(f"'{dataset_id}' contiene valores infinitos en features.")
        declared_n = str(meta.get("n_samples", "")).strip()
        declared_p = str(meta.get("n_features", "")).strip()
        declared_pos = str(meta.get("n_positives", "")).strip()
        declared_subjects = str(meta.get("n_subjects", "")).strip()
        for field, declared, observed in (
            ("n_samples", declared_n, len(y)),
            ("n_subjects", declared_subjects, observed_subject_count),
            ("n_features", declared_p, X.shape[1]),
            ("n_positives", declared_pos, int(np.sum(y == 1))),
        ):
            if declared and declared.upper() not in {"PENDING", "UNKNOWN"}:
                try:
                    expected = int(declared)
                except ValueError as exc:
                    raise DatasetValidationError(
                        f"{field} declarado no es entero para '{dataset_id}'."
                    ) from exc
                if expected != observed:
                    raise DatasetValidationError(
                        f"{field} no coincide para '{dataset_id}': esperado {expected}, observado {observed}."
                    )

        return X, y, groups

    @staticmethod
    def canonicalize_minority_target(y: np.ndarray) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Orient binary target 0/1 so the minority class is canonical class 1."""
        return canonicalize_minority_target(y)

    @staticmethod
    def make_audit_surrogates(
        dataset_id: str,
        checksum: str,
        n_samples: int,
        groups: Optional[np.ndarray],
        pseudonym_key: bytes,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Create keyed stable surrogates without exporting source identifiers."""
        if not isinstance(pseudonym_key, bytes) or len(pseudonym_key) < 32:
            raise DatasetValidationError("La clave HMAC de pseudonimización debe tener al menos 32 bytes.")
        sample_ids = []
        group_ids = []
        for index in range(n_samples):
            group_value = str(groups[index]) if groups is not None else f"row:{index}"
            group_digest = hmac.new(
                pseudonym_key,
                f"{dataset_id}|{checksum}|group|{group_value}".encode("utf-8"),
                hashlib.sha256,
            ).hexdigest()
            sample_digest = hmac.new(
                pseudonym_key,
                f"{dataset_id}|{checksum}|sample|{group_value}|{index}".encode("utf-8"),
                hashlib.sha256,
            ).hexdigest()
            group_ids.append(group_digest)
            sample_ids.append(sample_digest)
        return np.asarray(sample_ids, dtype=str), np.asarray(group_ids, dtype=str)

    @staticmethod
    def get_outer_cv_splits(
        X: pd.DataFrame,
        y: np.ndarray,
        groups: Optional[np.ndarray] = None,
        n_splits: int = 5,
        n_repeats: int = 5,
        random_state: int = 42,
        dataset_id: str = "",
    ) -> Iterator[Tuple[int, int, np.ndarray, np.ndarray]]:
        """
        Genera particiones externas (repeat_idx, fold_idx, train_idx, test_idx).

        Si `groups` está presente, aplica estrictamente `StratifiedGroupKFold` agrupando
        por paciente para prevenir data leakage entre pliegues.
        Si `groups` es None, aplica `RepeatedStratifiedKFold`.
        """
        y = np.asarray(y)
        if len(X) != len(y) or y.ndim != 1 or set(np.unique(y)) != {0, 1}:
            raise SplitGeometryError("Outer-CV requiere X/y alineados y target binario con ambas clases.")
        if n_splits < 2 or n_repeats < 1:
            raise SplitGeometryError("Outer-CV requiere n_splits>=2 y n_repeats>=1.")
        splits: List[Tuple[int, int, np.ndarray, np.ndarray]] = []
        if groups is not None:
            raw_groups = np.asarray(groups, dtype=object)
            if raw_groups.ndim != 1 or len(raw_groups) != len(y):
                raise SplitGeometryError("Los grupos outer deben ser completos y corresponder a y.")
            cleaned_groups: List[str] = []
            for value in raw_groups:
                if isinstance(value, (list, tuple, dict, set, np.ndarray, pd.Series, pd.Index)):
                    raise SplitGeometryError("Los grupos outer contienen elementos no escalares inválidos.")
                na_flag = pd.isna(value)
                if not isinstance(na_flag, (bool, np.bool_)) or value is None or bool(na_flag):
                    raise SplitGeometryError("Los grupos outer no admiten valores ausentes (None/NaN/pd.NA).")
                text = str(value).strip()
                if not text:
                    raise SplitGeometryError("Los grupos outer deben ser completos y corresponder a y.")
                cleaned_groups.append(text)
            groups = np.asarray(cleaned_groups, dtype=str)
            if len(np.unique(groups)) < n_splits:
                raise SplitGeometryError("No hay suficientes grupos únicos para outer-CV.")
            for r in range(n_repeats):
                seed_r = derive_outer_repeat_seed(
                    random_state, repeat=r, dataset_id=dataset_id
                )
                repeat_splits = _stratified_group_kfold_indices(y, groups, n_splits, seed_r)
                if repeat_splits is None:
                    raise SplitGeometryError(
                        f"Outer fold agrupado inválido r={r}: no se pudo construir partición con ambas clases."
                    )
                for f, (train_idx, test_idx) in enumerate(repeat_splits):
                    if set(np.unique(y[train_idx])) != {0, 1} or set(np.unique(y[test_idx])) != {0, 1}:
                        raise SplitGeometryError(f"Outer fold agrupado inválido r={r}, f={f}: falta una clase.")
                    if not set(groups[train_idx]).isdisjoint(groups[test_idx]):
                        raise SplitGeometryError(f"Fuga de grupos en outer fold r={r}, f={f}.")
                    splits.append((r, f, train_idx, test_idx))
        else:
            counts = np.bincount(y.astype(int), minlength=2)
            if int(np.min(counts)) < n_splits:
                raise SplitGeometryError("No hay suficientes observaciones por clase para outer-CV.")
            rskf = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=random_state)
            split_idx = 0
            for train_idx, test_idx in rskf.split(X, y):
                r = split_idx // n_splits
                f = split_idx % n_splits
                split_idx += 1
                if set(np.unique(y[train_idx])) != {0, 1} or set(np.unique(y[test_idx])) != {0, 1}:
                    raise SplitGeometryError(f"Outer fold inválido r={r}, f={f}: falta una clase.")
                splits.append((r, f, np.asarray(train_idx, dtype=int), np.asarray(test_idx, dtype=int)))
        for repeat in range(n_repeats):
            repeat_tests = [test for r, _, _, test in splits if r == repeat]
            if len(repeat_tests) != n_splits:
                raise SplitGeometryError(f"Outer-CV incompleto en repetición {repeat}.")
            coverage = np.concatenate(repeat_tests)
            if len(coverage) != len(y) or not np.array_equal(
                np.sort(coverage), np.arange(len(y))
            ):
                raise SplitGeometryError(
                    f"Outer-CV no cubre cada sujeto exactamente una vez en repetición {repeat}."
                )
        return iter(splits)
