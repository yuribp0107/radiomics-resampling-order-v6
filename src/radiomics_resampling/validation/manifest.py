"""Strict manifest validation for structure, artifacts, provenance, and overlap."""

from __future__ import annotations

import csv
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import pandas as pd

from ..utils import compute_sha256
from ..scientific_contract import H1_COMPLETE_DATASET_COUNT, H1_MIN_COMPLETE_DATASETS
from .linkage import LINKAGE_ALGORITHM_VERSION, validate_linkage_artifact


class ManifestValidationError(RuntimeError):
    """Raised when manifest evidence cannot authorize execution."""


def recommended_min_minority_count(
    outer_splits: int = 5,
    inner_splits: int = 3,
    min_inner_train_minority: int = 6,
) -> int:
    """Minimum dataset minority-class count so inner-train retains >= min_inner_train_minority."""
    for name, val, lo in (
        ("outer_splits", outer_splits, 2),
        ("inner_splits", inner_splits, 2),
        ("min_inner_train_minority", min_inner_train_minority, 1),
    ):
        if isinstance(val, bool) or not isinstance(val, int) or val < lo:
            raise ValueError(f"{name} debe ser un entero >= {lo}.")
    inner_train_frac = ((outer_splits - 1) / outer_splits) * (
        (inner_splits - 1) / inner_splits
    )
    return max(outer_splits, int(math.ceil(min_inner_train_minority / inner_train_frac)))


def recommended_min_imbalance_ratio() -> float:
    """Return v6.0 minimum IR (n_maj / n_min) for clean imbalanced benchmark coverage (IR >= 1.15).

    After Plan A Hamilton allocation eliminated Mode-2 np.rint crashes in ADASYN,
    IR >= 1.15 retains all 37 clean imbalanced radMLBench cohorts with zero outer or inner
    structural-zero resampling folds (min inner G >= 4 across 5x15x3 nested CV), zero
    inner-fold minority-class inversions (excluding WORC-Melanoma IR=1.021), and automatic
    pre-manifest exclusion of BraTS-2021 (IR=1.091) eliminating the BraTS/UPENN overlap pair,
    while evaluating pre-specified IR strata ([1.15, 1.50), [1.50, 1.85), >= 1.85) and the
    v5.2 parity stratum (IR >= 1.50).
    """
    return 1.15


@dataclass(frozen=True)
class ManifestValidationReport:
    """Frame eligibility only; these counts do not certify completed H1 grids."""
    confirmatory_count: int = 0
    pilot_rerun_count: int = 0
    candidate_count: int = 0
    excluded_primary_count: int = 0
    eligible_confirmatory_count: int = 0
    eligible_pilot_rerun_count: int = 0
    checked_dataset_count: int = 0
    phase_counts: Dict[str, int] = field(default_factory=dict)
    missing_files: List[str] = field(default_factory=list)
    pending_hashes: List[str] = field(default_factory=list)
    data_hash_mismatches: List[str] = field(default_factory=list)
    missing_feature_schemas: List[str] = field(default_factory=list)
    pending_feature_schema_hashes: List[str] = field(default_factory=list)
    feature_schema_hash_mismatches: List[str] = field(default_factory=list)
    missing_linkage_artifacts: List[str] = field(default_factory=list)
    pending_linkage_hashes: List[str] = field(default_factory=list)
    linkage_hash_mismatches: List[str] = field(default_factory=list)
    missing_provenance: Dict[str, List[str]] = field(default_factory=dict)
    unresolved_overlap: List[str] = field(default_factory=list)
    insufficient_minority_count: List[str] = field(default_factory=list)
    min_minority_count_enforced: Optional[int] = None
    insufficient_imbalance_ratio: List[str] = field(default_factory=list)
    min_imbalance_ratio_enforced: Optional[float] = None
    errors: List[str] = field(default_factory=list)
    required_complete_dataset_count: int = H1_COMPLETE_DATASET_COUNT
    eligible_confirmatory_ids: Tuple[str, ...] = ()

    @property
    def is_valid(self) -> bool:
        return not self.errors


REQUIRED_COLUMN_ORDER: Tuple[str, ...] = (
    "dataset_id", "cohort_family", "feature_extraction_family", "n_samples",
    "n_subjects", "n_features", "n_positives", "p_over_n_ratio", "imbalance_ratio",
    "patient_id_column", "requires_group_kfold", "phase", "sha256_checksum", "status",
    "source_name", "source_version", "target_column", "target_definition",
    "endpoint_definition", "unit_of_analysis", "feature_extractor_provenance",
    "image_provenance", "mask_provenance", "scanner_metadata_availability",
    "voxel_spacing_policy", "discretization_policy", "segmentation_policy",
    "harmonization_policy", "inclusion_criteria", "exclusion_criteria",
    "expected_file_path", "license_access_notes", "feature_schema_path",
    "feature_schema_sha256", "overlap_status", "linkage_artifact_path",
    "linkage_artifact_sha256", "linkage_algorithm_version", "linkage_approval_status",
    "linkage_approver_role", "artifact_status",
)
REQUIRED_COLUMNS = set(REQUIRED_COLUMN_ORDER)
BLOCKING_TOKENS = {
    "", "PENDING", "PENDING_EVIDENCE", "UNKNOWN", "UNRESOLVED", "N/A_PENDING"
}
INDEPENDENCE_STATES = {"INDEPENDENT_VERIFIED", "DEDUPLICATED", "EXCLUDED_PRIMARY", "NOT_APPLICABLE"}
ALLOWED_PHASES = {
    "confirmatory", "pilot_rerun", "confirmatory_candidate", "smoke_test",
    "pilot_engineering",
}
TRUE_TOKENS = {"TRUE", "1", "YES"}
FALSE_TOKENS = {"FALSE", "0", "NO"}
PROVENANCE_FIELDS = (
    "cohort_family", "feature_extraction_family", "source_name", "source_version",
    "target_column", "target_definition", "endpoint_definition", "unit_of_analysis",
    "patient_id_column", "feature_extractor_provenance", "image_provenance",
    "mask_provenance", "scanner_metadata_availability", "voxel_spacing_policy",
    "discretization_policy", "segmentation_policy", "harmonization_policy",
    "inclusion_criteria", "exclusion_criteria", "license_access_notes",
)


def _text(value: object) -> str:
    return "" if pd.isna(value) else str(value).strip()


def _read_exact_csv(path: Path) -> Tuple[Optional[pd.DataFrame], List[str]]:
    """Validate RFC-style row width before pandas can normalize malformed input."""
    errors: List[str] = []
    try:
        with path.open("r", encoding="utf-8", newline="") as handle:
            rows = list(csv.reader(handle, strict=True))
    except (OSError, UnicodeError, csv.Error) as exc:
        raise ManifestValidationError(f"El manifiesto no es un CSV legible: {path}") from exc
    if not rows:
        return None, ["el manifiesto está vacío"]
    header = rows[0]
    if tuple(header) != REQUIRED_COLUMN_ORDER:
        errors.append(
            "header CSV no coincide exactamente con el esquema requerido: "
            f"esperado={list(REQUIRED_COLUMN_ORDER)}, recibido={header}"
        )
    for line_number, row in enumerate(rows[1:], start=2):
        if len(row) != len(header):
            errors.append(
                f"línea {line_number}: field_count={len(row)}, esperado={len(header)}"
            )
    if errors:
        return None, errors
    return pd.DataFrame(rows[1:], columns=header, dtype=str), []


def _safe_relative(root: Path, value: str) -> Optional[Path]:
    relative = Path(value)
    if not value or relative.is_absolute() or ".." in relative.parts:
        return None
    resolved = (root / relative).resolve()
    if root.resolve() not in resolved.parents:
        return None
    return resolved


def _validate_related_artifact(
    root: Path,
    dataset_id: str,
    label: str,
    relative_value: str,
    expected_hash: str,
    errors: List[str],
) -> Tuple[str, Optional[Path]]:
    """Return MISSING, PENDING_HASH, HASH_MISMATCH, or VALID separately."""
    actual = _safe_relative(root, relative_value)
    if actual is None or relative_value.upper() in BLOCKING_TOKENS | {"NOT_APPLICABLE"}:
        errors.append(f"{dataset_id}: falta artefacto de {label} con ruta segura")
        return "MISSING", None
    if not actual.is_file():
        errors.append(f"{dataset_id}: falta artefacto de {label}: {relative_value}")
        return "MISSING", actual
    if len(expected_hash) != 64 or any(c not in "0123456789abcdef" for c in expected_hash):
        errors.append(f"{dataset_id}: SHA-256 del artefacto de {label} pendiente o malformado")
        return "PENDING_HASH", actual
    if compute_sha256(str(actual)).lower() != expected_hash:
        errors.append(f"{dataset_id}: SHA-256 del artefacto de {label} no coincide")
        return "HASH_MISMATCH", actual
    return "VALID", actual


def validate_manifest(
    manifest_path: str,
    cache_dir: str,
    mode: str = "confirmatory",
    dataset_id: Optional[str] = None,
    min_minority_count: Optional[int] = None,
    min_imbalance_ratio: Optional[float] = None,
    min_datasets: int = H1_MIN_COMPLETE_DATASETS,
) -> ManifestValidationReport:
    """Validate exact structure, paths, hashes, provenance, counts, and linkage."""
    if mode not in {"confirmatory", "smoke_test", "pilot_engineering"}:
        raise ValueError("mode debe ser confirmatory, smoke_test o pilot_engineering.")
    if mode == "pilot_engineering" and dataset_id is None:
        raise ValueError("pilot_engineering exige un dataset_id explícito.")
    if isinstance(min_datasets, bool) or not isinstance(min_datasets, int) or min_datasets < 1:
        raise ValueError("min_datasets debe ser un entero >= 1.")
    if min_minority_count is not None and (
        isinstance(min_minority_count, bool)
        or not isinstance(min_minority_count, int)
        or min_minority_count < 1
    ):
        raise ValueError("min_minority_count debe ser None o un entero positivo.")
    if min_imbalance_ratio is not None and (
        isinstance(min_imbalance_ratio, bool)
        or not isinstance(min_imbalance_ratio, (int, float))
        or not math.isfinite(float(min_imbalance_ratio))
        or float(min_imbalance_ratio) <= 1.0
    ):
        raise ValueError("min_imbalance_ratio debe ser None o un número finito > 1.0.")
    manifest = Path(manifest_path)
    cache = Path(cache_dir).resolve()
    if not manifest.is_file():
        raise FileNotFoundError(f"Manifiesto no encontrado: {manifest}")
    df, structural_errors = _read_exact_csv(manifest)
    if df is None:
        return ManifestValidationReport(
            errors=sorted(set(structural_errors)),
            required_complete_dataset_count=int(min_datasets),
        )

    errors: List[str] = []
    missing_files: List[str] = []
    pending_hashes: List[str] = []
    data_hash_mismatches: List[str] = []
    missing_schemas: List[str] = []
    pending_schema_hashes: List[str] = []
    schema_hash_mismatches: List[str] = []
    missing_linkage: List[str] = []
    pending_linkage_hashes: List[str] = []
    linkage_hash_mismatches: List[str] = []
    missing_provenance: Dict[str, List[str]] = {}
    unresolved_overlap: List[str] = []
    insufficient_minority_count: List[str] = []
    insufficient_imbalance_ratio: List[str] = []

    duplicates = sorted(df.loc[df["dataset_id"].duplicated(keep=False), "dataset_id"].unique())
    if duplicates:
        errors.append(f"dataset_id duplicados: {duplicates}")
    phase_counts = {str(key): int(value) for key, value in df["phase"].value_counts().items()}
    invalid_phases = sorted(set(df["phase"]).difference(ALLOWED_PHASES))
    if invalid_phases:
        errors.append(f"phases inválidas: {invalid_phases}")
    excluded_mask = df["overlap_status"].str.strip().str.upper().eq("EXCLUDED_PRIMARY")
    confirmatory_count = int(((df["phase"] == "confirmatory") & ~excluded_mask).sum())
    pilot_count = int(((df["phase"] == "pilot_rerun") & ~excluded_mask).sum())
    candidate_count = int((df["phase"] == "confirmatory_candidate").sum())
    excluded_count = int(excluded_mask.sum())

    if dataset_id is not None:
        selected = df.loc[df["dataset_id"] == dataset_id]
        if len(selected) != 1:
            errors.append(f"dataset solicitado ausente o duplicado: {dataset_id}")
        elif mode == "smoke_test" and _text(selected.iloc[0]["phase"]) != "smoke_test":
            errors.append(f"{dataset_id}: no está declarado como smoke_test")
        elif (
            mode == "pilot_engineering"
            and _text(selected.iloc[0]["phase"]) != "pilot_engineering"
        ):
            errors.append(f"{dataset_id}: no está declarado como pilot_engineering")
    elif mode == "smoke_test":
        selected = df.loc[df["phase"] == "smoke_test"]
    else:
        selected = df.loc[df["phase"].isin(["confirmatory", "pilot_rerun", "confirmatory_candidate"])]
        if confirmatory_count < min_datasets:
            errors.append(
                f"diseño incompleto: marco confirmatorio declarado={confirmatory_count}, "
                f"mínimo {min_datasets} para análisis confirmatorio"
            )
        if min_datasets == H1_COMPLETE_DATASET_COUNT and pilot_count != 0 and int((df["phase"] == "pilot_rerun").sum()) != 7:
            errors.append(
                f"diseño piloto inválido: pilot_rerun={pilot_count}, "
                f"declarados={int((df['phase'] == 'pilot_rerun').sum())}, esperado 0 o 7"
            )
        if candidate_count:
            errors.append(f"{candidate_count} datasets permanecen como confirmatory_candidate")

    for _, row in selected.iterrows():
        ds = _text(row["dataset_id"])
        if not ds:
            errors.append("fila con dataset_id vacío")
            continue
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", ds):
            errors.append(f"{ds}: dataset_id no es un identificador estable y seguro")
        phase = _text(row["phase"])
        if phase not in ALLOWED_PHASES:
            errors.append(f"{ds}: phase inválida: {phase or 'VACÍA'}")
        excluded = _text(row["overlap_status"]).upper() == "EXCLUDED_PRIMARY"
        if excluded:
            if _text(row["status"]).upper() != "EXCLUDED_PRIMARY_APPROVED":
                errors.append(f"{ds}: exclusión primaria no tiene estado aprobado")
            if _text(row["exclusion_criteria"]).upper() in BLOCKING_TOKENS:
                errors.append(f"{ds}: exclusión primaria carece de justificación")

        if mode == "confirmatory" and phase != "smoke_test" and not excluded:
            missing = [
                field for field in PROVENANCE_FIELDS
                if _text(row[field]).upper() in BLOCKING_TOKENS
            ]
            if missing:
                missing_provenance[ds] = sorted(missing)
                for field in missing:
                    errors.append(f"{ds}: {field} ausente o pendiente")

        group_flag = _text(row["requires_group_kfold"]).upper()
        if group_flag not in TRUE_TOKENS | FALSE_TOKENS:
            errors.append(f"{ds}: requires_group_kfold inválido")
        if _text(row["patient_id_column"]).upper() in BLOCKING_TOKENS:
            errors.append(f"{ds}: patient_id_column requerido para verificar sujetos/grupos")
        try:
            n_samples = int(_text(row["n_samples"]))
            n_subjects = int(_text(row["n_subjects"]))
            n_features = int(_text(row["n_features"]))
            n_positives = int(_text(row["n_positives"]))
            if (
                n_samples < 2 or n_subjects < 2 or n_subjects > n_samples or n_features < 1
                or not 0 < n_positives < n_samples
            ):
                raise ValueError
        except ValueError:
            errors.append(f"{ds}: n_samples/n_subjects/n_features/n_positives inválidos")
        else:
            n_minority = min(n_positives, n_samples - n_positives)
            n_majority = n_samples - n_minority
            if (
                min_minority_count is not None
                and mode != "smoke_test"
                and not excluded
                and n_minority < min_minority_count
            ):
                insufficient_minority_count.append(ds)
                errors.append(
                    f"{ds}: clase minoritaria insuficiente (n_minority={n_minority} < "
                    f"min_minority_count={min_minority_count})"
                )
            if (
                min_imbalance_ratio is not None
                and mode != "smoke_test"
                and not excluded
            ):
                obs_ir = (float(n_majority) / float(n_minority)) if n_minority > 0 else 0.0
                if obs_ir < float(min_imbalance_ratio):
                    insufficient_imbalance_ratio.append(ds)
                    errors.append(
                        f"{ds}: razón de desbalance insuficiente (IR={obs_ir:.2f} < "
                        f"min_imbalance_ratio={float(min_imbalance_ratio):.2f})"
                    )

        relative_value = _text(row["expected_file_path"])
        expected_hash = _text(row["sha256_checksum"]).lower()
        valid_hash = len(expected_hash) == 64 and all(c in "0123456789abcdef" for c in expected_hash)
        if not valid_hash:
            pending_hashes.append(ds)
            errors.append(f"{ds}: SHA-256 pendiente o malformado")
        actual = _safe_relative(cache, relative_value)
        if actual is None:
            errors.append(f"{ds}: expected_file_path no es una ruta relativa segura")
        elif not actual.is_file():
            missing_files.append(ds)
            errors.append(f"{ds}: archivo ausente: {relative_value}")
        elif valid_hash and compute_sha256(str(actual)).lower() != expected_hash:
            data_hash_mismatches.append(ds)
            errors.append(f"{ds}: SHA-256 no coincide")

        overlap_state = _text(row["overlap_status"]).upper()
        if mode != "smoke_test" and overlap_state not in INDEPENDENCE_STATES:
            unresolved_overlap.append(ds)
            errors.append(f"{ds}: overlap_status={overlap_state or 'VACÍO'} bloquea independencia")
        artifact_status = _text(row["artifact_status"]).upper()
        if not excluded and mode != "smoke_test" and artifact_status != "PRESENT_VERIFIED":
            if artifact_status == "PRESENT_HASHED_UNAPPROVED":
                errors.append(
                    f"{ds}: bytes locales hasheados, pero artifact_status="
                    "PRESENT_HASHED_UNAPPROVED no autoriza elegibilidad"
                )
            else:
                errors.append(f"{ds}: artifact_status no es PRESENT_VERIFIED")

        if mode != "smoke_test" and not excluded:
            schema_status, _ = _validate_related_artifact(
                manifest.parent,
                ds,
                "feature schema",
                _text(row["feature_schema_path"]),
                _text(row["feature_schema_sha256"]).lower(),
                errors,
            )
            if schema_status == "MISSING":
                missing_schemas.append(ds)
            elif schema_status == "PENDING_HASH":
                pending_schema_hashes.append(ds)
            elif schema_status == "HASH_MISMATCH":
                schema_hash_mismatches.append(ds)

    included = selected.loc[
        selected["overlap_status"].str.strip().str.upper() != "EXCLUDED_PRIMARY"
    ]
    family_error_datasets: set[str] = set()
    for family, family_rows in included.groupby("cohort_family"):
        if _text(family).upper() in BLOCKING_TOKENS:
            continue
        family_datasets = family_rows["dataset_id"].astype(str).tolist()
        needs_linkage = len(family_rows) > 1 or any(
            _text(value).upper() in {"INDEPENDENT_VERIFIED", "DEDUPLICATED"}
            for value in family_rows["overlap_status"]
        )
        if len(family_rows) > 1:
            states = {_text(value).upper() for value in family_rows["overlap_status"]}
            if not states.issubset({"INDEPENDENT_VERIFIED", "DEDUPLICATED"}):
                unresolved_overlap.extend(family_datasets)
                family_error_datasets.update(family_datasets)
                errors.append(f"familia {family}: múltiples datasets sin independencia documentada")
        if mode == "smoke_test" or not needs_linkage:
            continue
        validated_paths: Dict[str, Path] = {}
        for _, family_row in family_rows.iterrows():
            family_ds = _text(family_row["dataset_id"])
            linkage_status, linkage_path = _validate_related_artifact(
                manifest.parent,
                family_ds,
                "linkage",
                _text(family_row["linkage_artifact_path"]),
                _text(family_row["linkage_artifact_sha256"]).lower(),
                errors,
            )
            if linkage_status == "MISSING":
                missing_linkage.append(family_ds)
            elif linkage_status == "PENDING_HASH":
                pending_linkage_hashes.append(family_ds)
            elif linkage_status == "HASH_MISMATCH":
                linkage_hash_mismatches.append(family_ds)
            elif linkage_path is not None:
                validated_paths[family_ds] = linkage_path
            if _text(family_row["linkage_algorithm_version"]) != LINKAGE_ALGORITHM_VERSION:
                errors.append(f"{family_ds}: linkage_algorithm_version ausente o no soportado")
            if _text(family_row["linkage_approval_status"]).upper() != "APPROVED":
                errors.append(f"{family_ds}: linkage_approval_status no es APPROVED")
            if _text(family_row["linkage_approver_role"]).upper() in BLOCKING_TOKENS:
                errors.append(f"{family_ds}: linkage_approver_role ausente")
        for linkage_path in sorted(set(validated_paths.values())):
            try:
                linkage_issues = validate_linkage_artifact(
                    linkage_path,
                    expected_family=str(family),
                    expected_datasets=family_datasets,
                    require_approved=True,
                )
            except Exception as exc:
                family_error_datasets.update(family_datasets)
                errors.append(f"familia {family}: linkage ilegible: {type(exc).__name__}: {exc}")
            else:
                if linkage_issues:
                    family_error_datasets.update(family_datasets)
                errors.extend(f"familia {family}: {issue}" for issue in linkage_issues)

    dataset_errors = {
        _text(dataset): (
            _text(dataset) in family_error_datasets
            or any(error.startswith(f"{_text(dataset)}:") for error in errors)
        )
        for dataset in selected["dataset_id"]
    }
    eligible_confirmatory = int(
        sum(
            phase == "confirmatory" and not excluded and not dataset_errors.get(str(ds), True)
            for ds, phase, excluded in zip(df["dataset_id"], df["phase"], excluded_mask)
        )
    )
    eligible_pilot = int(
        sum(
            phase == "pilot_rerun" and not excluded and not dataset_errors.get(str(ds), True)
            for ds, phase, excluded in zip(df["dataset_id"], df["phase"], excluded_mask)
        )
    )
    eligible_ids = tuple(
        str(ds) for ds, phase, excluded in zip(df["dataset_id"], df["phase"], excluded_mask)
        if phase == "confirmatory" and not excluded and not dataset_errors.get(str(ds), True)
    )
    if mode == "confirmatory" and dataset_id is None and eligible_confirmatory < min_datasets:
        errors.append(
            f"diseño incompleto: marco confirmatorio elegible={eligible_confirmatory}, "
            f"mínimo {min_datasets} para H1"
        )
    return ManifestValidationReport(
        confirmatory_count=confirmatory_count,
        pilot_rerun_count=pilot_count,
        candidate_count=candidate_count,
        excluded_primary_count=excluded_count,
        eligible_confirmatory_count=eligible_confirmatory,
        eligible_pilot_rerun_count=eligible_pilot,
        checked_dataset_count=len(selected),
        phase_counts=phase_counts,
        missing_files=sorted(set(missing_files)),
        pending_hashes=sorted(set(pending_hashes)),
        data_hash_mismatches=sorted(set(data_hash_mismatches)),
        missing_feature_schemas=sorted(set(missing_schemas)),
        pending_feature_schema_hashes=sorted(set(pending_schema_hashes)),
        feature_schema_hash_mismatches=sorted(set(schema_hash_mismatches)),
        missing_linkage_artifacts=sorted(set(missing_linkage)),
        pending_linkage_hashes=sorted(set(pending_linkage_hashes)),
        linkage_hash_mismatches=sorted(set(linkage_hash_mismatches)),
        missing_provenance={key: value for key, value in sorted(missing_provenance.items())},
        unresolved_overlap=sorted(set(unresolved_overlap)),
        insufficient_minority_count=sorted(set(insufficient_minority_count)),
        min_minority_count_enforced=min_minority_count,
        insufficient_imbalance_ratio=sorted(set(insufficient_imbalance_ratio)),
        min_imbalance_ratio_enforced=(
            float(min_imbalance_ratio) if min_imbalance_ratio is not None else None
        ),
        errors=sorted(set(structural_errors + errors)),
        required_complete_dataset_count=int(min_datasets),
        eligible_confirmatory_ids=eligible_ids,
    )


def validate_h1_analysis_membership(
    report: ManifestValidationReport,
    complete_dataset_ids: Sequence[str],
    *,
    design_size: Optional[int] = None,
    min_datasets: int = H1_MIN_COMPLETE_DATASETS,
) -> None:
    """Check unique complete IDs belong to the validated frame (flexible N >= 2 or exact design_size)."""
    if not report.is_valid:
        raise ManifestValidationError("El marco confirmatorio tiene controles pendientes o fallidos.")
    ids = list(complete_dataset_ids)
    if design_size is not None:
        if isinstance(design_size, bool) or not isinstance(design_size, int) or design_size < 2:
            raise ManifestValidationError("design_size debe ser un entero >= 2.")
        if len(ids) != design_size:
            raise ManifestValidationError(f"H1 requiere exactamente {design_size} datasets completos.")
    elif len(ids) < min_datasets:
        raise ManifestValidationError(
            f"H1 requiere al menos {min_datasets} datasets completos; recibió {len(ids)}."
        )
    if any(not isinstance(ds, str) or not ds.strip() or ds != ds.strip() for ds in ids):
        raise ManifestValidationError("Los IDs analíticos H1 deben ser identificadores no vacíos y exactos.")
    if len(set(ids)) != len(ids):
        raise ManifestValidationError("Los datasets completos H1 deben tener IDs únicos.")
    if not set(ids).issubset(report.eligible_confirmatory_ids):
        raise ManifestValidationError("Los datasets completos H1 no pertenecen al marco confirmatorio elegible.")


def require_valid_manifest(*args: object, **kwargs: object) -> ManifestValidationReport:
    report = validate_manifest(*args, **kwargs)
    if not report.is_valid:
        raise ManifestValidationError("; ".join(report.errors))
    return report
