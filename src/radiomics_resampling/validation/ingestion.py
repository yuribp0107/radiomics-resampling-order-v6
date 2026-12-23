"""Atomic, fail-closed onboarding of externally supplied dataset artifacts."""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any, Dict, Mapping, Sequence

import pandas as pd

from ..loaders import is_identifier_column
from .manifest import BLOCKING_TOKENS, PROVENANCE_FIELDS, REQUIRED_COLUMN_ORDER


class DatasetIngestionError(RuntimeError):
    """Raised before a manifest can claim unsupported dataset evidence."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _load_feature_schema(path: Path) -> Sequence[str]:
    try:
        schema = pd.read_csv(path, dtype=str, keep_default_na=False)
    except (OSError, UnicodeError, pd.errors.ParserError) as exc:
        raise DatasetIngestionError(f"Feature schema ilegible: {path}") from exc
    if list(schema.columns) != ["feature_name"]:
        raise DatasetIngestionError("El feature schema debe contener sólo feature_name.")
    features = schema["feature_name"].astype(str).str.strip().tolist()
    if not features or any(not value for value in features) or len(features) != len(set(features)):
        raise DatasetIngestionError("El feature schema está vacío, incompleto o duplicado.")
    return features


def _safe_destination(cache: Path, relative_value: str) -> Path:
    relative = Path(relative_value)
    destination = (cache / relative).resolve()
    if relative.is_absolute() or ".." in relative.parts or cache.resolve() not in destination.parents:
        raise DatasetIngestionError("expected_file_path no es una ruta confinada al cache.")
    if destination.suffix not in {".csv", ".gz"}:
        raise DatasetIngestionError("El artefacto debe ser .csv o .csv.gz.")
    return destination


def _required_metadata(row: Mapping[str, Any], supplied: Mapping[str, Any]) -> Dict[str, str]:
    merged = {str(key): str(value).strip() for key, value in row.items()}
    allowed = set(PROVENANCE_FIELDS)
    unknown = sorted(set(supplied).difference(allowed))
    if unknown:
        raise DatasetIngestionError(
            f"Metadata contiene campos no autorizados por onboarding: {unknown}"
        )
    for key, value in supplied.items():
        text = str(value).strip()
        if text.upper() in BLOCKING_TOKENS:
            raise DatasetIngestionError(f"{key} no puede quedar pendiente.")
        merged[key] = text
    pending = [field for field in PROVENANCE_FIELDS if merged.get(field, "").upper() in BLOCKING_TOKENS]
    if pending:
        raise DatasetIngestionError(f"Provenance obligatoria ausente: {sorted(pending)}")
    return merged


def _validate_table(
    artifact: Path,
    row: Mapping[str, str],
    feature_names: Sequence[str],
) -> Dict[str, Any]:
    try:
        table = pd.read_csv(artifact)
    except (OSError, EOFError, UnicodeError, pd.errors.ParserError) as exc:
        raise DatasetIngestionError(f"Artefacto CSV/comprimido ilegible: {artifact}") from exc
    if table.empty or table.columns.duplicated().any():
        raise DatasetIngestionError("El dataset está vacío o tiene columnas duplicadas.")
    target = row["target_column"]
    patient = row["patient_id_column"]
    absent = sorted(set(feature_names).difference(table.columns))
    forbidden = sorted(
        col
        for col in feature_names
        if col in {target, patient} or is_identifier_column(col)
    )
    if target not in table.columns or absent or forbidden:
        raise DatasetIngestionError(
            f"Esquema incompatible: target={target in table.columns}, ausentes={absent}, "
            f"features_prohibidas={forbidden}"
        )
    try:
        features = table.loc[:, feature_names].apply(pd.to_numeric, errors="raise")
    except (TypeError, ValueError) as exc:
        raise DatasetIngestionError("Las features declaradas deben ser numéricas.") from exc
    values = features.to_numpy(dtype=float)
    if not all(math.isfinite(value) or math.isnan(value) for value in values.ravel()):
        raise DatasetIngestionError("Las features contienen infinitos.")
    target_values = pd.to_numeric(table[target], errors="coerce")
    if target_values.isna().any() or set(target_values.unique()) != {0, 1}:
        raise DatasetIngestionError("El target debe contener exactamente ambas clases 0/1.")
    if patient not in table.columns:
        raise DatasetIngestionError(f"Falta patient_id_column declarada: {patient}")
    patient_values = table[patient].astype(str).str.strip()
    if table[patient].isna().any() or patient_values.eq("").any():
        raise DatasetIngestionError("La columna de sujeto contiene valores ausentes.")
    grouped = str(row["requires_group_kfold"]).upper() in {"TRUE", "1", "YES"}
    if not grouped and patient_values.duplicated().any():
        raise DatasetIngestionError(
            "Hay sujetos repetidos pero requires_group_kfold no está habilitado."
        )
    return {
        "n_samples": len(table),
        "n_subjects": int(patient_values.nunique()),
        "n_features": len(feature_names),
        "n_positives": int((target_values == 1).sum()),
    }


def _check_declared_counts(row: Mapping[str, str], observed: Mapping[str, int]) -> None:
    for field, actual in observed.items():
        declared = str(row.get(field, "")).strip()
        if declared.upper() in BLOCKING_TOKENS:
            continue
        try:
            expected = int(declared)
        except ValueError as exc:
            raise DatasetIngestionError(f"{field} declarado no es entero.") from exc
        if expected != actual:
            raise DatasetIngestionError(
                f"{field} contradice el artefacto: declarado={expected}, observado={actual}"
            )


def _checksum_content(manifest: pd.DataFrame, cache: Path) -> str:
    lines = []
    for _, row in manifest.sort_values("dataset_id").iterrows():
        if str(row["artifact_status"]).strip().upper() != "PRESENT_VERIFIED":
            continue
        expected = str(row["sha256_checksum"]).strip().lower()
        relative = str(row["expected_file_path"]).strip()
        path = _safe_destination(cache, relative)
        if not path.is_file() or _sha256(path) != expected:
            raise DatasetIngestionError(
                f"No se puede publicar checksum: {row['dataset_id']} no coincide con bytes reales."
            )
        lines.append(f"{expected}  {relative}")
    return "\n".join(lines) + ("\n" if lines else "")


def register_dataset(
    *,
    manifest_path: Path,
    cache_dir: Path,
    dataset_id: str,
    artifact_path: Path,
    feature_schema_path: Path,
    provenance: Mapping[str, Any],
    checksum_path: Path | None = None,
) -> Dict[str, Any]:
    """Register verified bytes atomically; governance fields remain untouched."""
    manifest_path = manifest_path.resolve()
    cache_dir = cache_dir.resolve()
    artifact_path = artifact_path.resolve()
    feature_schema_path = feature_schema_path.resolve()
    if not artifact_path.is_file() or not feature_schema_path.is_file():
        raise DatasetIngestionError("Artefacto de datos o feature schema ausente.")
    try:
        manifest = pd.read_csv(manifest_path, dtype=str, keep_default_na=False)
    except (OSError, UnicodeError, pd.errors.ParserError) as exc:
        raise DatasetIngestionError(f"Manifiesto ilegible: {manifest_path}") from exc
    if tuple(manifest.columns) != REQUIRED_COLUMN_ORDER:
        raise DatasetIngestionError("El manifiesto no coincide con REQUIRED_COLUMN_ORDER.")
    selected = manifest.index[manifest["dataset_id"] == dataset_id].tolist()
    if len(selected) != 1:
        raise DatasetIngestionError("dataset_id debe existir exactamente una vez en el manifiesto.")
    index = selected[0]
    original = manifest.loc[index].to_dict()
    if original["phase"] == "smoke_test":
        raise DatasetIngestionError("El onboarding real no admite filas smoke_test/sintéticas.")
    merged = _required_metadata(original, provenance)
    features = _load_feature_schema(feature_schema_path)
    observed = _validate_table(artifact_path, merged, features)
    _check_declared_counts(original, observed)
    data_hash = _sha256(artifact_path)
    schema_hash = _sha256(feature_schema_path)
    destination = _safe_destination(cache_dir, original["expected_file_path"])
    schema_directory = manifest_path.parent / "feature_schemas"
    schema_destination = schema_directory / f"{dataset_id}.features.csv"
    manifest_relative_schema = schema_destination.relative_to(manifest_path.parent).as_posix()

    if destination.exists() and _sha256(destination) != data_hash:
        raise DatasetIngestionError(
            f"Destino existente con bytes distintos; se requiere reemplazo revisado: {destination}"
        )
    if schema_destination.exists() and _sha256(schema_destination) != schema_hash:
        raise DatasetIngestionError(
            "Feature schema existente con bytes distintos; se requiere reemplazo revisado."
        )

    for field in PROVENANCE_FIELDS:
        manifest.at[index, field] = merged[field]
    for field, value in observed.items():
        manifest.at[index, field] = str(value)
    manifest.at[index, "p_over_n_ratio"] = format(observed["n_features"] / observed["n_samples"], ".12g")
    negatives = observed["n_samples"] - observed["n_positives"]
    manifest.at[index, "imbalance_ratio"] = format(
        max(negatives, observed["n_positives"]) / min(negatives, observed["n_positives"]),
        ".12g",
    )
    manifest.at[index, "sha256_checksum"] = data_hash
    manifest.at[index, "feature_schema_path"] = manifest_relative_schema
    manifest.at[index, "feature_schema_sha256"] = schema_hash
    manifest.at[index, "artifact_status"] = "PRESENT_VERIFIED"

    cache_dir.mkdir(parents=True, exist_ok=True)
    schema_directory.mkdir(parents=True, exist_ok=True)
    destination.parent.mkdir(parents=True, exist_ok=True)
    staged_data = None
    staged_schema = None
    try:
        if not destination.exists():
            descriptor, name = tempfile.mkstemp(prefix=f".{destination.name}.", dir=destination.parent)
            os.close(descriptor)
            staged_data = Path(name)
            shutil.copyfile(artifact_path, staged_data)
            if _sha256(staged_data) != data_hash:
                raise DatasetIngestionError("La copia staged del dataset cambió de hash.")
        if not schema_destination.exists():
            descriptor, name = tempfile.mkstemp(prefix=f".{schema_destination.name}.", dir=schema_directory)
            os.close(descriptor)
            staged_schema = Path(name)
            shutil.copyfile(feature_schema_path, staged_schema)
            if _sha256(staged_schema) != schema_hash:
                raise DatasetIngestionError("La copia staged del schema cambió de hash.")
        if staged_data is not None:
            os.replace(staged_data, destination)
            staged_data = None
        if staged_schema is not None:
            os.replace(staged_schema, schema_destination)
            staged_schema = None
        target_checksums = checksum_path or (manifest_path.parent / "SHA256SUMS_DATASETS.txt")
        _atomic_text(target_checksums, _checksum_content(manifest, cache_dir))
        _atomic_text(manifest_path, manifest.to_csv(index=False, lineterminator="\n"))
    finally:
        if staged_data is not None:
            staged_data.unlink(missing_ok=True)
        if staged_schema is not None:
            staged_schema.unlink(missing_ok=True)

    return {
        "dataset_id": dataset_id,
        "status": "REGISTERED_VERIFIED_BYTES",
        "artifact_path": str(destination),
        "artifact_sha256": data_hash,
        "artifact_size_bytes": destination.stat().st_size,
        "feature_schema_path": str(schema_destination),
        "feature_schema_sha256": schema_hash,
        "observed_counts": observed,
        "governance_phase_unchanged": original["phase"],
        "overlap_status_unchanged": original["overlap_status"],
    }
