import gzip
import hashlib
from pathlib import Path

import pandas as pd
import pytest

from radiomics_resampling.validation.ingestion import DatasetIngestionError, register_dataset
from radiomics_resampling.validation.manifest import PROVENANCE_FIELDS, REQUIRED_COLUMN_ORDER


def _fixture(tmp_path: Path, phase: str = "confirmatory_candidate"):
    manifest_dir = tmp_path / "docs" / "manifests"
    cache = tmp_path / "data"
    manifest_dir.mkdir(parents=True)
    cache.mkdir()
    row = {column: "NOT_APPLICABLE" for column in REQUIRED_COLUMN_ORDER}
    row.update({
        "dataset_id": "REAL_A",
        "cohort_family": "FAMILY_A",
        "feature_extraction_family": "EXTRACTOR_A",
        "n_samples": "4",
        "n_subjects": "PENDING",
        "n_features": "2",
        "n_positives": "2",
        "p_over_n_ratio": "PENDING",
        "imbalance_ratio": "PENDING",
        "patient_id_column": "patient_id",
        "requires_group_kfold": "TRUE",
        "phase": phase,
        "sha256_checksum": "PENDING",
        "status": "CANDIDATE",
        "expected_file_path": "REAL_A.csv.gz",
        "feature_schema_path": "PENDING",
        "feature_schema_sha256": "PENDING",
        "overlap_status": "UNRESOLVED",
        "artifact_status": "MISSING",
    })
    for field in PROVENANCE_FIELDS:
        if row[field] == "NOT_APPLICABLE":
            row[field] = "PENDING"
    manifest = manifest_dir / "manifest.csv"
    pd.DataFrame([row], columns=REQUIRED_COLUMN_ORDER).to_csv(manifest, index=False)
    artifact = tmp_path / "incoming.csv.gz"
    table = "patient_id,target,f1,f2\nP1,0,1,2\nP1,0,2,3\nP2,1,3,4\nP2,1,4,5\n"
    with gzip.open(artifact, "wt", encoding="utf-8") as handle:
        handle.write(table)
    schema = tmp_path / "features.csv"
    schema.write_text("feature_name\nf1\nf2\n", encoding="utf-8")
    provenance = {field: f"verified-{field}" for field in PROVENANCE_FIELDS}
    provenance.update({
        "cohort_family": "FAMILY_A",
        "feature_extraction_family": "EXTRACTOR_A",
        "patient_id_column": "patient_id",
        "target_column": "target",
    })
    return manifest, cache, artifact, schema, provenance


def test_register_dataset_hashes_bytes_and_keeps_governance_blocked(tmp_path):
    manifest, cache, artifact, schema, provenance = _fixture(tmp_path)
    report = register_dataset(
        manifest_path=manifest,
        cache_dir=cache,
        dataset_id="REAL_A",
        artifact_path=artifact,
        feature_schema_path=schema,
        provenance=provenance,
    )
    destination = cache / "REAL_A.csv.gz"
    updated = pd.read_csv(manifest, dtype=str, keep_default_na=False).iloc[0]
    assert updated["sha256_checksum"] == hashlib.sha256(destination.read_bytes()).hexdigest()
    assert updated["artifact_status"] == "PRESENT_VERIFIED"
    assert updated["phase"] == "confirmatory_candidate"
    assert updated["overlap_status"] == "UNRESOLVED"
    assert report["observed_counts"] == {
        "n_samples": 4, "n_subjects": 2, "n_features": 2, "n_positives": 2
    }
    checksum = manifest.parent / "SHA256SUMS_DATASETS.txt"
    assert updated["sha256_checksum"] in checksum.read_text(encoding="utf-8")


def test_registration_is_idempotent_for_same_bytes_and_refuses_replacement(tmp_path):
    manifest, cache, artifact, schema, provenance = _fixture(tmp_path)
    arguments = dict(
        manifest_path=manifest, cache_dir=cache, dataset_id="REAL_A",
        artifact_path=artifact, feature_schema_path=schema, provenance=provenance,
    )
    first = register_dataset(**arguments)
    second = register_dataset(**arguments)
    assert first["artifact_sha256"] == second["artifact_sha256"]
    different = tmp_path / "different.csv.gz"
    with gzip.open(different, "wt", encoding="utf-8") as handle:
        handle.write("patient_id,target,f1,f2\nP1,0,9,9\nP1,0,9,9\nP2,1,9,9\nP2,1,9,9\n")
    arguments["artifact_path"] = different
    with pytest.raises(DatasetIngestionError, match="reemplazo revisado"):
        register_dataset(**arguments)


def test_registration_rejects_smoke_and_incomplete_provenance(tmp_path):
    manifest, cache, artifact, schema, provenance = _fixture(tmp_path, phase="smoke_test")
    with pytest.raises(DatasetIngestionError, match="no admite filas smoke_test"):
        register_dataset(
            manifest_path=manifest, cache_dir=cache, dataset_id="REAL_A",
            artifact_path=artifact, feature_schema_path=schema, provenance=provenance,
        )
    manifest, cache, artifact, schema, provenance = _fixture(tmp_path / "second")
    provenance.pop("license_access_notes")
    with pytest.raises(DatasetIngestionError, match="Provenance obligatoria ausente"):
        register_dataset(
            manifest_path=manifest, cache_dir=cache, dataset_id="REAL_A",
            artifact_path=artifact, feature_schema_path=schema, provenance=provenance,
        )
