"""Distinguish an eligible candidate frame from the fixed complete H1 sample."""

import csv
import hashlib
import importlib.util
import itertools
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from radiomics_resampling.validation import (
    ManifestValidationError, validate_manifest, validate_h1_analysis_membership,
)
from radiomics_resampling.validation.manifest import REQUIRED_COLUMN_ORDER


def synthetic_manifest(tmp_path, size, *, pilots=0, candidates=0, excluded=0):
    """Synthetic independent fixtures only; never approvals of real cohorts."""
    data = tmp_path / "synthetic.csv"
    data.write_text("id,target,x\nA,0,0\nB,1,1\nC,0,2\nD,1,3\n")
    schema = tmp_path / "features.csv"
    schema.write_text("feature_name\nx\n")
    rows = []
    for index in range(size + pilots + candidates + excluded):
        row = dict.fromkeys(REQUIRED_COLUMN_ORDER, "SYNTHETIC_TEST_ONLY")
        row.update(
            dataset_id=f"D{index:03d}", cohort_family=f"F{index:03d}",
            n_samples="4", n_subjects="4", n_features="1", n_positives="2",
            p_over_n_ratio="0.25", imbalance_ratio="1", patient_id_column="id",
            requires_group_kfold="FALSE", phase="confirmatory", status="READY",
            artifact_status="PRESENT_VERIFIED", overlap_status="NOT_APPLICABLE",
            expected_file_path=data.name,
            sha256_checksum=hashlib.sha256(data.read_bytes()).hexdigest(),
            feature_schema_path=schema.name,
            feature_schema_sha256=hashlib.sha256(schema.read_bytes()).hexdigest(),
        )
        if size <= index < size + pilots:
            row["phase"] = "pilot_rerun"
        elif size + pilots <= index < size + pilots + candidates:
            row["phase"] = "confirmatory_candidate"
        elif index >= size + pilots + candidates:
            row.update(overlap_status="EXCLUDED_PRIMARY", status="EXCLUDED_PRIMARY_APPROVED")
        rows.append(row)
    path = tmp_path / "manifest.csv"
    write_rows(path, rows)
    return path, rows


def write_rows(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=REQUIRED_COLUMN_ORDER)
        writer.writeheader()
        writer.writerows(rows)


@pytest.mark.parametrize("size,valid", [(20, False), (39, False), (40, True), (60, True)])
def test_frame_is_at_least_40_not_exactly_20_or_40(tmp_path, size, valid):
    path, _ = synthetic_manifest(tmp_path, size)
    report = validate_manifest(str(path), str(tmp_path), min_datasets=40)
    assert report.is_valid is valid, report.errors
    assert report.confirmatory_count == size
    assert report.eligible_confirmatory_count == size
    assert len(report.eligible_confirmatory_ids) == size
    assert report.required_complete_dataset_count == 40


def test_larger_frame_permits_exactly_40_complete_members(tmp_path):
    path, _ = synthetic_manifest(tmp_path, 60)
    report = validate_manifest(str(path), str(tmp_path))
    # Later IDs can be reached after documented earlier failures; order is a separate gate.
    validate_h1_analysis_membership(
        report, list(report.eligible_confirmatory_ids[20:]), design_size=40
    )


@pytest.mark.parametrize("size", [20, 39, 41, 60])
def test_analysis_rejects_any_size_other_than_40(tmp_path, size):
    path, _ = synthetic_manifest(tmp_path, 60)
    report = validate_manifest(str(path), str(tmp_path))
    with pytest.raises(ManifestValidationError, match="exactamente 40"):
        validate_h1_analysis_membership(
            report, list(report.eligible_confirmatory_ids[:size]), design_size=40
        )


@pytest.mark.parametrize("mutation", ["duplicate", "foreign", "pilot", "design20"])
def test_analytic_membership_rejects_invalid_selection(tmp_path, mutation):
    path, _ = synthetic_manifest(tmp_path, 60, pilots=7)
    report = validate_manifest(str(path), str(tmp_path))
    assert report.is_valid, report.errors
    ids = list(report.eligible_confirmatory_ids[:40])
    design_size = 40
    if mutation == "duplicate":
        ids[-1] = ids[0]
    elif mutation == "foreign":
        ids[-1] = "FOREIGN"
    elif mutation == "pilot":
        ids[-1] = "D060"
    else:
        design_size = 20
    with pytest.raises(ManifestValidationError):
        validate_h1_analysis_membership(report, ids, design_size=design_size)


def test_pilots_exclusions_and_pending_candidates_do_not_fill_frame(tmp_path):
    path, _ = synthetic_manifest(tmp_path, 39, pilots=7, candidates=1, excluded=1)
    report = validate_manifest(str(path), str(tmp_path), min_datasets=40)
    assert not report.is_valid
    assert report.confirmatory_count == report.eligible_confirmatory_count == 39
    assert report.candidate_count == 1
    assert report.pilot_rerun_count == 7
    assert report.excluded_primary_count == 1
    assert "D047" not in report.eligible_confirmatory_ids


@pytest.mark.parametrize("defect", ["hash", "provenance", "approval", "overlap", "schema"])
def test_40_declared_does_not_bypass_eligibility(tmp_path, defect):
    path, rows = synthetic_manifest(tmp_path, 40)
    field, value = {
        "hash": ("sha256_checksum", "0" * 64),
        "provenance": ("source_name", "PENDING"),
        "approval": ("artifact_status", "PRESENT_HASHED_UNAPPROVED"),
        "overlap": ("overlap_status", "UNRESOLVED"),
        "schema": ("feature_schema_path", "missing.csv"),
    }[defect]
    rows[0][field] = value
    write_rows(path, rows)
    report = validate_manifest(str(path), str(tmp_path), min_datasets=40)
    assert not report.is_valid
    assert report.confirmatory_count == 40
    assert report.eligible_confirmatory_count == 39
    assert any("marco confirmatorio elegible=39" in error for error in report.errors)
    with pytest.raises(ManifestValidationError, match="controles pendientes o fallidos"):
        validate_h1_analysis_membership(report, [row["dataset_id"] for row in rows], design_size=40)


def test_v5_flexible_n_default_accepts_n_ge_2_and_rejects_singleton(tmp_path):
    for sub in ("one", "two", "twelve"):
        (tmp_path / sub).mkdir(parents=True, exist_ok=True)
    path_1, _ = synthetic_manifest(tmp_path / "one", 1)
    rep_1 = validate_manifest(str(path_1), str(tmp_path / "one"))
    assert not rep_1.is_valid

    path_2, _ = synthetic_manifest(tmp_path / "two", 2)
    rep_2 = validate_manifest(str(path_2), str(tmp_path / "two"))
    assert rep_2.is_valid, rep_2.errors
    assert rep_2.required_complete_dataset_count == 2

    path_12, _ = synthetic_manifest(tmp_path / "twelve", 12, pilots=2)
    rep_12 = validate_manifest(str(path_12), str(tmp_path / "twelve"))
    assert rep_12.is_valid, rep_12.errors
    validate_h1_analysis_membership(rep_12, list(rep_12.eligible_confirmatory_ids), design_size=None)
    with pytest.raises(ManifestValidationError):
        validate_h1_analysis_membership(
            rep_12, [rep_12.eligible_confirmatory_ids[0]], design_size=None
        )
    with pytest.raises(ManifestValidationError):
        validate_h1_analysis_membership(
            rep_12,
            [*rep_12.eligible_confirmatory_ids[:11], rep_12.eligible_confirmatory_ids[0]],
            design_size=None,
        )
    with pytest.raises(ManifestValidationError):
        validate_h1_analysis_membership(
            rep_12,
            [*rep_12.eligible_confirmatory_ids[:11], "D012"],
            design_size=None,
        )
