import hashlib
import json
import platform
import zipfile
from pathlib import Path

import pytest

from radiomics_resampling.validation.lock_artifacts import (
    LockArtifactError,
    apply_artifact_evidence,
    artifact_record,
    build_artifact_evidence,
    parse_exact_requirements,
    verify_artifact_directory,
)


def _wheel(directory: Path, name: str, version: str, tag: str = "py3-none-any") -> Path:
    filename_name = name.replace("-", "_")
    path = directory / f"{filename_name}-{version}-{tag}.whl"
    metadata_path = f"{filename_name}-{version}.dist-info/METADATA"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr(metadata_path, f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n")
    return path


def _lock():
    return {
        "approval_status": "PENDING",
        "recreation_status": "NOT_TESTED",
        "platform_policy": {"implementation": "CPython", "python_version": "3.12.2"},
        "mandatory_packages": {
            "example-package": {"version": "1.2.3", "artifact_sha256": []}
        },
    }


def test_exact_requirement_parser_rejects_ranges(tmp_path):
    requirements = tmp_path / "requirements.txt"
    requirements.write_text("Example_Package==1.2.3\n", encoding="utf-8")
    assert parse_exact_requirements(requirements)["example-package"] == (
        "Example_Package", "1.2.3"
    )
    requirements.write_text("example-package>=1.2\n", encoding="utf-8")
    with pytest.raises(LockArtifactError, match="no exacto"):
        parse_exact_requirements(requirements)


def test_artifact_evidence_hashes_real_bytes_and_preserves_pending(tmp_path):
    wheel = _wheel(tmp_path, "example-package", "1.2.3")
    lock = _lock()
    evidence = build_artifact_evidence(lock, tmp_path, source="https://index.invalid/simple")
    record = evidence["example-package"][0]
    assert record["sha256"] == hashlib.sha256(wheel.read_bytes()).hexdigest()
    assert record["size_bytes"] == wheel.stat().st_size
    proposed = apply_artifact_evidence(lock, evidence)
    assert proposed["approval_status"] == "PENDING"
    assert proposed["recreation_status"] == "NOT_TESTED"
    assert not verify_artifact_directory(proposed, tmp_path)


def test_verifier_detects_missing_and_hash_mismatch(tmp_path):
    wheel = _wheel(tmp_path, "example-package", "1.2.3")
    evidence = build_artifact_evidence(_lock(), tmp_path, source="local-test")
    proposed = apply_artifact_evidence(_lock(), evidence)
    proposed["mandatory_packages"]["example-package"]["artifacts"][0]["sha256"] = "0" * 64
    assert any("sha256" in issue for issue in verify_artifact_directory(proposed, tmp_path))
    wheel.unlink()
    assert any("artefacto ausente" in issue for issue in verify_artifact_directory(proposed, tmp_path))


def test_wrong_version_and_platform_are_rejected(tmp_path):
    wrong_version = _wheel(tmp_path, "example-package", "9.9.9")
    with pytest.raises(LockArtifactError, match="versión"):
        artifact_record(
            wrong_version,
            expected_name="example-package",
            expected_version="1.2.3",
            source="local-test",
            platform_policy=_lock()["platform_policy"],
        )
    wrong_version.unlink()
    foreign_tag = (
        "cp312-cp312-manylinux_2_17_x86_64"
        if platform.system().lower() == "windows"
        else "cp312-cp312-win_amd64"
    )
    wrong_platform = _wheel(tmp_path, "example-package", "1.2.3", foreign_tag)
    with pytest.raises(LockArtifactError, match="incompatible"):
        artifact_record(
            wrong_platform,
            expected_name="example-package",
            expected_version="1.2.3",
            source="local-test",
            platform_policy=_lock()["platform_policy"],
        )
