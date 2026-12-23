"""Deterministic, byte-authenticated wheel evidence for environment locks."""

from __future__ import annotations

import hashlib
import json
import platform
import re
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple


class LockArtifactError(RuntimeError):
    """Raised when package artifact evidence is incomplete or contradictory."""


_PIN = re.compile(r"^([A-Za-z0-9_.-]+)==([^\s;]+)$")


def canonical_distribution_name(value: str) -> str:
    return re.sub(r"[-_.]+", "-", value).lower()


def parse_exact_requirements(path: Path) -> Dict[str, Tuple[str, str]]:
    """Return canonical name -> (declared name, exact version); reject loose pins."""
    requirements: Dict[str, Tuple[str, str]] = {}
    for line_number, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        match = _PIN.fullmatch(line)
        if not match:
            raise LockArtifactError(
                f"Requirement no exacto/no soportado en {path}:{line_number}: {line!r}"
            )
        declared, version = match.groups()
        canonical = canonical_distribution_name(declared)
        if canonical in requirements:
            raise LockArtifactError(f"Distribución duplicada en requirements: {declared}")
        requirements[canonical] = (declared, version)
    if not requirements:
        raise LockArtifactError("El archivo de requirements no contiene pins exactos.")
    return requirements


def _wheel_metadata(path: Path) -> Tuple[str, str]:
    if path.suffix.lower() != ".whl":
        raise LockArtifactError(f"Sólo se admiten wheels inspeccionables: {path.name}")
    try:
        with zipfile.ZipFile(path) as archive:
            metadata_files = sorted(
                name for name in archive.namelist() if name.endswith(".dist-info/METADATA")
            )
            if len(metadata_files) != 1:
                raise LockArtifactError(
                    f"{path.name}: se esperaba un único .dist-info/METADATA"
                )
            metadata = archive.read(metadata_files[0]).decode("utf-8")
    except (OSError, UnicodeDecodeError, zipfile.BadZipFile, KeyError) as exc:
        raise LockArtifactError(f"Wheel ilegible: {path}") from exc
    fields: Dict[str, str] = {}
    for line in metadata.splitlines():
        if ":" in line:
            key, value = line.split(":", 1)
            if key in {"Name", "Version"} and key not in fields:
                fields[key] = value.strip()
    if not fields.get("Name") or not fields.get("Version"):
        raise LockArtifactError(f"{path.name}: METADATA carece de Name/Version")
    return fields["Name"], fields["Version"]


def _wheel_tags(path: Path) -> Tuple[str, str, str]:
    stem = path.name[:-4]
    fields = stem.rsplit("-", 3)
    if len(fields) != 4 or not all(fields[-3:]):
        raise LockArtifactError(f"Nombre de wheel inválido: {path.name}")
    return fields[-3], fields[-2], fields[-1]


def wheel_is_compatible(
    python_tag: str,
    platform_tag: str,
    *,
    python_version: str,
    implementation: str,
    abi_tag: str | None = None,
    system: str | None = None,
    machine: str | None = None,
) -> bool:
    """Conservative target check; ambiguous wheels fail instead of being assumed usable."""
    major, minor, *_ = python_version.split(".")
    py_tags = set(python_tag.split("."))
    abi_tags = set(abi_tag.split(".")) if abi_tag else set()

    if abi_tag is not None and "abi3" in abi_tags:
        if implementation != "CPython" or major != "3":
            return False
        minor_int = int(minor)
        abi3_python_ok = any(
            tag in {f"py{major}", f"py{major}{minor}"}
            or (
                tag.startswith("cp3")
                and tag[3:].isdigit()
                and int(tag[3:]) <= minor_int
            )
            for tag in py_tags
        )
        if not abi3_python_ok:
            return False
    else:
        allowed_python = {f"py{major}", f"py{major}{minor}"}
        if implementation == "CPython":
            allowed_python.add(f"cp{major}{minor}")
        if not py_tags.intersection(allowed_python):
            return False
        if abi_tag is not None and "none" not in abi_tags:
            if implementation != "CPython" or f"cp{major}{minor}" not in abi_tags:
                return False

    tags = set(platform_tag.lower().split("."))
    if "any" in tags:
        return True
    target_system = (system or platform.system()).lower()
    target_machine = (machine or platform.machine()).lower().replace("amd64", "x86_64")
    if target_system == "linux":
        return any(
            ("linux" in tag or "manylinux" in tag or "musllinux" in tag)
            and target_machine in tag.replace("amd64", "x86_64")
            for tag in tags
        )
    if target_system == "darwin":
        return any("macosx" in tag and target_machine in tag for tag in tags)
    if target_system == "windows":
        expected = "win_amd64" if target_machine == "x86_64" else f"win_{target_machine}"
        return expected in tags
    return False


def artifact_record(
    path: Path,
    *,
    expected_name: str,
    expected_version: str,
    source: str,
    platform_policy: Mapping[str, Any],
) -> Dict[str, Any]:
    actual_name, actual_version = _wheel_metadata(path)
    if canonical_distribution_name(actual_name) != canonical_distribution_name(expected_name):
        raise LockArtifactError(
            f"{path.name}: distribución {actual_name} != esperada {expected_name}"
        )
    if actual_version != expected_version:
        raise LockArtifactError(
            f"{path.name}: versión {actual_version} != esperada {expected_version}"
        )
    python_tag, abi_tag, platform_tag = _wheel_tags(path)
    if not wheel_is_compatible(
        python_tag,
        platform_tag,
        python_version=str(platform_policy.get("python_version", "")),
        implementation=str(platform_policy.get("implementation", "")),
        abi_tag=abi_tag,
    ):
        raise LockArtifactError(f"{path.name}: wheel incompatible con platform_policy")
    content = path.read_bytes()
    return {
        "filename": path.name,
        "sha256": hashlib.sha256(content).hexdigest(),
        "size_bytes": len(content),
        "source": source,
        "python_tag": python_tag,
        "abi_tag": abi_tag,
        "platform_tag": platform_tag,
    }


def build_artifact_evidence(
    lock: Mapping[str, Any], artifact_directory: Path, *, source: str
) -> Dict[str, List[Dict[str, Any]]]:
    """Match every mandatory lock package to real compatible wheel bytes."""
    if not source.strip() or source.strip().upper() == "PENDING":
        raise LockArtifactError("La fuente de artefactos debe estar declarada.")
    if not artifact_directory.is_dir():
        raise LockArtifactError(f"Directorio de artefactos ausente: {artifact_directory}")
    packages = lock.get("mandatory_packages")
    policy = lock.get("platform_policy")
    if not isinstance(packages, dict) or not isinstance(policy, dict):
        raise LockArtifactError("Lock sin mandatory_packages/platform_policy válidos.")
    evidence: Dict[str, List[Dict[str, Any]]] = {}
    wheels = sorted(artifact_directory.glob("*.whl"), key=lambda path: path.name.lower())
    inspected = [(path, *_wheel_metadata(path)) for path in wheels]
    for declared_name, specification in sorted(packages.items()):
        version = specification.get("version") if isinstance(specification, dict) else None
        if not isinstance(version, str):
            raise LockArtifactError(f"{declared_name}: versión inválida en lock")
        matches = [
            path for path, name, actual_version in inspected
            if canonical_distribution_name(name) == canonical_distribution_name(declared_name)
            and actual_version == version
        ]
        if not matches:
            raise LockArtifactError(
                f"Falta wheel para {declared_name}=={version} en {artifact_directory}"
            )
        evidence[declared_name] = [
            artifact_record(
                path,
                expected_name=declared_name,
                expected_version=version,
                source=source,
                platform_policy=policy,
            )
            for path in matches
        ]
    return evidence


def apply_artifact_evidence(lock: Mapping[str, Any], evidence: Mapping[str, Sequence[Mapping[str, Any]]]) -> Dict[str, Any]:
    """Return a JSON-safe proposed lock; never mutate approval or recreation status."""
    proposed = json.loads(json.dumps(lock))
    packages = proposed["mandatory_packages"]
    if set(evidence) != set(packages):
        raise LockArtifactError("La evidencia no cubre exactamente mandatory_packages.")
    for name, records in sorted(evidence.items()):
        normalized = [dict(record) for record in records]
        packages[name]["artifacts"] = normalized
        packages[name]["artifact_sha256"] = [record["sha256"] for record in normalized]
    return proposed


def verify_artifact_directory(lock: Mapping[str, Any], artifact_directory: Path) -> List[str]:
    """Verify recorded wheel bytes, metadata, size, digest and target compatibility."""
    issues: List[str] = []
    packages = lock.get("mandatory_packages", {})
    policy = lock.get("platform_policy", {})
    for name, specification in sorted(packages.items()):
        records = specification.get("artifacts") if isinstance(specification, dict) else None
        if not isinstance(records, list) or not records:
            issues.append(f"{name}: artifacts ausentes")
            continue
        for record in records:
            filename = record.get("filename") if isinstance(record, dict) else None
            if not isinstance(filename, str) or Path(filename).name != filename:
                issues.append(f"{name}: filename de artefacto inseguro")
                continue
            path = artifact_directory / filename
            if not path.is_file():
                issues.append(f"{name}: artefacto ausente: {filename}")
                continue
            try:
                expected = artifact_record(
                    path,
                    expected_name=name,
                    expected_version=str(specification.get("version", "")),
                    source=str(record.get("source", "")),
                    platform_policy=policy,
                )
            except LockArtifactError as exc:
                issues.append(str(exc))
                continue
            for field in ("sha256", "size_bytes", "python_tag", "abi_tag", "platform_tag"):
                if record.get(field) != expected[field]:
                    issues.append(f"{name}/{filename}: {field} no coincide con bytes reales")
    return sorted(set(issues))
