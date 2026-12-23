"""Hash-bound environment-lock validation and runtime metadata capture."""

from __future__ import annotations

import hashlib
import json
import platform
import sys
from dataclasses import asdict, dataclass
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any, Dict, List, Mapping


class EnvironmentLockError(RuntimeError):
    """Raised when the active runtime cannot reproduce the approved lock."""


@dataclass(frozen=True)
class EnvironmentValidationReport:
    lock_path: str
    lock_sha256: str
    lock_approval_status: str
    recreation_status: str
    expected_python: str
    active_python: str
    package_versions: Dict[str, str]
    package_mismatches: Dict[str, Dict[str, str]]
    missing_packages: List[str]
    artifact_hashes_complete: bool
    issues: List[str]

    @property
    def is_valid(self) -> bool:
        return not self.issues

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _valid_sha256(value: Any) -> bool:
    text = str(value).lower()
    return len(text) == 64 and all(character in "0123456789abcdef" for character in text)


def _confined_file(root: Path, relative_value: Any, label: str, issues: List[str]) -> Path:
    relative = Path(str(relative_value))
    resolved = (root / relative).resolve()
    if relative.is_absolute() or ".." in relative.parts or root not in resolved.parents:
        issues.append(f"{label} no es una ruta relativa confinada")
    elif not resolved.is_file():
        issues.append(f"{label} ausente: {relative}")
    return resolved


def validate_active_environment(
    config: Mapping[str, Any],
    project_root: str,
    *,
    require_approved: bool = True,
) -> EnvironmentValidationReport:
    """Compare Python and installed distributions with the hash-bound lock."""
    root = Path(project_root).resolve()
    reproducibility = config.get("reproducibility", {})
    issues: List[str] = []
    lock_path = _confined_file(
        root, reproducibility.get("dependency_lock", "PENDING"), "dependency lock", issues
    )
    lock_hash = hashlib.sha256(lock_path.read_bytes()).hexdigest() if lock_path.is_file() else "MISSING"
    expected_lock_hash = str(reproducibility.get("dependency_lock_sha256", "")).lower()
    if not _valid_sha256(expected_lock_hash) or lock_hash != expected_lock_hash:
        issues.append("dependency_lock_sha256 no coincide con el archivo")
    try:
        lock = json.loads(lock_path.read_text(encoding="utf-8")) if lock_path.is_file() else {}
    except (OSError, json.JSONDecodeError) as exc:
        raise EnvironmentLockError(f"Lock de entorno ilegible: {lock_path}") from exc
    if lock.get("lock_format") != "radiomics-resampling-environment-lock-v1":
        issues.append("lock_format no está reconocido")
    if lock.get("schema_version") != 1:
        issues.append("schema_version del lock debe ser 1")

    requirements_path = _confined_file(
        root,
        lock.get("candidate_requirements_file", "PENDING"),
        "candidate requirements",
        issues,
    )
    if requirements_path.is_file():
        requirements_hash = hashlib.sha256(requirements_path.read_bytes()).hexdigest()
        if requirements_hash != str(lock.get("candidate_requirements_sha256", "")).lower():
            issues.append("candidate_requirements_sha256 no coincide")

    config_approval = str(reproducibility.get("dependency_lock_approval", "PENDING"))
    lock_approval = str(lock.get("approval_status", "PENDING"))
    recreation_status = str(lock.get("recreation_status", "NOT_TESTED"))
    if require_approved:
        if config_approval != "APPROVED" or lock_approval != "APPROVED":
            issues.append("el lock no tiene aprobación dual de configuración y archivo")
        if recreation_status != "PASSED_CLEAN_RECREATION":
            issues.append("el entorno no acredita una recreación limpia")

    platform_policy = lock.get("platform_policy", {})
    expected_python = str(platform_policy.get("python_version", ""))
    active_python = platform.python_version()
    if platform_policy.get("implementation") != platform.python_implementation():
        issues.append("la implementación de Python no coincide con el lock")
    if active_python != expected_python:
        issues.append(f"Python activo {active_python} != lock {expected_python}")

    packages = lock.get("mandatory_packages")
    if not isinstance(packages, dict) or not packages:
        if require_approved:
            raise EnvironmentLockError("El lock no declara mandatory_packages.")
        issues.append("el lock no declara mandatory_packages")
        packages = {}
    observed: Dict[str, str] = {}
    missing: List[str] = []
    mismatches: Dict[str, Dict[str, str]] = {}
    artifact_hashes_complete = bool(packages)
    for distribution, specification in sorted(packages.items()):
        if not isinstance(specification, dict) or not isinstance(specification.get("version"), str):
            issues.append(f"{distribution}: especificación de versión inválida")
            continue
        expected_version = specification["version"]
        hashes = specification.get("artifact_sha256")
        if not isinstance(hashes, list) or not hashes or not all(_valid_sha256(value) for value in hashes):
            artifact_hashes_complete = False
        try:
            installed = version(distribution)
        except PackageNotFoundError:
            installed = "NOT_INSTALLED"
            missing.append(distribution)
        observed[distribution] = installed
        if installed != expected_version:
            mismatches[distribution] = {"expected": expected_version, "observed": installed}
    if missing:
        issues.append(f"dependencias obligatorias ausentes: {missing}")
    if mismatches:
        issues.append(f"versiones no coincidentes: {sorted(mismatches)}")
    if require_approved and not artifact_hashes_complete:
        issues.append("el lock no contiene hashes SHA-256 de artefactos para todas las dependencias")

    optional = lock.get("optional_model_dependencies", {})
    xgb = optional.get("XGB", {}) if isinstance(optional, dict) else {}
    model_inclusion = config.get("models", {}).get("XGB", {}).get("inclusion")
    if model_inclusion == "INCLUDED":
        if xgb.get("approval_status") != "APPROVED" or not isinstance(xgb.get("version"), str):
            issues.append("XGB está incluido pero xgboost no está aprobado/pinneado en el lock")
        else:
            xgb_hashes = xgb.get("artifact_sha256")
            if (
                not isinstance(xgb_hashes, list)
                or not xgb_hashes
                or not all(_valid_sha256(value) for value in xgb_hashes)
            ):
                artifact_hashes_complete = False
                if require_approved:
                    issues.append("xgboost no contiene hashes SHA-256 de artefactos en el lock")
            try:
                installed_xgb = version(str(xgb.get("distribution", "xgboost")))
            except PackageNotFoundError:
                installed_xgb = "NOT_INSTALLED"
            observed["xgboost"] = installed_xgb
            if installed_xgb != xgb["version"]:
                mismatches["xgboost"] = {"expected": xgb["version"], "observed": installed_xgb}
                issues.append("xgboost activo no coincide con el lock")

    return EnvironmentValidationReport(
        lock_path=str(lock_path),
        lock_sha256=lock_hash,
        lock_approval_status=f"config={config_approval};lock={lock_approval}",
        recreation_status=recreation_status,
        expected_python=expected_python,
        active_python=active_python,
        package_versions=observed,
        package_mismatches=mismatches,
        missing_packages=missing,
        artifact_hashes_complete=artifact_hashes_complete,
        issues=sorted(set(issues)),
    )


def require_active_environment(config: Mapping[str, Any], project_root: str) -> EnvironmentValidationReport:
    report = validate_active_environment(config, project_root, require_approved=True)
    if not report.is_valid:
        raise EnvironmentLockError("; ".join(report.issues))
    return report


def runtime_environment_metadata(
    config: Mapping[str, Any], project_root: str
) -> Dict[str, Any]:
    """Capture platform, package versions, lock hash, and non-authorizing diagnostics."""
    report = validate_active_environment(config, project_root, require_approved=False)
    return {
        "python_executable": sys.executable,
        "python_version": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "platform": platform.platform(),
        "dependency_lock_path": report.lock_path,
        "dependency_lock_sha256": report.lock_sha256,
        "package_versions": report.package_versions,
        "active_environment_matches_candidate_versions": not (
            report.package_mismatches or report.missing_packages
        ),
        "environment_validation_issues": report.issues,
    }
