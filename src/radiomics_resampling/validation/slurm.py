"""Real-scheduler and terminal-artifact validation for one non-array smoke job."""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import pandas as pd


class SlurmReadinessError(RuntimeError):
    """Raised when scheduler/accounting or smoke-result evidence is incomplete."""


def probe_scheduler(timeout_seconds: int = 10) -> Dict[str, Any]:
    """Require responsive Slurm controller and accounting clients."""
    commands = {
        "sinfo": ["sinfo", "--noheader", "--format=%P|%a|%l|%D"],
        "sacct": [
            "sacct", "--noheader", "--parsable2", "--starttime", "now-1minutes",
            "--format=JobIDRaw,State,ExitCode",
        ],
    }
    evidence: Dict[str, Any] = {}
    errors: List[str] = []
    for name, command in commands.items():
        try:
            result = subprocess.run(
                command,
                check=False,
                capture_output=True,
                text=True,
                timeout=timeout_seconds,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            errors.append(f"{name} no disponible o timeout: {type(exc).__name__}")
            continue
        evidence[name] = {
            "command": command,
            "returncode": result.returncode,
            "stdout": result.stdout.strip(),
            "stderr": result.stderr.strip(),
        }
        if result.returncode != 0:
            errors.append(f"{name} terminó con exit {result.returncode}")
        if name == "sinfo" and not result.stdout.strip():
            errors.append("sinfo no devolvió particiones/controlador verificable")
    evidence["errors"] = errors
    evidence["is_healthy"] = not errors
    return evidence


def validate_sacct_completion(job_id: str, sacct_output: str) -> Dict[str, str]:
    """Require an exact parent-job COMPLETED/0:0 record; steps cannot substitute it."""
    rows: List[Dict[str, str]] = []
    for line in sacct_output.splitlines():
        if not line.strip():
            continue
        fields = line.rstrip("|").split("|")
        if len(fields) != 3:
            raise SlurmReadinessError(f"Fila sacct malformada: {line!r}")
        rows.append({"job_id_raw": fields[0], "state": fields[1], "exit_code": fields[2]})
    parent = [row for row in rows if row["job_id_raw"] == str(job_id)]
    if len(parent) != 1:
        raise SlurmReadinessError(
            f"sacct no contiene exactamente un registro padre para job {job_id}."
        )
    record = parent[0]
    normalized_state = record["state"].split("+")[0]
    if normalized_state != "COMPLETED" or record["exit_code"] != "0:0":
        raise SlurmReadinessError(
            f"Job {job_id} no completó correctamente: state={record['state']}, "
            f"exit={record['exit_code']}."
        )
    return record


def validate_sacct_array_completion(
    array_job_id: str,
    expected_task_ids: Sequence[int],
    sacct_output: str,
) -> Dict[str, Any]:
    """Require an exact COMPLETED/0:0 parent record for every expected array task."""
    if not str(array_job_id).strip():
        raise SlurmReadinessError("array_job_id no puede estar vacío.")
    expected: List[int] = []
    for raw_task in expected_task_ids:
        if isinstance(raw_task, bool) or not isinstance(raw_task, int) or raw_task < 0:
            raise SlurmReadinessError(f"Task ID de array inválido: {raw_task!r}")
        expected.append(int(raw_task))
    if not expected or len(set(expected)) != len(expected):
        raise SlurmReadinessError("expected_task_ids debe ser no vacío y sin duplicados.")

    rows: List[Dict[str, str]] = []
    for line in sacct_output.splitlines():
        if not line.strip():
            continue
        fields = line.rstrip("|").split("|")
        if len(fields) == 3:
            job_field, state, exit_code = fields
        elif len(fields) == 4:
            _, job_field, state, exit_code = fields
        else:
            raise SlurmReadinessError(f"Fila sacct de array malformada: {line!r}")
        if "." in job_field:
            continue
        rows.append({"job_id": job_field, "state": state, "exit_code": exit_code})

    records: Dict[int, Dict[str, str]] = {}
    for task_id in expected:
        target = f"{array_job_id}_{task_id}"
        matches = [row for row in rows if row["job_id"] == target]
        if len(matches) != 1:
            raise SlurmReadinessError(
                f"sacct no contiene exactamente un registro padre para tarea {target}."
            )
        record = matches[0]
        normalized_state = record["state"].split("+")[0]
        if normalized_state != "COMPLETED" or record["exit_code"] != "0:0":
            raise SlurmReadinessError(
                f"Tarea {target} no completó correctamente: state={record['state']}, "
                f"exit={record['exit_code']}."
            )
        records[task_id] = record
    return {
        "array_job_id": str(array_job_id),
        "n_expected_tasks": len(expected),
        "completed_task_ids": expected,
        "records": records,
    }


def _hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_smoke_artifacts(output_root: str, expected_job_id: Optional[str] = None) -> Dict[str, Any]:
    """Authenticate one SUCCESS marker, hashes, and one atomic four-route OOF bundle."""
    root = Path(output_root).resolve()
    if not root.is_dir():
        raise SlurmReadinessError(f"Output root de smoke ausente: {root}")
    success = list((root / "logs").glob("status_*.SUCCESS.json"))
    failed = list((root / "logs").glob("status_*.FAILED.json"))
    running = list((root / "logs").glob("status_*.RUNNING.json"))
    if len(success) != 1 or failed or running:
        raise SlurmReadinessError(
            f"Lifecycle terminal inválido: SUCCESS={len(success)}, FAILED={len(failed)}, "
            f"RUNNING={len(running)}."
        )
    try:
        marker = json.loads(success[0].read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SlurmReadinessError("Marcador SUCCESS ilegible.") from exc
    if marker.get("run_status") != "SUCCESS":
        raise SlurmReadinessError("El marcador terminal no declara SUCCESS.")
    if marker.get("study_phase") != "smoke_test" or marker.get("execution_scope") != "NON_CONFIRMATORY_SYNTHETIC_SMOKE":
        raise SlurmReadinessError("El resultado no está aislado como smoke sintético.")
    if marker.get("slurm_array_job_id") is not None or marker.get("slurm_array_task_id") is not None:
        raise SlurmReadinessError("Un smoke real no puede ejecutarse como array.")
    if expected_job_id is not None and str(marker.get("slurm_job_id")) != str(expected_job_id):
        raise SlurmReadinessError("SLURM_JOB_ID del marcador no coincide con sacct.")

    paths = {
        "summary": Path(str(marker.get("summary_path", ""))).resolve(),
        "traces": Path(str(marker.get("traces_path", ""))).resolve(),
        "oof": Path(str(marker.get("oof_path", ""))).resolve(),
    }
    for label, path in paths.items():
        if root not in path.parents or not path.is_file():
            raise SlurmReadinessError(f"{label} ausente o fuera del output root: {path}")
        if marker.get(f"{label}_sha256") != _hash(path):
            raise SlurmReadinessError(f"SHA-256 de {label} no coincide con SUCCESS.")
    try:
        summary = json.loads(paths["summary"].read_text(encoding="utf-8"))
        oof = pd.read_csv(paths["oof"], sep="\t", dtype={"sample_id": str})
    except (OSError, json.JSONDecodeError, pd.errors.ParserError) as exc:
        raise SlurmReadinessError("Summary u OOF de smoke ilegible.") from exc
    if summary.get("run_status") != "SUCCESS" or summary.get("study_phase") != "smoke_test":
        raise SlurmReadinessError("Summary no representa smoke SUCCESS.")
    if summary.get("calibration_mode") != "CALIBRATION_FREE":
        raise SlurmReadinessError("Summary smoke debe declarar calibration_mode='CALIBRATION_FREE'.")
    required = {
        "dataset_id", "route", "repeat", "outer_fold", "sample_id", "y_true",
        "raw_prediction", "configuration_sha256", "dependency_lock_sha256",
    }
    missing = sorted(required.difference(oof.columns))
    if missing:
        raise SlurmReadinessError(f"OOF carece de columnas: {missing}")
    required_routes = ("R0_NONE", "R0_CW", "E1", "E2")
    if summary.get("route_bundle") != list(required_routes):
        raise SlurmReadinessError(
            "Summary no declara el bundle atómico R0_NONE/R0_CW/E1/E2."
        )
    repeats = int(summary.get("design", {}).get("outer_repeats", 0))
    samples = int(summary.get("n_samples", 0))
    if repeats < 1 or samples < 2 or len(oof) != len(required_routes) * repeats * samples:
        raise SlurmReadinessError(
            "OOF no tiene cobertura completa de las cuatro rutas por repetición."
        )
    if set(oof["route"].astype(str)) != set(required_routes):
        raise SlurmReadinessError("OOF no contiene exactamente las cuatro rutas requeridas.")
    if oof.duplicated(["route", "repeat", "sample_id"]).any():
        raise SlurmReadinessError("OOF contiene sujetos duplicados por ruta/repetición.")
    for repeat in range(repeats):
        reference = oof.loc[
            (oof["route"] == "R0_NONE") & (oof["repeat"] == repeat)
        ].set_index("sample_id")
        if len(reference) != samples:
            raise SlurmReadinessError(f"Cobertura R0_NONE incompleta en repetición {repeat}.")
        for route in required_routes[1:]:
            candidate = oof.loc[
                (oof["route"] == route) & (oof["repeat"] == repeat)
            ].set_index("sample_id")
            if set(reference.index) != set(candidate.index) or len(candidate) != samples:
                raise SlurmReadinessError(
                    f"Pairing OOF incompleto para {route} en repetición {repeat}."
                )
            candidate = candidate.loc[reference.index]
            if not reference["outer_fold"].equals(candidate["outer_fold"]):
                raise SlurmReadinessError(
                    f"Outer folds OOF no pareados para {route} en repetición {repeat}."
                )
            if not reference["y_true"].equals(candidate["y_true"]):
                raise SlurmReadinessError(
                    f"Labels OOF no pareados para {route} en repetición {repeat}."
                )
    if set(oof["configuration_sha256"].astype(str)) != {str(summary["configuration_sha256"])}:
        raise SlurmReadinessError("Hash de configuración OOF/summary no coincide.")
    if set(oof["dependency_lock_sha256"].astype(str)) != {str(summary["dependency_lock_sha256"])}:
        raise SlurmReadinessError("Hash de lock OOF/summary no coincide.")
    return {
        "success_marker": str(success[0]),
        "summary_sha256": marker["summary_sha256"],
        "traces_sha256": marker["traces_sha256"],
        "oof_sha256": marker["oof_sha256"],
        "oof_row_count": len(oof),
        "paired_repeats": repeats,
        "n_samples": samples,
        "route_bundle": list(required_routes),
    }
