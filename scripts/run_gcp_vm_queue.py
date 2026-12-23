"""Multi-core GCP VM parallel task queue orchestrator for v5.2 confirmatory runs."""

from __future__ import annotations

import argparse
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import pandas as pd

try:
    import resource
except ImportError:  # pragma: no cover - Windows host does not expose POSIX resource
    resource = None  # type: ignore[assignment]

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_ROOT = _REPO_ROOT / "src"
for _p in (str(_REPO_ROOT), str(_SRC_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from scripts import run_confirmatory_experiment

_CLF_WEIGHTS: Dict[str, float] = {"RF": 4.0, "SVM": 2.0, "LR": 1.0}
_SEL_WEIGHTS: Dict[str, float] = {"ELASTICNET": 3.0, "MI": 2.0, "ANOVA": 1.0}
_SMP_WEIGHTS: Dict[str, float] = {
    "SMOTE": 1.3,
    "ADASYN": 1.3,
    "ROS": 1.1,
    "RUS": 0.8,
}
_PROBE_DATASET_ORDER: Tuple[str, ...] = ("PI-CAI", "UCSF-PDGM", "Fusco2022")
_PROBE_CONTEXT: Dict[str, Any] = {
    "sampler": "SMOTE",
    "selector": "ELASTICNET",
    "k": 16,
    "classifier": "RF",
}
_THREAD_PIN_ENV_VARS: Tuple[str, ...] = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "BLIS_NUM_THREADS",
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _sanitize_finite_json(obj: Any) -> Any:
    if obj is None or isinstance(obj, (str, bool, int)):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, Mapping):
        return {str(k): _sanitize_finite_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_finite_json(v) for v in obj]
    return str(obj)


def _write_json_strict(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    sanitized = _sanitize_finite_json(payload)
    encoded = json.dumps(sanitized, indent=2, sort_keys=True, allow_nan=False) + "\n"
    path.write_text(encoded, encoding="utf-8", newline="\n")


def _resolve_under_root(project_root: Path, raw_path: str | Path) -> Path:
    candidate = Path(raw_path)
    if not candidate.is_absolute():
        candidate = project_root / candidate
    return candidate.resolve()


def _validate_queue_paths(
    *,
    project_root: Path,
    artifacts_root: Path,
    queue_log_dir: Path,
) -> None:
    proj_resolved = project_root.resolve()
    art_resolved = artifacts_root.resolve()
    qlog_resolved = queue_log_dir.resolve()
    if proj_resolved not in art_resolved.parents:
        raise ValueError(
            f"artifacts_root debe estar contenido dentro de project_root: {art_resolved} vs {proj_resolved}"
        )
    if qlog_resolved == art_resolved or art_resolved in qlog_resolved.parents:
        raise ValueError(
            f"queue_log_dir no puede ser igual o estar dentro de artifacts_root: {qlog_resolved}"
        )


def load_dataset_dimensions(manifest_path: Path) -> Dict[str, Tuple[int, int]]:
    """Load (n_samples, n_features) per dataset_id from the dataset sampling manifest."""
    df = pd.read_csv(manifest_path, dtype=str, keep_default_na=False)
    dims: Dict[str, Tuple[int, int]] = {}
    for _, row in df.iterrows():
        ds_id = str(row.get("dataset_id", "")).strip()
        if not ds_id:
            continue
        n_samples = int(float(row["n_samples"]))
        n_features = int(float(row["n_features"]))
        dims[ds_id] = (n_samples, n_features)
    return dims


def compute_lpt_priority(
    task: Mapping[str, Any],
    dataset_dims: Mapping[str, Tuple[int, int]],
) -> Tuple[float, int]:
    """Compute Longest-Processing-Time-First sort key (-weight, task_index)."""
    dataset_id = str(task["dataset_id"])
    ctx = task["context"]
    clf_w = _CLF_WEIGHTS.get(str(ctx["classifier"]).upper(), 1.0)
    sel_w = _SEL_WEIGHTS.get(str(ctx["selector"]).upper(), 1.0)
    smp_w = _SMP_WEIGHTS.get(str(ctx["sampler"]).upper(), 1.0)
    n_samples, n_features = dataset_dims.get(dataset_id, (200, 1000))
    weight = (
        clf_w
        * sel_w
        * smp_w
        * float(max(1, int(n_samples)) * max(1, int(n_features)))
    )
    return (-float(weight), int(task["task_index"]))


def _matches_probe_context(ctx: Mapping[str, Any]) -> bool:
    return (
        str(ctx.get("sampler", "")).upper() == _PROBE_CONTEXT["sampler"]
        and str(ctx.get("selector", "")).upper() == _PROBE_CONTEXT["selector"]
        and int(ctx.get("k", -1)) == int(_PROBE_CONTEXT["k"])
        and str(ctx.get("classifier", "")).upper() == _PROBE_CONTEXT["classifier"]
    )


def select_probe_task_indices(
    tasks: Sequence[Mapping[str, Any]],
    dataset_dims: Mapping[str, Tuple[int, int]],
    mode: str,
    wave_size: int = 30,
) -> Dict[str, List[int]]:
    """Select canonical heavy probe tasks and optional evenly-spaced stratified tasks."""
    if mode not in {"heavy", "wave"}:
        raise ValueError(f"Unsupported probe selection mode: {mode!r}")
    if not tasks:
        return {"selected": [], "heavy": [], "stratified": []}

    heavy_indices: List[int] = []
    for ds_id in _PROBE_DATASET_ORDER:
        match = next(
            (
                int(t["task_index"])
                for t in tasks
                if str(t["dataset_id"]) == ds_id and _matches_probe_context(t["context"])
            ),
            None,
        )
        if match is not None:
            heavy_indices.append(match)

    if not heavy_indices:
        lpt_sorted = sorted(tasks, key=lambda t: compute_lpt_priority(t, dataset_dims))
        heavy_indices = [int(t["task_index"]) for t in lpt_sorted[: min(3, len(lpt_sorted))]]

    if mode == "heavy":
        return {
            "selected": list(heavy_indices),
            "heavy": list(heavy_indices),
            "stratified": [],
        }

    heavy_set = set(heavy_indices)
    remaining = sorted(
        int(t["task_index"]) for t in tasks if int(t["task_index"]) not in heavy_set
    )
    target_total = max(0, min(int(wave_size), len(tasks)))
    target_strat = max(0, target_total - len(heavy_indices))
    if target_strat == 0 or not remaining:
        stratified_indices: List[int] = []
    elif target_strat >= len(remaining):
        stratified_indices = list(remaining)
    elif target_strat == 1:
        stratified_indices = [remaining[len(remaining) // 2]]
    else:
        span = len(remaining) - 1
        denom = target_strat - 1
        positions = [(i * span) // denom for i in range(target_strat)]
        stratified_indices = [remaining[pos] for pos in positions]

    return {
        "selected": list(heavy_indices) + list(stratified_indices),
        "heavy": list(heavy_indices),
        "stratified": list(stratified_indices),
    }


def _cleanup_unfinished_task_artifacts(
    *,
    logs_dir: Path,
    raw_dir: Path,
    summary_dir: Path,
    config_id: str,
) -> None:
    success_p = logs_dir / f"status_{config_id}.SUCCESS.json"
    failed_p = logs_dir / f"status_{config_id}.FAILED.json"
    if success_p.exists() or failed_p.exists():
        return
    candidates = (
        logs_dir / f"status_{config_id}.RUNNING.json",
        raw_dir / f"traces_{config_id}.partial.tsv",
        raw_dir / f"oof_predictions_{config_id}.partial.tsv",
        raw_dir / f"traces_{config_id}.tsv",
        raw_dir / f"oof_predictions_{config_id}.tsv",
        summary_dir / f"summary_{config_id}.json",
    )
    for artifact in candidates:
        artifact.unlink(missing_ok=True)


def inspect_and_prepare_queue(
    tasks: Sequence[Mapping[str, Any]],
    artifacts_root: Path,
    *,
    clean_stale_running: bool = False,
) -> Dict[str, Any]:
    """Inspect existing task markers for resume and fail closed on stale RUNNING markers."""
    root = Path(artifacts_root).resolve()
    logs_dir = root / "logs"
    raw_dir = root / "raw"
    summary_dir = root / "summary"

    pending_indexed: List[Tuple[int, Dict[str, Any]]] = []
    skipped_success = 0
    skipped_failed = 0
    stale_running: List[Tuple[int, Dict[str, Any], str]] = []

    for pos, task in enumerate(tasks):
        task_dict = dict(task)
        cid = str(task_dict["config_id"])
        success_p = logs_dir / f"status_{cid}.SUCCESS.json"
        failed_p = logs_dir / f"status_{cid}.FAILED.json"
        running_p = logs_dir / f"status_{cid}.RUNNING.json"

        if success_p.exists():
            skipped_success += 1
        elif failed_p.exists():
            skipped_failed += 1
        elif running_p.exists():
            stale_running.append((pos, task_dict, cid))
        else:
            pending_indexed.append((pos, task_dict))

    if stale_running and not clean_stale_running:
        raise RuntimeError(
            f"Se encontraron {len(stale_running)} marcadores status_*.RUNNING.json sin finalizar en "
            f"{logs_dir}. Confirma que no hay otro worker activo y pasa --clean-stale-running para "
            "limpiarlos y reanudar."
        )

    cleaned_stale_running = 0
    for pos, task_dict, cid in stale_running:
        _cleanup_unfinished_task_artifacts(
            logs_dir=logs_dir,
            raw_dir=raw_dir,
            summary_dir=summary_dir,
            config_id=cid,
        )
        pending_indexed.append((pos, task_dict))
        cleaned_stale_running += 1

    pending_tasks = [item for _, item in sorted(pending_indexed, key=lambda pair: pair[0])]

    return {
        "pending_tasks": pending_tasks,
        "skipped_success": skipped_success,
        "skipped_failed": skipped_failed,
        "cleaned_stale_running": cleaned_stale_running,
    }


def _median(values: Sequence[float]) -> float:
    ordered = sorted(float(v) for v in values)
    mid = len(ordered) // 2
    if len(ordered) % 2 == 1:
        return ordered[mid]
    return 0.5 * (ordered[mid - 1] + ordered[mid])


def estimate_full_run_forecast(
    records: Sequence[Mapping[str, Any]],
    *,
    total_tasks: int,
    workers: int,
    hourly_rate_usd: float = 1.5539,
    spot_hourly_rate_usd: float = 0.38,
    heavy_indices: Optional[Sequence[int]] = None,
    stratified_indices: Optional[Sequence[int]] = None,
) -> Dict[str, Any]:
    """Project total CPU hours, wall hours, and USD costs from measured probe/task runtimes."""
    valid_records = [
        rec
        for rec in records
        if rec.get("elapsed_s") is not None
        and isinstance(rec.get("elapsed_s"), (int, float))
        and math.isfinite(float(rec["elapsed_s"]))
        and float(rec["elapsed_s"]) >= 0.0
    ]
    non_crashed = [rec for rec in valid_records if rec.get("terminal_status") != "CRASHED"]
    measured = non_crashed if non_crashed else valid_records

    if not measured:
        return {
            "n_measured": 0,
            "heavy_max_s": None,
            "heavy_mean_s": None,
            "basis_mean_s": None,
            "basis_median_s": None,
            "projected_cpu_hours": None,
            "projected_wall_hours_at_workers": None,
            "projected_cost_usd_standard": None,
            "projected_cost_usd_spot_est": None,
            "forecast_basis": "NO_MEASURED_TASKS",
        }

    heavy_set = {int(idx) for idx in (heavy_indices or [])}
    strat_set = {int(idx) for idx in (stratified_indices or [])}

    heavy_times = [
        float(rec["elapsed_s"])
        for rec in measured
        if rec.get("task_index") is not None and int(rec["task_index"]) in heavy_set
    ]
    strat_times = [
        float(rec["elapsed_s"])
        for rec in measured
        if rec.get("task_index") is not None and int(rec["task_index"]) in strat_set
    ]
    all_times = [float(rec["elapsed_s"]) for rec in measured]

    if strat_times:
        basis_times = strat_times
        forecast_basis = "STRATIFIED_PROBE_MEAN"
    elif heavy_times and len(heavy_times) == len(all_times):
        basis_times = heavy_times
        forecast_basis = "HEAVY_PROBE_CONSERVATIVE_UPPER_BOUND"
    else:
        basis_times = all_times
        forecast_basis = "MEASURED_TASKS_MEAN"

    basis_mean_s = sum(basis_times) / len(basis_times)
    basis_median_s = _median(basis_times)
    cpu_hours = (basis_mean_s * float(max(0, int(total_tasks)))) / 3600.0
    eff_workers = max(1, int(workers))
    wall_hours = cpu_hours / float(eff_workers)
    cost_std = wall_hours * float(hourly_rate_usd)
    cost_spot = wall_hours * float(spot_hourly_rate_usd)

    return {
        "n_measured": int(len(measured)),
        "heavy_max_s": round(max(heavy_times), 4) if heavy_times else round(max(all_times), 4),
        "heavy_mean_s": round(sum(heavy_times) / len(heavy_times), 4) if heavy_times else None,
        "basis_mean_s": round(basis_mean_s, 4),
        "basis_median_s": round(basis_median_s, 4),
        "projected_cpu_hours": round(cpu_hours, 4),
        "projected_wall_hours_at_workers": round(wall_hours, 4),
        "projected_cost_usd_standard": round(cost_std, 4),
        "projected_cost_usd_spot_est": round(cost_spot, 4),
        "forecast_basis": forecast_basis,
    }


def _parse_task_stdout_status(stdout: str) -> str:
    text = stdout.strip()
    if not text:
        return "UNKNOWN"
    candidates = [text]
    last_brace = text.rfind("\n{")
    if last_brace != -1:
        candidates.insert(0, text[last_brace + 1 :].strip())
    for raw in candidates:
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if isinstance(payload, Mapping):
            status = payload.get("terminal_status")
            if isinstance(status, str) and status.strip():
                return status.strip()
    return "UNKNOWN"


def _run_single_task_subprocess(
    *,
    task: Mapping[str, Any],
    python_bin: str,
    runner_script: Path,
    config_path: Path,
    manifest_path: Path,
    cache_dir: Path,
    frozen_path: Path,
    artifacts_root: Path,
    project_root: Path,
    run_id: str,
    attempt_id: str,
    strict_release: bool,
) -> Dict[str, Any]:
    task_index = int(task["task_index"])
    config_id = str(task["config_id"])
    dataset_id = str(task["dataset_id"])
    context = dict(task["context"])

    worker_env = os.environ.copy()
    for var_name in _THREAD_PIN_ENV_VARS:
        worker_env[var_name] = "1"

    cmd: List[str] = [
        python_bin,
        str(runner_script),
        "--mode",
        "run-task",
        "--config",
        str(config_path),
        "--manifest",
        str(manifest_path),
        "--cache-dir",
        str(cache_dir),
        "--frozen-candidates",
        str(frozen_path),
        "--artifacts-root",
        str(artifacts_root),
        "--project-root",
        str(project_root),
        "--task-index",
        str(task_index),
        "--run-id",
        run_id,
        "--attempt-id",
        attempt_id,
    ]
    if strict_release:
        cmd.append("--strict-release")

    t0 = time.monotonic()
    proc = subprocess.run(
        cmd,
        cwd=str(project_root),
        env=worker_env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    elapsed_s = time.monotonic() - t0

    if proc.returncode == 0:
        terminal_status = _parse_task_stdout_status(proc.stdout)
        if terminal_status == "UNKNOWN":
            terminal_status = "CRASHED"
    else:
        terminal_status = "CRASHED"

    record: Dict[str, Any] = {
        "task_index": task_index,
        "config_id": config_id,
        "dataset_id": dataset_id,
        "context": context,
        "returncode": int(proc.returncode),
        "terminal_status": terminal_status,
        "elapsed_s": round(float(elapsed_s), 4),
        "completed_at_utc": _utc_now_iso(),
    }
    if terminal_status == "CRASHED":
        stderr_clean = (proc.stderr or proc.stdout or "").strip()
        record["stderr_tail"] = stderr_clean[-1000:]
    return record


def _run_gcs_sync_once(
    *,
    artifacts_root: Path,
    queue_log_dir: Path,
    gcs_backup_uri: str,
    sync_lock: threading.Lock,
) -> Tuple[bool, str]:
    gcloud_bin = shutil.which("gcloud")
    if not gcloud_bin:
        return False, "gcloud binary not found in PATH"
    base_uri = gcs_backup_uri.rstrip("/")
    pairs = (
        (artifacts_root, f"{base_uri}/artifacts"),
        (queue_log_dir, f"{base_uri}/queue_logs"),
    )
    with sync_lock:
        for src_dir, dst_uri in pairs:
            if not src_dir.exists():
                continue
            proc = subprocess.run(
                [gcloud_bin, "storage", "rsync", "--recursive", str(src_dir), dst_uri],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
            )
            if proc.returncode != 0:
                detail = (proc.stderr or proc.stdout or "").strip()[-400:]
                return False, f"gcloud storage rsync exited {proc.returncode}: {detail}"
    return True, "SYNC_OK"


def _parse_task_indices_arg(raw_value: Optional[str]) -> Optional[List[int]]:
    if raw_value is None or not raw_value.strip():
        return None
    indices: List[int] = []
    seen: set[int] = set()
    for part in raw_value.split(","):
        stripped = part.strip()
        if not stripped:
            continue
        idx = int(stripped)
        if idx not in seen:
            seen.add(idx)
            indices.append(idx)
    return indices


def _peak_children_rss_mb() -> Optional[float]:
    if resource is None:
        return None
    try:
        maxrss_kb = float(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)
    except Exception:
        return None
    if not math.isfinite(maxrss_kb) or maxrss_kb <= 0.0:
        return None
    return round(maxrss_kb / 1024.0, 2)


def _format_context_short(ctx: Mapping[str, Any]) -> str:
    return f"{ctx['sampler']}+{ctx['selector']}+k{ctx['k']}+{ctx['classifier']}"


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Execute v6.0 confirmatory tasks in parallel across multi-core GCP VM workers."
    )
    parser.add_argument("--project-root", default=str(_REPO_ROOT))
    parser.add_argument("--config", default="configs/confirmatory_experiment.yaml")
    parser.add_argument("--manifest", default="docs/manifests/dataset_sampling_manifest.csv")
    parser.add_argument("--cache-dir", default="data/radMLBench_cache")
    parser.add_argument("--frozen-candidates", default="docs/manifests/frozen_candidates.json")
    parser.add_argument("--artifacts-root", required=True)
    parser.add_argument("--queue-log-dir", default=None)
    parser.add_argument("--run-id", default="h1_v60")
    parser.add_argument("--attempt-id", default="gcp_std32")
    parser.add_argument("--workers", type=int, default=30)
    parser.add_argument("--probe-heavy-only", action="store_true")
    parser.add_argument("--probe-wave", action="store_true")
    parser.add_argument("--probe-wave-size", type=int, default=30)
    parser.add_argument("--task-indices", default=None)
    parser.add_argument("--clean-stale-running", action="store_true")
    parser.add_argument("--gcs-backup-uri", default=None)
    parser.add_argument("--sync-interval-sec", type=int, default=900)
    parser.add_argument("--post-analyze", action="store_true")
    parser.add_argument("--shutdown-on-complete", action="store_true")
    parser.add_argument("--hourly-rate-usd", type=float, default=1.5539)
    parser.add_argument("--python-bin", default=sys.executable)
    parser.add_argument("--strict-release", action="store_true")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if int(args.workers) < 1:
        raise ValueError("--workers debe ser >= 1.")
    if sum(bool(flag) for flag in (args.probe_heavy_only, args.probe_wave, bool(args.task_indices))) > 1:
        raise ValueError(
            "Usa solo uno de --probe-heavy-only, --probe-wave o --task-indices a la vez."
        )

    project_root = Path(args.project_root).resolve()
    config_path = _resolve_under_root(project_root, args.config)
    manifest_path = _resolve_under_root(project_root, args.manifest)
    cache_dir = _resolve_under_root(project_root, args.cache_dir)
    frozen_path = _resolve_under_root(project_root, args.frozen_candidates)
    artifacts_root = _resolve_under_root(project_root, args.artifacts_root)
    queue_log_dir = (
        _resolve_under_root(project_root, args.queue_log_dir)
        if args.queue_log_dir
        else (project_root / "confirmatory_runs" / f"gcp_queue_logs_{args.run_id}").resolve()
    )

    _validate_queue_paths(
        project_root=project_root,
        artifacts_root=artifacts_root,
        queue_log_dir=queue_log_dir,
    )

    preflight = run_confirmatory_experiment.run_preflight_gates(
        config_path=config_path,
        manifest_path=manifest_path,
        cache_dir=cache_dir,
        frozen_candidates_path=frozen_path,
        project_root=project_root,
        strict_release=bool(args.strict_release),
    )
    all_tasks = run_confirmatory_experiment.build_task_grid(
        preflight["config"], preflight["frozen_candidates"]
    )
    dataset_dims = load_dataset_dimensions(manifest_path)

    probe_selection: Optional[Dict[str, List[int]]] = None
    explicit_indices = _parse_task_indices_arg(args.task_indices)
    if args.probe_heavy_only:
        probe_selection = select_probe_task_indices(
            all_tasks, dataset_dims, mode="heavy", wave_size=int(args.probe_wave_size)
        )
        selected_indices = set(probe_selection["selected"])
        target_tasks = [t for t in all_tasks if int(t["task_index"]) in selected_indices]
        run_mode = "PROBE_HEAVY"
    elif args.probe_wave:
        probe_selection = select_probe_task_indices(
            all_tasks, dataset_dims, mode="wave", wave_size=int(args.probe_wave_size)
        )
        selected_indices = set(probe_selection["selected"])
        target_tasks = [t for t in all_tasks if int(t["task_index"]) in selected_indices]
        run_mode = "PROBE_WAVE"
    elif explicit_indices is not None:
        task_by_idx = {int(t["task_index"]): t for t in all_tasks}
        missing_idx = [idx for idx in explicit_indices if idx not in task_by_idx]
        if missing_idx:
            raise IndexError(f"Indices de tarea fuera de rango: {missing_idx}")
        target_tasks = [task_by_idx[idx] for idx in explicit_indices]
        run_mode = "CUSTOM_SUBSET"
    else:
        target_tasks = list(all_tasks)
        run_mode = "FULL_GRID"

    prep = inspect_and_prepare_queue(
        target_tasks,
        artifacts_root,
        clean_stale_running=bool(args.clean_stale_running),
    )
    pending_tasks = sorted(
        prep["pending_tasks"],
        key=lambda t: compute_lpt_priority(t, dataset_dims),
    )

    queue_log_dir.mkdir(parents=True, exist_ok=True)
    artifacts_root.mkdir(parents=True, exist_ok=True)
    progress_jsonl = queue_log_dir / "queue_progress.jsonl"
    summary_json = queue_log_dir / "queue_summary.json"
    runner_script = (project_root / "scripts" / "run_confirmatory_experiment.py").resolve()

    print(
        f"[gcp_vm_queue] mode={run_mode} target={len(target_tasks)} "
        f"pending={len(pending_tasks)} skipped_success={prep['skipped_success']} "
        f"skipped_failed={prep['skipped_failed']} cleaned_stale_running={prep['cleaned_stale_running']} "
        f"workers={args.workers}",
        flush=True,
    )

    sync_lock = threading.Lock()
    stop_sync_event = threading.Event()
    sync_thread: Optional[threading.Thread] = None
    if args.gcs_backup_uri:
        interval = max(5, int(args.sync_interval_sec))

        def _periodic_sync_loop() -> None:
            while not stop_sync_event.wait(timeout=interval):
                ok, msg = _run_gcs_sync_once(
                    artifacts_root=artifacts_root,
                    queue_log_dir=queue_log_dir,
                    gcs_backup_uri=str(args.gcs_backup_uri),
                    sync_lock=sync_lock,
                )
                if not ok:
                    print(f"[gcp_vm_queue] WARNING: periodic GCS sync failed: {msg}", file=sys.stderr, flush=True)

        sync_thread = threading.Thread(
            target=_periodic_sync_loop, name="gcs-periodic-sync", daemon=True
        )
        sync_thread.start()

    started_utc = _utc_now_iso()
    wall_t0 = time.monotonic()
    records: List[Dict[str, Any]] = []
    write_lock = threading.Lock()

    try:
        if pending_tasks:
            with ThreadPoolExecutor(max_workers=int(args.workers)) as executor:
                future_to_task: Dict[Future[Dict[str, Any]], Dict[str, Any]] = {
                    executor.submit(
                        _run_single_task_subprocess,
                        task=task,
                        python_bin=str(args.python_bin),
                        runner_script=runner_script,
                        config_path=config_path,
                        manifest_path=manifest_path,
                        cache_dir=cache_dir,
                        frozen_path=frozen_path,
                        artifacts_root=artifacts_root,
                        project_root=project_root,
                        run_id=str(args.run_id),
                        attempt_id=str(args.attempt_id),
                        strict_release=bool(args.strict_release),
                    ): task
                    for task in pending_tasks
                }

                total_pending = len(pending_tasks)
                completed = 0
                pending_futures = set(future_to_task.keys())
                while pending_futures:
                    done_futures, pending_futures = wait(
                        pending_futures, return_when=FIRST_COMPLETED
                    )
                    for fut in done_futures:
                        rec = fut.result()
                        records.append(rec)
                        completed += 1
                        line = json.dumps(_sanitize_finite_json(rec), sort_keys=True, allow_nan=False) + "\n"
                        with write_lock:
                            with progress_jsonl.open("a", encoding="utf-8", newline="\n") as fh:
                                fh.write(line)
                        elapsed_wall = time.monotonic() - wall_t0
                        remaining = total_pending - completed
                        eta_h = (
                            (elapsed_wall / completed) * remaining / 3600.0
                            if completed > 0 and remaining > 0
                            else 0.0
                        )
                        ctx_str = _format_context_short(rec["context"])
                        print(
                            f"[{completed}/{total_pending}] idx={rec['task_index']} "
                            f"ds={rec['dataset_id']} ctx={ctx_str} "
                            f"status={rec['terminal_status']} elapsed={rec['elapsed_s']:.2f}s "
                            f"eta={eta_h:.2f}h",
                            flush=True,
                        )
    finally:
        if sync_thread is not None:
            stop_sync_event.set()
            sync_thread.join(timeout=30.0)

    total_wall_s = time.monotonic() - wall_t0
    n_success_run = sum(1 for r in records if r["terminal_status"] == "SUCCESS")
    n_failed_run = sum(1 for r in records if r["terminal_status"] == "FAILED")
    n_crashed = sum(1 for r in records if r["terminal_status"] == "CRASHED")

    forecast: Optional[Dict[str, Any]] = None
    if records or run_mode in {"PROBE_HEAVY", "PROBE_WAVE"}:
        forecast = estimate_full_run_forecast(
            records,
            total_tasks=len(all_tasks),
            workers=int(args.workers),
            hourly_rate_usd=float(args.hourly_rate_usd),
            heavy_indices=(probe_selection or {}).get("heavy"),
            stratified_indices=(probe_selection or {}).get("stratified"),
        )

    post_analysis_ok = False
    post_analysis_status = "NOT_REQUESTED"
    if args.post_analyze:
        if n_crashed > 0:
            post_analysis_status = "SKIPPED_DUE_TO_CRASHES"
        else:
            analyze_script = (project_root / "scripts" / "analyze_confirmatory_results.py").resolve()
            analyze_cmd = [
                str(args.python_bin),
                str(analyze_script),
                "--build-index",
                "--config",
                str(config_path),
                "--manifest",
                str(manifest_path),
                "--cache-dir",
                str(cache_dir),
                "--frozen-candidates",
                str(frozen_path),
                "--artifacts-root",
                str(artifacts_root),
                "--output-dir",
                str(artifacts_root / "analysis_v60"),
                "--project-root",
                str(project_root),
            ]
            if args.strict_release:
                analyze_cmd.append("--strict-release")
            print("[gcp_vm_queue] Running post-analysis consolidation...", flush=True)
            an_proc = subprocess.run(
                analyze_cmd,
                cwd=str(project_root),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
            )
            if an_proc.returncode == 0:
                post_analysis_ok = True
                post_analysis_status = "SUCCESS"
            else:
                post_analysis_status = f"FAILED_EXIT_{an_proc.returncode}"
                print(
                    f"[gcp_vm_queue] ERROR: post-analysis failed ({an_proc.returncode}): "
                    f"{(an_proc.stderr or an_proc.stdout)[-1000:]}",
                    file=sys.stderr,
                    flush=True,
                )

    summary_payload: Dict[str, Any] = {
        "schema_version": 1,
        "protocol_version": str(preflight["config"]["protocol_version"]),
        "run_id": str(args.run_id),
        "attempt_id": str(args.attempt_id),
        "run_mode": run_mode,
        "workers": int(args.workers),
        "started_at_utc": started_utc,
        "completed_at_utc": _utc_now_iso(),
        "total_grid_tasks": int(len(all_tasks)),
        "target_tasks": int(len(target_tasks)),
        "skipped_success": int(prep["skipped_success"]),
        "skipped_failed": int(prep["skipped_failed"]),
        "cleaned_stale_running": int(prep["cleaned_stale_running"]),
        "executed_tasks": int(len(records)),
        "executed_success": int(n_success_run),
        "executed_failed": int(n_failed_run),
        "executed_crashed": int(n_crashed),
        "wall_seconds": round(float(total_wall_s), 4),
        "peak_children_rss_mb": _peak_children_rss_mb(),
        "probe_selection": probe_selection,
        "forecast": forecast,
        "post_analysis_status": post_analysis_status,
        "gcs_backup_uri": args.gcs_backup_uri,
        "artifacts_root": str(artifacts_root),
        "queue_log_dir": str(queue_log_dir),
    }
    _write_json_strict(summary_json, summary_payload)

    final_sync_ok = True
    if args.gcs_backup_uri:
        final_sync_ok, sync_msg = _run_gcs_sync_once(
            artifacts_root=artifacts_root,
            queue_log_dir=queue_log_dir,
            gcs_backup_uri=str(args.gcs_backup_uri),
            sync_lock=sync_lock,
        )
        summary_payload["final_gcs_sync_status"] = sync_msg
        _write_json_strict(summary_json, summary_payload)
        if final_sync_ok:
            # Re-sync queue_summary.json after recording SYNC_OK cleanly
            _run_gcs_sync_once(
                artifacts_root=artifacts_root,
                queue_log_dir=queue_log_dir,
                gcs_backup_uri=str(args.gcs_backup_uri),
                sync_lock=sync_lock,
            )
        else:
            print(
                f"[gcp_vm_queue] WARNING: final GCS sync failed: {sync_msg}",
                file=sys.stderr,
                flush=True,
            )

    print(
        json.dumps(
            {
                "status": "QUEUE_OK" if (n_crashed == 0 and (not args.post_analyze or post_analysis_ok)) else "QUEUE_ISSUES",
                "run_mode": run_mode,
                "executed_tasks": int(len(records)),
                "executed_success": int(n_success_run),
                "executed_failed": int(n_failed_run),
                "executed_crashed": int(n_crashed),
                "wall_seconds": round(float(total_wall_s), 4),
                "post_analysis_status": post_analysis_status,
                "forecast": forecast,
                "summary_path": str(summary_json),
            },
            indent=2,
            sort_keys=True,
            allow_nan=False,
        ),
        flush=True,
    )

    if args.shutdown_on_complete:
        can_shutdown = (
            n_crashed == 0
            and (not args.post_analyze or post_analysis_ok)
            and (not args.gcs_backup_uri or final_sync_ok)
        )
        if can_shutdown:
            print("[gcp_vm_queue] All guards passed; triggering sudo -n shutdown -h now.", flush=True)
            subprocess.run(["sudo", "-n", "shutdown", "-h", "now"], check=False)
        else:
            print(
                "[gcp_vm_queue] Shutdown aborted by safety guard "
                f"(crashed={n_crashed}, post_analysis={post_analysis_status}, final_sync_ok={final_sync_ok}).",
                file=sys.stderr,
                flush=True,
            )

    if n_crashed > 0:
        return 1
    if args.post_analyze and not post_analysis_ok:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
