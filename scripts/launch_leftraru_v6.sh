#!/usr/bin/env bash
set -euo pipefail

# Leftraru HPC launcher for radiomics-resampling-order v6.0
# Supports: --smoke | --probe | --full | --missing | --status | --analyze

# Pin BLAS/OpenMP threads to 1 so login-node commands (--analyze/--status/--missing) never hit cgroup thread caps
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-${PROJECT_ROOT}/.venv/bin/python}"
PARTITION="main"
CONCURRENCY="80"
EXCLUDE_NODES=""
RUN_ID="v60_full"
ARTIFACTS_ROOT=""
MODE=""
DRY_RUN=0
CLEAN_STALE_RUNNING=0

usage() {
  cat <<EOF
Uso: $(basename "$0") --smoke|--probe|--full|--missing|--status|--analyze [opciones]

Modos:
  --smoke               Lanza smoke test sintético (1 tarea en partición debug).
  --probe               Lanza sonda en las 5 tareas más pesadas (UPENN-GBM ELASTICNET/MI+RF, UCSF-PDGM MI+RF, PI-CAI ELASTICNET+RF, Arita2018 MI+RF).
  --full                Lanza la grilla completa v6.0 (0-5327 = 37 datasets x 144 contextos, 5x15x3 CV).
  --missing             Detecta automáticamente las tareas sin marcador terminal y relanza solo las faltantes.
  --status              Muestra progreso local (SUCCESS / RUNNING / FAILED / pendientes) sin lanzar nada.
  --analyze             Construye execution_index.json y corre el análisis confirmatorio fail-closed v6.0.

Opciones:
  --run-id ID             Nombre del run (default: v60_full; para --probe usa probe_v60 si no se indica).
  --artifacts-root DIR    Ruta relativa o absoluta de artefactos (default: confirmatory_runs/<run-id>).
  --partition PART        Partición Slurm (default: main; para --smoke usa debug).
  --concurrency N         Tope simultáneo %N en el job array (default: 80).
  --exclude NODES         Nodos Slurm a excluir (ej: mn011).
  --clean-stale-running   Solo con --missing: elimina marcadores .RUNNING.json huérfanos (usar solo si no hay jobs activos en squeue).
  --dry-run               Imprime el comando sbatch sin enviarlo.
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --smoke|--probe|--full|--missing|--status|--analyze)
      MODE="${1#--}"
      shift
      ;;
    --run-id)
      RUN_ID="$2"
      shift 2
      ;;
    --artifacts-root)
      ARTIFACTS_ROOT="$2"
      shift 2
      ;;
    --partition)
      PARTITION="$2"
      shift 2
      ;;
    --concurrency)
      CONCURRENCY="$2"
      shift 2
      ;;
    --exclude)
      EXCLUDE_NODES="$2"
      shift 2
      ;;
    --clean-stale-running)
      CLEAN_STALE_RUNNING=1
      shift
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Opción desconocida: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

if [[ -z "${MODE}" ]]; then
  usage >&2
  exit 2
fi

if [[ "${MODE}" == "probe" && "${RUN_ID}" == "v60_full" ]]; then
  RUN_ID="probe_v60"
fi
if [[ -z "${ARTIFACTS_ROOT}" ]]; then
  ARTIFACTS_ROOT="confirmatory_runs/${RUN_ID}"
fi
if [[ "${ARTIFACTS_ROOT}" != /* ]]; then
  ABS_ARTIFACTS="${PROJECT_ROOT}/${ARTIFACTS_ROOT}"
else
  ABS_ARTIFACTS="${ARTIFACTS_ROOT}"
fi

cd "${PROJECT_ROOT}"

if [[ "${MODE}" == "smoke" ]]; then
  SMOKE_PART="${PARTITION}"
  if [[ "${SMOKE_PART}" == "main" ]]; then
    SMOKE_PART="debug"
  fi
  SMOKE_DIR="${PROJECT_ROOT}/smoke_runs_v60"
  mkdir -p "${SMOKE_DIR}/logs"
  CMD=(
    sbatch
    --chdir="${PROJECT_ROOT}"
    --partition="${SMOKE_PART}"
    --output="${SMOKE_DIR}/logs/slurm_smoke_%j.out"
    --error="${SMOKE_DIR}/logs/slurm_smoke_%j.err"
    --export="ALL,PROJECT_ROOT=${PROJECT_ROOT},PYTHON_BIN=${PYTHON_BIN},OUTPUT_ROOT=${SMOKE_DIR}/run"
    "${PROJECT_ROOT}/configs/slurm/smoke_test.sbatch"
  )
  if [[ "${DRY_RUN}" == "1" ]]; then
    echo "${CMD[*]}"
    exit 0
  fi
  exec "${CMD[@]}"
fi

if [[ "${MODE}" == "status" ]]; then
  "${PYTHON_BIN}" - "${PROJECT_ROOT}" "${ABS_ARTIFACTS}" <<'PY'
import json, sys, yaml
from pathlib import Path
root, art = Path(sys.argv[1]), Path(sys.argv[2])
sys.path.insert(0, str(root / "src"))
sys.path.insert(0, str(root / "scripts"))
import run_confirmatory_experiment as rce
cfg = yaml.safe_load((root / "configs/confirmatory_experiment.yaml").read_text(encoding="utf-8"))
fc = json.loads((root / "docs/manifests/frozen_candidates.json").read_text(encoding="utf-8"))
tasks = rce.build_task_grid(cfg, fc)
logs = art / "logs"
n_succ = n_run = n_fail = 0
missing = []
for idx, t in enumerate(tasks):
    cid = t["config_id"]
    if (logs / f"status_{cid}.SUCCESS.json").is_file():
        n_succ += 1
    elif (logs / f"status_{cid}.RUNNING.json").is_file():
        n_run += 1
    elif (logs / f"status_{cid}.FAILED.json").is_file():
        n_fail += 1
    else:
        missing.append(idx)
print(f"artifacts_root={art}")
print(f"total={len(tasks)} SUCCESS={n_succ} RUNNING={n_run} FAILED={n_fail} PENDING_NO_MARKER={len(missing)}")
if n_run > 0:
    print("AVISO: hay marcadores .RUNNING.json; si no hay jobs activos en squeue, usa --missing --clean-stale-running.")
PY
  exit 0
fi

if [[ "${MODE}" == "analyze" ]]; then
  exec "${PYTHON_BIN}" "${PROJECT_ROOT}/scripts/analyze_confirmatory_results.py" \
    --build-index \
    --artifacts-root "${ARTIFACTS_ROOT}" \
    --output-dir "${ARTIFACTS_ROOT}/analysis_v60" \
    --project-root "${PROJECT_ROOT}"
fi

mkdir -p "${ABS_ARTIFACTS}/logs"

if [[ "${MODE}" == "probe" ]]; then
  ARRAY_SPEC="$("${PYTHON_BIN}" - "${PROJECT_ROOT}" <<'PY'
import json, sys, yaml
from pathlib import Path
root = Path(sys.argv[1])
sys.path.insert(0, str(root / "src"))
sys.path.insert(0, str(root / "scripts"))
import run_confirmatory_experiment as rce
cfg = yaml.safe_load((root / "configs/confirmatory_experiment.yaml").read_text(encoding="utf-8"))
fc = json.loads((root / "docs/manifests/frozen_candidates.json").read_text(encoding="utf-8"))
tasks = rce.build_task_grid(cfg, fc)
probe_specs = {
    ("UPENN-GBM", "SMOTE", "ELASTICNET", 16, "RF"),
    ("UPENN-GBM", "ROS", "MI", 16, "RF"),
    ("UCSF-PDGM", "ROS", "MI", 16, "RF"),
    ("PI-CAI", "SMOTE", "ELASTICNET", 16, "RF"),
    ("Arita2018", "ADASYN", "MI", 4, "RF"),
}
ids = [
    str(t["task_index"])
    for t in tasks
    if (
        t["dataset_id"],
        t["context"]["sampler"],
        t["context"]["selector"],
        int(t["context"]["k"]),
        t["context"]["classifier"],
    ) in probe_specs
]
print(",".join(ids))
PY
)"
elif [[ "${MODE}" == "full" ]]; then
  MAX_IDX="$("${PYTHON_BIN}" - "${PROJECT_ROOT}" <<'PY'
import json, sys, yaml
from pathlib import Path
root = Path(sys.argv[1])
sys.path.insert(0, str(root / "src"))
sys.path.insert(0, str(root / "scripts"))
import run_confirmatory_experiment as rce
cfg = yaml.safe_load((root / "configs/confirmatory_experiment.yaml").read_text(encoding="utf-8"))
fc = json.loads((root / "docs/manifests/frozen_candidates.json").read_text(encoding="utf-8"))
print(len(rce.build_task_grid(cfg, fc)) - 1)
PY
)"
  ARRAY_SPEC="0-${MAX_IDX}%${CONCURRENCY}"
elif [[ "${MODE}" == "missing" ]]; then
  ARRAY_SPEC="$("${PYTHON_BIN}" - "${PROJECT_ROOT}" "${ABS_ARTIFACTS}" "${CONCURRENCY}" "${CLEAN_STALE_RUNNING}" "${DRY_RUN}" <<'PY'
import json, sys, yaml
from pathlib import Path
root, art, conc = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
clean_stale = sys.argv[4] == "1"
dry_run = sys.argv[5] == "1"
sys.path.insert(0, str(root / "src"))
sys.path.insert(0, str(root / "scripts"))
import run_confirmatory_experiment as rce
cfg = yaml.safe_load((root / "configs/confirmatory_experiment.yaml").read_text(encoding="utf-8"))
fc = json.loads((root / "docs/manifests/frozen_candidates.json").read_text(encoding="utf-8"))
tasks = rce.build_task_grid(cfg, fc)
logs = art / "logs"
missing = []
stale_running = []
for idx, t in enumerate(tasks):
    cid = t["config_id"]
    succ_p = logs / f"status_{cid}.SUCCESS.json"
    fail_p = logs / f"status_{cid}.FAILED.json"
    run_p = logs / f"status_{cid}.RUNNING.json"
    if succ_p.is_file() or fail_p.is_file():
        continue
    if run_p.is_file():
        stale_running.append((idx, run_p))
        if clean_stale:
            if not dry_run:
                run_p.unlink()
            missing.append(idx)
    else:
        missing.append(idx)
if stale_running and not clean_stale:
    print(
        f"WARN: {len(stale_running)} tareas tienen marcador .RUNNING.json y se omitieron; "
        "si confirmaste con squeue que no hay jobs activos, re-ejecuta con --clean-stale-running.",
        file=sys.stderr,
    )
elif stale_running and clean_stale:
    action = "se limpiarían" if dry_run else "se limpiaron"
    print(f"INFO: {action} {len(stale_running)} marcadores .RUNNING.json huérfanos.", file=sys.stderr)
if not missing:
    print("")
    sys.exit(0)
ranges = []
start = prev = missing[0]
for x in missing[1:]:
    if x == prev + 1:
        prev = x
    else:
        ranges.append(f"{start}" if start == prev else f"{start}-{prev}")
        start = prev = x
ranges.append(f"{start}" if start == prev else f"{start}-{prev}")
print(f"{','.join(ranges)}%{conc}")
PY
)"
  if [[ -z "${ARRAY_SPEC}" ]]; then
    echo "No hay tareas pendientes sin marcador en ${ABS_ARTIFACTS}."
    exit 0
  fi
fi

CMD=(
  sbatch
  --chdir="${PROJECT_ROOT}"
  --partition="${PARTITION}"
  --array="${ARRAY_SPEC}"
  --output="${ABS_ARTIFACTS}/logs/slurm_h1_%A_%a.out"
  --error="${ABS_ARTIFACTS}/logs/slurm_h1_%A_%a.err"
  --export="ALL,PROJECT_ROOT=${PROJECT_ROOT},PYTHON_BIN=${PYTHON_BIN},FROZEN_CANDIDATES=docs/manifests/frozen_candidates.json,ARTIFACTS_ROOT=${ARTIFACTS_ROOT},RUN_ID=${RUN_ID}"
)
if [[ -n "${EXCLUDE_NODES}" ]]; then
  CMD+=(--exclude="${EXCLUDE_NODES}")
fi
CMD+=("${PROJECT_ROOT}/configs/slurm/confirmatory_array.sbatch")

if [[ "${DRY_RUN}" == "1" ]]; then
  echo "${CMD[*]}"
  exit 0
fi
exec "${CMD[@]}"
