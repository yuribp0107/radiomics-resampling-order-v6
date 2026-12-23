#!/usr/bin/env bash
#SBATCH --job-name=radiomics_resampling_smoke
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=2G
#SBATCH --time=00:15:00
#SBATCH --output=slurm_smoke_%j.out
#SBATCH --error=slurm_smoke_%j.err

set -euo pipefail

if [[ -n "${SLURM_ARRAY_JOB_ID:-}" || -n "${SLURM_ARRAY_TASK_ID:-}" ]]; then
  echo "ERROR: smoke_test.sbatch no puede ejecutarse como job array." >&2
  exit 2
fi

PROJECT_ROOT="${PROJECT_ROOT:-$(pwd)}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${PROJECT_ROOT}/smoke_runs_${SLURM_JOB_ID}}"
export OUTPUT_ROOT

EXTRA_ARGS=()
if [[ "${VERIFY_METHODOLOGY:-0}" == "1" ]]; then
  EXTRA_ARGS+=("--verify-methodology")
fi

cd "${PROJECT_ROOT}"
"${PYTHON_BIN}" scripts/run_smoke_test.py   --config configs/confirmatory_experiment.yaml   --output-root "${OUTPUT_ROOT}"   "${EXTRA_ARGS[@]}"

"${PYTHON_BIN}" -c "
import json, os
from radiomics_resampling.validation.slurm import validate_smoke_artifacts
report = validate_smoke_artifacts(os.environ['OUTPUT_ROOT'], expected_job_id=os.environ.get('SLURM_JOB_ID'))
print('SMOKE_ARTIFACTS_VALIDATED:', json.dumps(report, sort_keys=True))
"
