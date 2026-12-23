#!/usr/bin/env bash
#SBATCH --job-name=radiomics_resampling_pilot
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=01:00:00
#SBATCH --output=slurm_pilot_%j.out
#SBATCH --error=slurm_pilot_%j.err

set -euo pipefail

if [[ -n "${SLURM_ARRAY_JOB_ID:-}" || -n "${SLURM_ARRAY_TASK_ID:-}" ]]; then
  echo "ERROR: pilot_engineering.sbatch no puede ejecutarse como job array." >&2
  exit 2
fi

PROJECT_ROOT="${PROJECT_ROOT:-$(pwd)}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
DATASET_ID="${DATASET_ID:-Fusco2022}"
OUTPUT_DIR="${OUTPUT_DIR:-${PROJECT_ROOT}/engineering_runs/${DATASET_ID}_${SLURM_JOB_ID}}"
EXTRA_PILOT_ARGS="${EXTRA_PILOT_ARGS:-}"

cd "${PROJECT_ROOT}"
if [[ -n "${EXTRA_PILOT_ARGS}" ]]; then
  # shellcheck disable=SC2086
  "${PYTHON_BIN}" scripts/run_pilot_engineering.py --config configs/confirmatory_experiment.yaml --contract configs/scientific_contract.yaml --dataset "${DATASET_ID}" --output-dir "${OUTPUT_DIR}" ${EXTRA_PILOT_ARGS}
else
  "${PYTHON_BIN}" scripts/run_pilot_engineering.py --config configs/confirmatory_experiment.yaml --contract configs/scientific_contract.yaml --dataset "${DATASET_ID}" --output-dir "${OUTPUT_DIR}"
fi
