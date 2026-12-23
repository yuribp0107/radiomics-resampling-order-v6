#!/usr/bin/env bash
#SBATCH --job-name=radiomics_resampling_h1_v6
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
# Memory and walltime sized for v6.0 (5x15x3 nested CV, 37 cohorts including UPENN-GBM p=11165, UCSF-PDGM p=7105, PI-CAI n=969 p=3045)
#SBATCH --mem=16G
#SBATCH --time=16:00:00
#SBATCH --output=slurm_h1_%A_%a.out
#SBATCH --error=slurm_h1_%A_%a.err

set -euo pipefail

if [[ -z "${SLURM_ARRAY_JOB_ID:-}" || -z "${SLURM_ARRAY_TASK_ID:-}" ]]; then
  echo "ERROR: confirmatory_array.sbatch requiere ejecutarse dentro de un Slurm job array." >&2
  exit 2
fi

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

PROJECT_ROOT="${PROJECT_ROOT:-$(pwd)}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
CONFIG_PATH="${CONFIG_PATH:-configs/confirmatory_experiment.yaml}"
MANIFEST_PATH="${MANIFEST_PATH:-docs/manifests/dataset_sampling_manifest.csv}"
CACHE_DIR="${CACHE_DIR:-data/radMLBench_cache}"
FROZEN_CANDIDATES="${FROZEN_CANDIDATES:?FROZEN_CANDIDATES is required}"
ARTIFACTS_ROOT="${ARTIFACTS_ROOT:?ARTIFACTS_ROOT is required}"
RUN_ID="${RUN_ID:-h1_v60_${SLURM_ARRAY_JOB_ID}}"
ATTEMPT_ID="${ATTEMPT_ID:-slurm_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}}"

cd "${PROJECT_ROOT}"

# Transient shared-filesystem (GPFS/Lustre) import warmup retry before touching any run artifacts
import_ok=0
for attempt in 1 2 3; do
  if "${PYTHON_BIN}" -c "import pandas, scipy.stats, sklearn.ensemble, imblearn, radiomics_resampling" 2>/dev/null; then
    import_ok=1
    break
  fi
  echo "WARN: transient Python/GPFS import retry ${attempt}/3 on host $(hostname) for task ${SLURM_ARRAY_TASK_ID}" >&2
  sleep 10
done
if [[ "${import_ok}" -ne 1 ]]; then
  echo "ERROR: Python environment import failed after 3 attempts on host $(hostname)." >&2
  exit 1
fi

"${PYTHON_BIN}" scripts/run_confirmatory_experiment.py \
  --mode run-task \
  --config "${CONFIG_PATH}" \
  --manifest "${MANIFEST_PATH}" \
  --cache-dir "${CACHE_DIR}" \
  --frozen-candidates "${FROZEN_CANDIDATES}" \
  --artifacts-root "${ARTIFACTS_ROOT}" \
  --project-root "${PROJECT_ROOT}" \
  --task-index "${SLURM_ARRAY_TASK_ID}" \
  --run-id "${RUN_ID}" \
  --attempt-id "${ATTEMPT_ID}"
