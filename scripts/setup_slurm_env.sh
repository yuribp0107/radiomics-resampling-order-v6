#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"

PYTHON_BIN="${PYTHON_BIN:-python3}"
VENV_DIR="${VENV_DIR:-.venv}"

if ! command -v "${PYTHON_BIN}" >/dev/null 2>&1; then
  echo "ERROR: Python binary '${PYTHON_BIN}' not found in PATH." >&2
  exit 2
fi

"${PYTHON_BIN}" - <<'PY'
import sys
if sys.version_info < (3, 12):
    raise SystemExit(
        f"ERROR: Python >= 3.12 required; detected {sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    )
print(f"[setup_slurm_env] Using Python {sys.version.split()[0]}")
PY

if [[ ! -x "${VENV_DIR}/bin/python" ]]; then
  echo "[setup_slurm_env] Creating virtual environment at ${VENV_DIR}"
  "${PYTHON_BIN}" -m venv "${VENV_DIR}"
fi

VENV_PY="${PROJECT_ROOT}/${VENV_DIR}/bin/python"
echo "[setup_slurm_env] Upgrading packaging toolchain & installing radiomics-resampling[dev,statistics]"
"${VENV_PY}" -m pip install --upgrade pip "setuptools>=68.0.0" wheel
"${VENV_PY}" -m pip install --no-build-isolation -e ".[dev,statistics]"

echo "[setup_slurm_env] Verifying frozen v6.0 manifest & 38 cached .csv.gz checksums"
"${VENV_PY}" scripts/freeze_radmlbench_manifest.py --verify-existing-manifest

DRY_ROOT="$(mktemp -d "${TMPDIR:-/tmp}/radiomics_dry_XXXXXX")"
trap 'rm -rf "${DRY_ROOT}"' EXIT
echo "[setup_slurm_env] Running dry-run-tasks preflight check"
"${VENV_PY}" scripts/run_confirmatory_experiment.py \
  --mode dry-run-tasks \
  --config configs/confirmatory_experiment.yaml \
  --manifest docs/manifests/dataset_sampling_manifest.csv \
  --cache-dir data/radMLBench_cache \
  --frozen-candidates docs/manifests/frozen_candidates.json \
  --artifacts-root "${DRY_ROOT}" \
  --project-root "${PROJECT_ROOT}"

cat <<EOF

[setup_slurm_env] Environment verified cleanly on ${PROJECT_ROOT}.

1) Synthetic smoke test on debug partition:
   bash scripts/launch_leftraru_v6.sh --smoke

2) Heavy-task Slurm probe (UPENN-GBM ELASTICNET/MI+RF, UCSF-PDGM MI+RF, PI-CAI ELASTICNET+RF, Arita2018 MI+RF; 5x15x3 CV):
   bash scripts/launch_leftraru_v6.sh --probe --exclude mn011

3) Full confirmatory H1 job array (5,328 tasks = 37 cohorts x 144 contexts, 5x15x3 CV):
   bash scripts/launch_leftraru_v6.sh --full --concurrency 80 --exclude mn011

4) Auto-retry only missing tasks (e.g., excluding a degraded node):
   bash scripts/launch_leftraru_v6.sh --missing --concurrency 40 --exclude mn011

5) Post-run index build, fail-closed provenance audit, and v6.0 statistical report:
   bash scripts/launch_leftraru_v6.sh --analyze
EOF
