#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 || $# -gt 2 ]]; then
  echo "Usage: bash gcp_vm_bootstrap.sh gs://<bucket> [work_dir]" >&2
  exit 2
fi

GCS_BUCKET="${1%/}"
WORK_DIR="${2:-${HOME}/work}"
TARBALL_NAME="radiomics_resampling_v60_slurm_release.tar.gz"
SHA_NAME="${TARBALL_NAME}.sha256"
REPO_DIR="${WORK_DIR}/radiomics-resampling"

echo "[gcp_vm_bootstrap] Installing OS dependencies (python3-venv, python3-pip, tmux, htop, ca-certificates)"
export DEBIAN_FRONTEND=noninteractive
sudo apt-get update -qq
sudo apt-get install -y -qq python3-venv python3-pip tmux htop ca-certificates

mkdir -p "${WORK_DIR}"
echo "[gcp_vm_bootstrap] Downloading release bundle from ${GCS_BUCKET}/release/ into ${WORK_DIR}"
gcloud storage cp \
  "${GCS_BUCKET}/release/${TARBALL_NAME}" \
  "${GCS_BUCKET}/release/${SHA_NAME}" \
  "${WORK_DIR}/"

(
  cd "${WORK_DIR}"
  echo "[gcp_vm_bootstrap] Verifying SHA-256 checksum (${SHA_NAME})"
  sha256sum -c "${SHA_NAME}"
  echo "[gcp_vm_bootstrap] Extracting ${TARBALL_NAME} into ${WORK_DIR}"
  tar -xzf "${TARBALL_NAME}" -C "${WORK_DIR}"
)

if [[ ! -d "${REPO_DIR}" ]]; then
  echo "ERROR: Expected extracted directory ${REPO_DIR} not found." >&2
  exit 2
fi

echo "[gcp_vm_bootstrap] Running scripts/setup_slurm_env.sh inside ${REPO_DIR}"
cd "${REPO_DIR}"
bash scripts/setup_slurm_env.sh

cat <<EOF

[gcp_vm_bootstrap] VM ready at ${REPO_DIR}.

1) Probe wave (30 tasks = heavy + stratified; projects runtime & USD cost):
   tmux new-session -d -s probe_v60 "cd '${REPO_DIR}' && .venv/bin/python scripts/run_gcp_vm_queue.py \\
     --artifacts-root confirmatory_runs/probe_v60 \\
     --run-id probe_v60 \\
     --attempt-id gcp_std32_probe \\
     --workers 30 \\
     --probe-wave \\
     --probe-wave-size 30 \\
     --gcs-backup-uri '${GCS_BUCKET}/runs/probe_v60' \\
     2>&1 | tee '${WORK_DIR}/probe_v60.console.log'"
   tmux attach -t probe_v60

2) Full confirmatory H1 run (5,328 tasks on 30 workers, GCS sync every 15m, post-analyze & auto-shutdown):
   tmux new-session -d -s h1_v60 "cd '${REPO_DIR}' && .venv/bin/python scripts/run_gcp_vm_queue.py \\
     --artifacts-root confirmatory_runs/h1_v60 \\
     --run-id h1_v60 \\
     --attempt-id gcp_std32_full \\
     --workers 30 \\
     --gcs-backup-uri '${GCS_BUCKET}/runs/h1_v60' \\
     --sync-interval-sec 900 \\
     --post-analyze \\
     --shutdown-on-complete \\
     2>&1 | tee '${WORK_DIR}/h1_v60.console.log'"
   tmux attach -t h1_v60

(If resuming after any interruption, add --clean-stale-running only after confirming no worker is active.)
EOF
