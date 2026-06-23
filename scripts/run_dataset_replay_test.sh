#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATASET="${DATASET:-${1:-}}"
if [[ -z "${DATASET}" ]]; then
  echo "Usage: ${0} /path/to/dataset [prepared_dir] [cuvslam_dir]" >&2
  exit 2
fi

PREPARED_DIR="${PREPARED_DIR:-${2:-}}"
CUVSLAM_DIR="${CUVSLAM_DIR:-${3:-}}"
OUTPUT="${OUTPUT:-${ROOT}/outputs/replay_test_$(date +%Y%m%d_%H%M%S)}"

cmd=("${ROOT}/online_slam/scripts/run_online_gpu_resident.sh" "${DATASET}" "${OUTPUT}")
if [[ -n "${PREPARED_DIR}" ]]; then
  export PREPARED_DIR
fi
if [[ -n "${CUVSLAM_DIR}" ]]; then
  export CUVSLAM_DIR
  export RERUN_CUVSLAM_DIR="${RERUN_CUVSLAM_DIR:-${CUVSLAM_DIR}}"
fi

echo "[test] output=${OUTPUT}"
"${cmd[@]}" 2>&1 | tee "${OUTPUT}.log"
