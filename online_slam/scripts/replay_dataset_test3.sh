#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ONLINE_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
PACKAGE_ROOT="$(cd "${ONLINE_ROOT}/.." && pwd)"

export ONLION_SLAM_ROOT="${ONLION_SLAM_ROOT:-${PACKAGE_ROOT}/slam_core}"
export PYTHONPATH="${ONLINE_ROOT}:${ONLION_SLAM_ROOT}:${ONLION_SLAM_ROOT}/semantic_topomap:${ONLION_SLAM_ROOT}/third_party:${ONLION_SLAM_ROOT}/third_party/nav_tools:${ONLION_SLAM_ROOT}/runtime/python:${PYTHONPATH:-}"

DATASET="${1:-${DATASET:-}}"
MODE="${2:-${MODE:-frame}}"
SPEED="${3:-${SPEED:-1.0}}"

if [[ -z "${DATASET}" ]]; then
  echo "Usage: ${0} /path/to/dataset [frame|cuvslam|all] [speed]" >&2
  exit 2
fi

cd "${ONLINE_ROOT}"
python -m online_slam_runtime replay \
  --dataset "${DATASET}" \
  --mode "${MODE}" \
  --speed "${SPEED}"
