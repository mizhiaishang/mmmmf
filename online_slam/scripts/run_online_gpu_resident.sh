#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ONLINE_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
PACKAGE_ROOT="$(cd "${ONLINE_ROOT}/.." && pwd)"

export ONLION_SLAM_ROOT="${ONLION_SLAM_ROOT:-${PACKAGE_ROOT}/slam_core}"
export PYTHONPATH="${ONLINE_ROOT}:${ONLION_SLAM_ROOT}:${ONLION_SLAM_ROOT}/semantic_topomap:${ONLION_SLAM_ROOT}/third_party:${ONLION_SLAM_ROOT}/third_party/nav_tools:${ONLION_SLAM_ROOT}/runtime/python:${PYTHONPATH:-}"

DATASET="${DATASET:-${1:-}}"
if [[ -z "${DATASET}" ]]; then
  echo "Usage: DATASET=/path/to/dataset ${0}" >&2
  echo "   or: ${0} /path/to/dataset [output_dir]" >&2
  exit 2
fi

OUTPUT="${OUTPUT:-${2:-${PACKAGE_ROOT}/outputs/online_run_$(date +%Y%m%d_%H%M%S)}}"
PREPARED_DIR="${PREPARED_DIR:-}"
CUVSLAM_DIR="${CUVSLAM_DIR:-}"
RERUN_CUVSLAM_DIR="${RERUN_CUVSLAM_DIR:-${CUVSLAM_DIR}}"
GPU_ID="${GPU_ID:-0}"
SEMANTIC_FRAME_HZ="${SEMANTIC_FRAME_HZ:-1.0}"
QUEUE_SIZE="${QUEUE_SIZE:-64}"
STARTUP_TIMEOUT_S="${STARTUP_TIMEOUT_S:-300}"
MAX_FRAMES="${MAX_FRAMES:-0}"
POSE_MODE="${POSE_MODE:-auto}"
SVO_PATH="${SVO_PATH:-}"
EVENT_LOG="${EVENT_LOG:-1}"
NO_SLEEP="${NO_SLEEP:-0}"
OLLAMA_HOST="${OLLAMA_HOST:-http://127.0.0.1:11434}"
TOPOLOGY_MIN_WAYPOINTS="${TOPOLOGY_MIN_WAYPOINTS:-5}"
TOPOLOGY_HIERARCHY_MODEL="${TOPOLOGY_HIERARCHY_MODEL:-gemma4:12b}"
ENABLE_TOPOLOGY_HIERARCHY="${ENABLE_TOPOLOGY_HIERARCHY:-0}"
ASYNC_TOPOLOGY_HIERARCHY="${ASYNC_TOPOLOGY_HIERARCHY:-0}"

export CUDA_VISIBLE_DEVICES="${GPU_ID}"
mkdir -p "${OUTPUT}"

args=(
  -m online_slam_runtime run-online
  --dataset "${DATASET}"
  --output "${OUTPUT}"
  --semantic-frame-hz "${SEMANTIC_FRAME_HZ}"
  --queue-size "${QUEUE_SIZE}"
  --process-startup-timeout-s "${STARTUP_TIMEOUT_S}"
  --pose-mode "${POSE_MODE}"
  --topology-min-waypoints "${TOPOLOGY_MIN_WAYPOINTS}"
  --device cuda:0
  --yolo-device cuda:0
  --sam-device cuda:0
  --yolo-weights "${ONLION_SLAM_ROOT}/models/yolo/best.pt"
  --sam-checkpoint "${ONLION_SLAM_ROOT}/models/sam/sam_vit_b_01ec64.pth"
  --opr-root "${ONLION_SLAM_ROOT}/third_party/OpenPlaceRecognition"
  --opr-config "${ONLION_SLAM_ROOT}/models/opr/multi-image_lidar_late-fusion.yaml"
  --opr-weights "${ONLION_SLAM_ROOT}/models/opr/multi-image_lidar_late-fusion_itlp-finetune.pth"
  --object3d-engine-root "${ONLION_SLAM_ROOT}/third_party"
  --rerun-output "${OUTPUT}/rerun/semantic_topomap_replay.rrd"
)

if [[ "${ENABLE_TOPOLOGY_HIERARCHY}" == "1" ]]; then
  args+=(--enable-topology-hierarchy)
  if [[ "${ASYNC_TOPOLOGY_HIERARCHY}" == "1" ]]; then
    args+=(--async-topology-hierarchy)
  fi
  args+=(--topology-hierarchy-model "${TOPOLOGY_HIERARCHY_MODEL}")
  args+=(--topology-hierarchy-ollama-host "${OLLAMA_HOST}")
  args+=(--topology-hierarchy-timeout-s "${TOPOLOGY_HIERARCHY_TIMEOUT_S:-180}")
  args+=(--topology-hierarchy-max-images "${TOPOLOGY_HIERARCHY_MAX_IMAGES:-5}")
fi

if [[ -n "${PREPARED_DIR}" ]]; then
  args+=(--prepared-dir "${PREPARED_DIR}")
fi
if [[ -n "${CUVSLAM_DIR}" ]]; then
  args+=(--cuvslam-dir "${CUVSLAM_DIR}")
fi
if [[ -n "${RERUN_CUVSLAM_DIR}" ]]; then
  args+=(--rerun-cuvslam-dir "${RERUN_CUVSLAM_DIR}")
fi
if [[ -n "${SVO_PATH}" ]]; then
  args+=(--svo-path "${SVO_PATH}")
fi
if [[ "${MAX_FRAMES}" != "0" ]]; then
  args+=(--max-frames "${MAX_FRAMES}")
fi
if [[ "${NO_SLEEP}" == "1" ]]; then
  args+=(--no-sleep)
fi
if [[ "${EVENT_LOG}" == "1" ]]; then
  args+=(--event-log)
fi

echo "[onlion] package=${PACKAGE_ROOT}"
echo "[onlion] slam_root=${ONLION_SLAM_ROOT}"
echo "[onlion] dataset=${DATASET}"
echo "[onlion] output=${OUTPUT}"
echo "[onlion] CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
echo "[onlion] ollama=${OLLAMA_HOST} model=${TOPOLOGY_HIERARCHY_MODEL}"

cd "${ONLINE_ROOT}"
exec python "${args[@]}"
