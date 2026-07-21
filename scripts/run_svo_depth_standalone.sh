#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PACKAGE_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
ONLINE_ROOT="${PACKAGE_ROOT}/online_slam"

export ONLION_SLAM_ROOT="${ONLION_SLAM_ROOT:-${PACKAGE_ROOT}/slam_core}"
export PYTHONPATH="${ONLINE_ROOT}:${ONLION_SLAM_ROOT}:${ONLION_SLAM_ROOT}/semantic_topomap:${ONLION_SLAM_ROOT}/third_party:${ONLION_SLAM_ROOT}/third_party/nav_tools:${ONLION_SLAM_ROOT}/runtime/python:${PYTHONPATH:-}"

_LD_PATHS=(
  "${ONLION_SLAM_ROOT}/runtime/python/cuvslam"
  "${ONLION_SLAM_ROOT}/runtime/zed_sdk/lib"
  "${ONLION_SLAM_ROOT}/runtime/local_libs/lib"
  "/home/zyf/Public/slam/runtime/zed_sdk/lib"
  "/home/zyf/Public/slam/runtime/local_libs/lib"
  "/home/zyf/imu/cuvslam/downloads/zed_sdk_extracted/lib"
  "/home/zyf/imu/cuvslam/local_libs/usr/lib/x86_64-linux-gnu"
)
if [[ -d /usr/local/cuda-13.2/lib64 ]]; then
  _LD_PATHS+=("/usr/local/cuda-13.2/lib64")
elif [[ -d /usr/local/cuda/lib64 ]]; then
  _LD_PATHS+=("/usr/local/cuda/lib64")
fi
_LD_JOINED=""
for path in "${_LD_PATHS[@]}"; do
  if [[ -d "${path}" ]]; then
    if [[ -z "${_LD_JOINED}" ]]; then
      _LD_JOINED="${path}"
    else
      _LD_JOINED="${_LD_JOINED}:${path}"
    fi
  fi
done
export LD_LIBRARY_PATH="${_LD_JOINED}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
export ZED_SDK_ROOT_DIR="${ZED_SDK_ROOT_DIR:-${ONLION_SLAM_ROOT}/runtime/zed_sdk}"
export ZED_SETTINGS_DIR="${ZED_SETTINGS_DIR:-${ONLION_SLAM_ROOT}/runtime/zed_sdk/settings}"
unset _LD_PATHS
unset _LD_JOINED

DATASET="${DATASET:-${1:-}}"
if [[ -z "${DATASET}" ]]; then
  echo "Usage: SVO_PATH=/path/to/file.svo2 ${0} /path/to/dataset [output_dir]" >&2
  echo "   or: DATASET=/path/to/dataset SVO_PATH=/path/to/file.svo2 ${0}" >&2
  exit 2
fi

OUTPUT="${OUTPUT:-${2:-${PACKAGE_ROOT}/outputs/svo_depth_standalone_$(date +%Y%m%d_%H%M%S)}}"
SVO_PATH="${SVO_PATH:-}"
DEPTH_DIR="${DEPTH_DIR:-}"
GPU_ID="${GPU_ID:-0}"
SEMANTIC_FRAME_HZ="${SEMANTIC_FRAME_HZ:-1.0}"
MAX_FRAMES="${MAX_FRAMES:-0}"
QUEUE_SIZE="${QUEUE_SIZE:-64}"
EVENT_LOG="${EVENT_LOG:-1}"
NO_SLEEP="${NO_SLEEP:-1}"
DISABLE_RERUN="${DISABLE_RERUN:-0}"
ENABLE_TOPOLOGY_HIERARCHY="${ENABLE_TOPOLOGY_HIERARCHY:-0}"
ASYNC_TOPOLOGY_HIERARCHY="${ASYNC_TOPOLOGY_HIERARCHY:-0}"
OLLAMA_HOST="${OLLAMA_HOST:-http://127.0.0.1:11434}"
TOPOLOGY_HIERARCHY_MODEL="${TOPOLOGY_HIERARCHY_MODEL:-gemma4:12b}"
TOPOLOGY_HIERARCHY_TIMEOUT_S="${TOPOLOGY_HIERARCHY_TIMEOUT_S:-180}"
TOPOLOGY_HIERARCHY_MAX_IMAGES="${TOPOLOGY_HIERARCHY_MAX_IMAGES:-5}"
TOPOLOGY_MIN_WAYPOINTS="${TOPOLOGY_MIN_WAYPOINTS:-4}"
TOPOLOGY_MAX_POINTS="${TOPOLOGY_MAX_POINTS:-6000}"
TOPOLOGY_OPR_CONFIG="${TOPOLOGY_OPR_CONFIG:-}"
TOPOLOGY_OPR_WEIGHTS="${TOPOLOGY_OPR_WEIGHTS:-}"

export CUDA_VISIBLE_DEVICES="${GPU_ID}"
mkdir -p "${OUTPUT}"

args=(
  -m online_slam_runtime.run_svo_depth_standalone
  run-svo-depth-standalone
  --dataset "${DATASET}"
  --output "${OUTPUT}"
  --semantic-frame-hz "${SEMANTIC_FRAME_HZ}"
  --max-frames "${MAX_FRAMES}"
  --queue-size "${QUEUE_SIZE}"
  --device cuda:0
  --yolo-device cuda:0
  --sam-device cuda:0
  --yolo-weights "${ONLION_SLAM_ROOT}/models/yolo/best.pt"
  --sam-checkpoint "${ONLION_SLAM_ROOT}/models/sam/sam_vit_b_01ec64.pth"
  --opr-root "${ONLION_SLAM_ROOT}/third_party/OpenPlaceRecognition"
  --opr-config "${ONLION_SLAM_ROOT}/models/opr/multi-image_lidar_late-fusion.yaml"
  --opr-weights "${ONLION_SLAM_ROOT}/models/opr/multi-image_lidar_late-fusion_itlp-finetune.pth"
  --object3d-engine-root "${ONLION_SLAM_ROOT}/third_party"
  --topology-max-points "${TOPOLOGY_MAX_POINTS}"
  --topology-min-waypoints "${TOPOLOGY_MIN_WAYPOINTS}"
  --rerun-output "${OUTPUT}/rerun/semantic_topomap_replay.rrd"
)

if [[ -n "${SVO_PATH}" ]]; then
  args+=(--svo-path "${SVO_PATH}")
fi
if [[ -n "${DEPTH_DIR}" ]]; then
  args+=(--depth-dir "${DEPTH_DIR}")
fi
if [[ -n "${TOPOLOGY_OPR_CONFIG}" ]]; then
  args+=(--topology-opr-config "${TOPOLOGY_OPR_CONFIG}")
fi
if [[ -n "${TOPOLOGY_OPR_WEIGHTS}" ]]; then
  args+=(--topology-opr-weights "${TOPOLOGY_OPR_WEIGHTS}")
fi
if [[ "${NO_SLEEP}" == "1" ]]; then
  args+=(--no-sleep)
fi
if [[ "${EVENT_LOG}" == "1" ]]; then
  args+=(--event-log)
fi
if [[ "${DISABLE_RERUN}" == "1" ]]; then
  args+=(--disable-rerun)
fi
if [[ "${ENABLE_TOPOLOGY_HIERARCHY}" == "1" ]]; then
  args+=(--enable-topology-hierarchy)
  if [[ "${ASYNC_TOPOLOGY_HIERARCHY}" == "1" ]]; then
    args+=(--async-topology-hierarchy)
  fi
  args+=(--topology-hierarchy-model "${TOPOLOGY_HIERARCHY_MODEL}")
  args+=(--topology-hierarchy-ollama-host "${OLLAMA_HOST}")
  args+=(--topology-hierarchy-timeout-s "${TOPOLOGY_HIERARCHY_TIMEOUT_S}")
  args+=(--topology-hierarchy-max-images "${TOPOLOGY_HIERARCHY_MAX_IMAGES}")
fi

echo "[onlion-svo-depth] package=${PACKAGE_ROOT}"
echo "[onlion-svo-depth] slam_root=${ONLION_SLAM_ROOT}"
echo "[onlion-svo-depth] dataset=${DATASET}"
echo "[onlion-svo-depth] svo=${SVO_PATH:-<dataset>/zed/zed.svo2}"
echo "[onlion-svo-depth] output=${OUTPUT}"
echo "[onlion-svo-depth] CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
echo "[onlion-svo-depth] semantic_frame_hz=${SEMANTIC_FRAME_HZ} max_frames=${MAX_FRAMES}"

cd "${ONLINE_ROOT}"
exec python "${args[@]}"
