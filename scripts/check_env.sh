#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export ONLION_SLAM_ROOT="${ONLION_SLAM_ROOT:-${ROOT}/slam_core}"
export PYTHONPATH="${ROOT}/online_slam:${ONLION_SLAM_ROOT}:${ONLION_SLAM_ROOT}/semantic_topomap:${ONLION_SLAM_ROOT}/third_party:${ONLION_SLAM_ROOT}/third_party/nav_tools:${ONLION_SLAM_ROOT}/runtime/python:${PYTHONPATH:-}"

echo "[check] package root: ${ROOT}"
echo "[check] slam root: ${ONLION_SLAM_ROOT}"
echo "[check] python: $(command -v python)"
python - <<'PY'
import importlib
mods = [
    "numpy", "cv2", "torch", "torchvision", "networkx", "plotly",
    "ultralytics", "segment_anything", "rerun", "yaml",
]
for name in mods:
    try:
        mod = importlib.import_module(name)
        version = getattr(mod, "__version__", "unknown")
        print(f"[ok] {name}: {version}")
    except Exception as exc:
        print(f"[missing] {name}: {exc}")
try:
    import torch
    print(f"[torch] cuda_available={torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"[torch] device={torch.cuda.get_device_name(0)}")
except Exception:
    pass
for name in ["online_slam_runtime.parallel_runtime", "semantic_topomap.llm_topology_hierarchy", "build_nav_graph_nx"]:
    try:
        importlib.import_module(name)
        print(f"[ok] import {name}")
    except Exception as exc:
        print(f"[missing] import {name}: {exc}")
PY

echo "[check] model files"
for path in \
  "${ONLION_SLAM_ROOT}/models/yolo/best.pt" \
  "${ONLION_SLAM_ROOT}/models/sam/sam_vit_b_01ec64.pth" \
  "${ONLION_SLAM_ROOT}/models/opr/multi-image_lidar_late-fusion.yaml" \
  "${ONLION_SLAM_ROOT}/models/opr/multi-image_lidar_late-fusion_itlp-finetune.pth"; do
  if [[ -f "$path" ]]; then
    echo "[ok] $path"
  else
    echo "[missing] $path"
  fi
done

if command -v ollama >/dev/null 2>&1; then
  echo "[check] ollama installed: $(ollama --version 2>/dev/null || true)"
  OLLAMA_HOST="${OLLAMA_HOST:-http://127.0.0.1:11434}" ollama ps || true
else
  echo "[missing] ollama command"
fi
