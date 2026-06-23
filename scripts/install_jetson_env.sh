#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"
VENV_DIR="${VENV_DIR:-${ROOT}/.venv}"

echo "[install] This script installs common Python/system dependencies only."
echo "[install] Install Jetson-compatible PyTorch/torchvision from NVIDIA first or set SKIP_TORCH_CHECK=1."

if [[ "${SKIP_APT:-0}" != "1" ]]; then
  sudo apt-get update
  sudo apt-get install -y \
    python3-venv python3-pip python3-dev build-essential cmake git curl wget \
    libopenblas-dev libopencv-dev libgl1 libglib2.0-0 libeigen3-dev \
    libopenmpi-dev openmpi-bin
fi

"${PYTHON_BIN}" -m venv "${VENV_DIR}"
source "${VENV_DIR}/bin/activate"
python -m pip install --upgrade pip setuptools wheel

if [[ "${SKIP_TORCH_CHECK:-0}" != "1" ]]; then
  python - <<'PY'
import sys
try:
    import torch
    print("[ok] torch", torch.__version__, "cuda", torch.cuda.is_available())
except Exception:
    print("[error] torch is not installed in this venv.")
    print("Install the JetPack-matched NVIDIA PyTorch wheel, then rerun with SKIP_TORCH_CHECK=1.")
    sys.exit(2)
PY
fi

python -m pip install \
  numpy pandas scipy pyyaml tqdm networkx plotly requests \
  opencv-python ultralytics segment-anything rerun-sdk omegaconf \
  loguru hydra-core einops matplotlib open3d numpy-quaternion \
  pytorch-metric-learning python-Levenshtein fuzzywuzzy

echo "[install] Optional: install faiss for topology legacy utilities if needed."
echo "[install] Optional: install MinkowskiEngine on Jetson only if you need CUDA OPR acceleration."
echo "[install] Done. Activate with: source ${VENV_DIR}/bin/activate"
