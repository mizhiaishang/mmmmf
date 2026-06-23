#!/usr/bin/env bash
set -euo pipefail

MODEL="${MODEL:-gemma4:12b}"
KEEP_ALIVE="${KEEP_ALIVE:-24h}"
HOST_URL="${OLLAMA_HOST:-http://127.0.0.1:11434}"

if ! command -v ollama >/dev/null 2>&1; then
  echo "[ollama] Installing Ollama..."
  curl -fsSL https://ollama.com/install.sh | sh
fi

echo "[ollama] Pulling ${MODEL}"
OLLAMA_HOST="${HOST_URL}" ollama pull "${MODEL}"

echo "[ollama] Warming ${MODEL}; keep_alive=${KEEP_ALIVE}"
curl -s "${HOST_URL}/api/generate" \
  -H 'Content-Type: application/json' \
  -d "{\"model\":\"${MODEL}\",\"prompt\":\"只回答：ready\",\"stream\":false,\"keep_alive\":\"${KEEP_ALIVE}\"}" | python -m json.tool || true

echo "[ollama] Current models"
OLLAMA_HOST="${HOST_URL}" ollama ps || true
