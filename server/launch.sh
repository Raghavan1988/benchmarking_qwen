#!/usr/bin/env bash
# Launch SGLang for Qwen3-8B-FP8 on a single 16 GB GPU.
# Usage: server/launch.sh [extra sglang flags...]   e.g. server/launch.sh --kv-cache-dtype fp8_e5m2
set -euo pipefail
cd "$(dirname "$0")/.."
MODEL="${MODEL:-Qwen/Qwen3-8B-FP8}"
PORT="${PORT:-30010}"
exec .venv/bin/python -m sglang.launch_server \
  --model-path "$MODEL" \
  --context-length "${CONTEXT_LENGTH:-32768}" \
  --mem-fraction-static "${MEM_FRACTION:-0.82}" \
  --chunked-prefill-size "${CHUNKED_PREFILL:-4096}" \
  --max-running-requests "${MAX_RUNNING:-16}" \
  --enable-metrics \
  --host 127.0.0.1 --port "$PORT" \
  "$@"
