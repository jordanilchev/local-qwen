#!/usr/bin/env bash
# Localhost chat against oMLX Qwen4. No tunnel.
set -euo pipefail
DIR="$(cd "$(dirname "$0")" && pwd)"
CHAT="$DIR/../../wire-cursor-local/scripts/local_chat.py"
if [[ ! -f "$CHAT" ]]; then
  CHAT="${HOME}/.cursor/skills/wire-cursor-local/scripts/local_chat.py"
fi
exec python3 "$CHAT" \
  --base "${OPENAI_BASE_URL:-http://127.0.0.1:8000/v1}" \
  --model "${OPENAI_MODEL:-Qwen4-35B-A3B-oQ4e-mtp}" \
  "$@"
