#!/usr/bin/env bash
# CLI entry for local Qwen (localhost — no Cloudflare tunnel needed).
set -euo pipefail
DIR="$(cd "$(dirname "$0")" && pwd)"
CHAT="$DIR/../../wire-cursor-local/scripts/local_chat.py"
if [[ ! -f "$CHAT" ]]; then
  CHAT="${HOME}/.cursor/skills/wire-cursor-local/scripts/local_chat.py"
fi
exec python3 "$CHAT" \
  --base "${OPENAI_BASE_URL:-http://127.0.0.1:8007/v1}" \
  --model "${OPENAI_MODEL:-qwen3.8-27b-dflash2}" \
  "$@"
