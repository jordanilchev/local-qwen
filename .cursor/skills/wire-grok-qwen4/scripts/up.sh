#!/usr/bin/env bash
# Start local Qwen4 (oMLX) if needed, register it with Grok Build, validate.
set -euo pipefail
DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$DIR/../../../.." && pwd)"
PORT=8000
MODEL_ID="Qwen4-35B-A3B-oQ4e-mtp"
CONFIG="${GROK_CONFIG:-${HOME}/.grok/config.toml}"
LOG="${LOG_SERVER:-/tmp/wire-grok-qwen4-server.log}"
WAIT_SECS="${WAIT_SECS:-300}"
OMX="${HOME}/.omlx/venv/bin/omlx"
VALIDATE="$ROOT/.cursor/skills/wire-cursor-local/scripts/validate.py"

python3 "$DIR/install_config.py" --self-test
python3 "$DIR/install_config.py" --config "$CONFIG"

health_ok() {
  curl -sf -m 3 "http://127.0.0.1:${PORT}/v1/models" >/dev/null
}

if health_ok; then
  echo "server already up on :${PORT}"
else
  if [[ ! -x "$OMX" ]]; then
    echo "omlx not found at $OMX" >&2
    exit 1
  fi
  : >"$LOG"
  nohup caffeinate -dims "$OMX" serve \
    --model-dir "${HOME}/.omlx/models" \
    --host 127.0.0.1 \
    --port "$PORT" \
    --memory-guard-gb 24 \
    --headless \
    >"$LOG" 2>&1 &
  echo "starting omlx pid=$! (log $LOG)"
  ready=0
  for _ in $(seq 1 $((WAIT_SECS / 2))); do
    if health_ok; then
      ready=1
      break
    fi
    sleep 2
  done
  if [[ "$ready" -ne 1 ]]; then
    echo "server startup timeout; tail $LOG:" >&2
    tail -40 "$LOG" >&2 || true
    exit 1
  fi
  echo "server ready"
fi

python3 "$VALIDATE" \
  --base "http://127.0.0.1:${PORT}/v1" \
  --model "$MODEL_ID" \
  --api-key local \
  --completion-cap 200 \
  --out /tmp/wire-grok-qwen4-validate.json

echo
echo "Grok Build model: qwen4"
echo "In a session:     /model qwen4"
echo "One shot:         grok -m qwen4 -p \"Reply with OK only.\""
echo "Base URL:         http://127.0.0.1:${PORT}/v1"
echo "Config:           ${CONFIG}"
echo "Default model was not changed."
