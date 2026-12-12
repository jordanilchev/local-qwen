#!/usr/bin/env bash
# Generic local OpenAI chat CLI (localhost).
set -euo pipefail
DIR="$(cd "$(dirname "$0")" && pwd)"
exec python3 "$DIR/local_chat.py" "$@"
