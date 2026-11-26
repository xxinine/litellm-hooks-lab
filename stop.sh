#!/usr/bin/env zsh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PID_FILE="$SCRIPT_DIR/litellm.pid"

if lsof -ti:4000 >/dev/null 2>&1; then
  lsof -ti:4000 | xargs kill
fi

if [[ -f "$PID_FILE" ]]; then
  rm -f "$PID_FILE"
fi