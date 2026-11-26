#!/usr/bin/env zsh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
LOG_FILE="$SCRIPT_DIR/litellm.log"
PID_FILE="$SCRIPT_DIR/litellm.pid"

cd "$SCRIPT_DIR"

if [[ ! -d .venv ]]; then
  echo "Missing .venv. Run the initial setup first."
  exit 1
fi

if command -v docker >/dev/null 2>&1; then
  docker start litellm-pg >/dev/null 2>&1 || true
fi

if [[ -f "$PID_FILE" ]] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
  echo "LiteLLM is already running with pid $(cat "$PID_FILE")"
  exit 0
fi

source .venv/bin/activate
unset AZURE_OPENAI_API_KEY AZURE_API_KEY OPENAI_API_KEY AZURE_AD_TOKEN LITELLM_LOG
set -a
source .env
set +a

unset LITELLM_LOG
export LITELLM_DISABLE_NO_REDIS_WARNING=true
# Avoid TLS resets caused by post-quantum key shares (see openssl-classic-groups.cnf).
export OPENSSL_CONF="${OPENSSL_CONF:-$SCRIPT_DIR/openssl-classic-groups.cnf}"
nohup litellm --config config.yaml --port 4000 --num_workers 1 > "$LOG_FILE" 2>&1 &
echo $! > "$PID_FILE"
echo "LiteLLM started in background. pid=$(cat "$PID_FILE") log=$LOG_FILE"