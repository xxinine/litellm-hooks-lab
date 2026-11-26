#!/usr/bin/env zsh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

cd "$SCRIPT_DIR"

if [[ ! -d .venv ]]; then
  echo "Missing .venv. Run the initial setup first."
  exit 1
fi

if ! command -v docker >/dev/null 2>&1; then
  echo "Docker is required for PostgreSQL but was not found."
  exit 1
fi

if ! docker info >/dev/null 2>&1; then
  echo "Docker is not running. Start Docker Desktop, then run ./start.sh again."
  exit 1
fi

if ! docker start litellm-pg >/dev/null 2>&1; then
  echo "PostgreSQL container 'litellm-pg' was not found or could not be started."
  exit 1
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
exec litellm --config config.yaml --port 4000 --num_workers 1