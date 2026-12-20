#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

if [[ ! -x .venv/bin/python ]] || ! command -v cloudflared >/dev/null; then
  echo "Install the project .venv and cloudflared first." >&2
  exit 1
fi
if lsof -nP -iTCP:8000 -sTCP:LISTEN >/dev/null; then
  echo "Port 8000 is busy. Stop the existing server and try again." >&2
  exit 1
fi

export DRIVOX_DB_PATH="$PWD/.venv/interview-telemetry.db"
.venv/bin/python -m uvicorn src.api.app:app --host 127.0.0.1 --port 8000 &
api_pid=$!
tunnel_pid=""
cleanup() {
  if [[ -n "$tunnel_pid" ]]; then kill "$tunnel_pid" 2>/dev/null || true; fi
  kill "$api_pid" 2>/dev/null || true
  wait "$tunnel_pid" 2>/dev/null || true
  wait "$api_pid" 2>/dev/null || true
}
trap cleanup EXIT INT TERM

for ((attempt=0; attempt<90; attempt++)); do
  if ! kill -0 "$api_pid" 2>/dev/null; then
    echo "Drivox failed to start. See the API error above." >&2
    exit 1
  fi
  if curl --silent --fail --max-time 2 http://127.0.0.1:8000/health >/dev/null; then
    echo "API ready. Copy the HTTPS trycloudflare.com address below into VITE_API_BASE_URL."
    echo "Keep this terminal open. Press Ctrl+C to end the interview session."
    cloudflared tunnel --url http://127.0.0.1:8000 2>&1 | while IFS= read -r line; do
      echo "$line"
      if [[ "$line" =~ https://[^[:space:]]+\.trycloudflare\.com ]]; then
        printf '\nVITE_API_BASE_URL=%s\n' "${BASH_REMATCH[0]}"
      fi
    done &
    tunnel_pid=$!
    wait "$tunnel_pid"
    exit $?
  fi
  sleep 1
done
echo "Timed out waiting for the Drivox API." >&2
exit 1
