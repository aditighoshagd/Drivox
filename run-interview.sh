#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

if [[ ! -x .venv/bin/python ]]; then
  echo "Drivox Python environment is missing. Run the setup steps first." >&2
  exit 1
fi
if ! command -v cloudflared >/dev/null 2>&1; then
  echo "cloudflared is missing. Install it with: brew install cloudflared" >&2
  exit 1
fi
if lsof -nP -iTCP:8000 -sTCP:LISTEN >/dev/null 2>&1; then
  echo "Port 8000 is already in use. Stop that process and run this script again." >&2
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

for ((attempt=1; attempt<=90; attempt++)); do
  if ! kill -0 "$api_pid" 2>/dev/null; then
    echo "Drivox backend failed to start." >&2
    exit 1
  fi
  if curl --silent --fail --max-time 2 http://127.0.0.1:8000/health >/dev/null; then break; fi
  sleep 1
done

if ! curl --silent --fail --max-time 2 http://127.0.0.1:8000/health >/dev/null; then
  echo "Timed out waiting for the Drivox backend." >&2
  exit 1
fi

echo "Drivox backend is ready. Starting the secure tunnel..."
echo "Keep this window open during the interview. Press Ctrl+C when finished."
cloudflared tunnel --url http://127.0.0.1:8000 2>&1 | while IFS= read -r line; do
  echo "$line"
  if [[ "$line" =~ https://[^[:space:]]+\.trycloudflare\.com ]]; then
    url="${BASH_REMATCH[0]}"
    printf '\nVITE_API_BASE_URL=%s\n\n' "$url"
    printf '%s\n' "$url" > .venv/latest-tunnel-url.txt
    echo "Paste that URL into Vercel, then redeploy Production."
  fi
done &
tunnel_pid=$!
wait "$tunnel_pid"
