#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BACKEND_DIR="$ROOT_DIR/Kiaro/backend"
DEVCONTAINER_DIR="$ROOT_DIR/.devcontainer"

pkill -f "uvicorn app.main:app" >/dev/null 2>&1 || true
pkill -f "codespace-proxy.mjs" >/dev/null 2>&1 || true

echo "[kairo-start] Starting FastAPI orchestrator on 127.0.0.1:8000..."
cd "$BACKEND_DIR"
setsid nohup "$BACKEND_DIR/.venv/bin/uvicorn" app.main:app --host 127.0.0.1 --port 8000 \
  </dev/null >/tmp/kairo-api.log 2>&1 &

for _ in $(seq 1 30); do
  if curl -fsS http://127.0.0.1:8000/api/v1/health >/dev/null 2>&1; then
    break
  fi
  sleep 1
done

echo "[kairo-start] Starting KAIRO Control Room SPA + SSE proxy on 0.0.0.0:5173..."
cd "$ROOT_DIR"
setsid nohup node "$DEVCONTAINER_DIR/codespace-proxy.mjs" \
  </dev/null >/tmp/kairo-ui.log 2>&1 &

for _ in $(seq 1 15); do
  if curl -fsS http://127.0.0.1:5173/api/v1/health >/dev/null 2>&1; then
    break
  fi
  sleep 1
done

echo "[kairo-start] KAIRO is live. UI: http://127.0.0.1:5173 | API: http://127.0.0.1:8000/api/v1/health"
