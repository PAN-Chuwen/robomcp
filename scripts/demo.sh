#!/usr/bin/env bash
# Local demo stack in one command: Docker (colima) → Postgres + MinIO → migrations → API → web → workers.
#
#   scripts/demo.sh start [workers]   # default 2 workers; 0 = browse results only, no LLM calls
#   scripts/demo.sh stop              # stops API, web and workers (containers keep running; `make down` stops them)
#   scripts/demo.sh status
#
# Logs and pids go to out/demo/. The web app runs as `next dev` so the dev key in packages/web/.env.local skips
# sign-in; pages are requested once after start so the first click in a demo is not a compile.
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=out/demo
mkdir -p "$OUT"

up() { curl -s -o /dev/null -m 2 "$1"; }

wait_for() {  # url, name, seconds
  for _ in $(seq 1 "$3"); do up "$1" && { echo "  $2 up"; return 0; }; sleep 1; done
  echo "  $2 did not come up; see $OUT/$2.log" >&2; return 1
}

start_bg() {  # name, command...
  local name=$1; shift
  if [ -f "$OUT/$name.pid" ] && kill -0 "$(cat "$OUT/$name.pid")" 2>/dev/null; then
    echo "  $name already running"; return 0
  fi
  nohup "$@" >"$OUT/$name.log" 2>&1 &
  echo $! >"$OUT/$name.pid"
}

stop_pid() {  # name
  local f="$OUT/$1.pid"
  [ -f "$f" ] || return 0
  local pid; pid=$(cat "$f")
  # the process group: uv run / npm spawn children (the worker's MCP server, next-server)
  kill -TERM -- "-$(ps -o pgid= "$pid" | tr -d ' ')" 2>/dev/null || kill "$pid" 2>/dev/null || true
  rm -f "$f"
}

cmd=${1:-start}
case "$cmd" in
start)
  workers=${2:-2}
  echo "docker"
  if ! docker info >/dev/null 2>&1; then
    command -v colima >/dev/null && colima start || { echo "  start Docker first" >&2; exit 1; }
  fi
  docker compose up -d --wait >/dev/null && echo "  postgres + minio healthy"
  echo "migrations"
  uv run --package robomcp-platform alembic -c packages/platform/alembic.ini upgrade head 2>&1 | tail -1
  echo "api :8000"
  start_bg api uv run --package robomcp-platform uvicorn robomcp_platform.api.app:create_app --factory --port 8000
  wait_for http://localhost:8000/healthz api 60
  echo "web :3000"
  (cd packages/web && [ -d node_modules ] || npm install --no-audit --no-fund)
  start_bg web bash -c "cd packages/web && exec npm run dev"
  wait_for http://localhost:3000/sign-in web 120
  # a counting loop: BSD `seq 1 0` counts down (prints 1 and 0), so WORKERS=0 started two workers
  for ((i = 1; i <= workers; i++)); do start_bg "worker$i" uv run --package robomcp-platform robomcp-worker; done
  echo "workers: $workers"
  echo "warming pages"
  for path in / /sign-in; do up "http://localhost:3000$path" || true; done
  echo "ready: http://localhost:3000   (docs/demo.md has the walkthrough)"
  ;;
stop)
  for f in "$OUT"/*.pid; do [ -e "$f" ] && stop_pid "$(basename "$f" .pid)"; done
  echo "stopped api, web, workers (containers still up; make down stops them)"
  ;;
status)
  docker compose ps --format '{{.Name}} {{.Status}}' 2>/dev/null || echo "docker: down"
  up http://localhost:8000/healthz && echo "api: up" || echo "api: down"
  up http://localhost:3000/sign-in && echo "web: up" || echo "web: down"
  n=0; for f in "$OUT"/worker*.pid; do [ -e "$f" ] && kill -0 "$(cat "$f")" 2>/dev/null && n=$((n + 1)); done
  echo "workers: $n"
  ;;
*) echo "usage: scripts/demo.sh start [workers] | stop | status" >&2; exit 2 ;;
esac
