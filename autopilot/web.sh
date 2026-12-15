#!/bin/bash
# web.sh start | stop | reset: the app on http://localhost:8010, for looking at pages.
# It runs on its own local Postgres in .autopilot/webdb, filled with made-up postings.
# There is no Gemini key here, so the assistant shows its "resting" fallback.
# `reset` throws the preview database away, accounts included.
cd "$(dirname "$0")/.." || exit 1
mkdir -p .autopilot; P=.autopilot/web.pid; D="$PWD/.autopilot/webdb"; PORT=8010
unset GEMINI_API_KEY GOOGLE_API_KEY EVAL_DATA_TOKEN
stop() { [ -f "$P" ] && { pkill -P "$(cat $P)" 2>/dev/null; kill "$(cat $P)" 2>/dev/null; rm -f "$P"; }; autopilot/db.sh down "$D"; true; }
case "$1" in
  stop) stop ;;
  reset) stop; rm -rf "$D"; echo "preview database removed" ;;
  start) stop
    [ -f pyproject.toml ] || { echo "no app yet"; exit 1; }
    export DATABASE_URL; DATABASE_URL=$(autopilot/db.sh up "$D") || exit 1
    export ADMIN_API_KEY=dev-admin-local PUBLIC_BASE_URL=http://localhost:$PORT LOG_LEVEL=INFO GEMINI_TIER=free
    [ -f alembic.ini ] && { uv run alembic upgrade head > .autopilot/web.log 2>&1 || { tail -20 .autopilot/web.log; exit 1; }; }
    # Made-up postings, once. `jobmatch dev seed` is built in T11.
    if uv run jobmatch dev seed --help >/dev/null 2>&1; then uv run jobmatch dev seed --if-empty >> .autopilot/web.log 2>&1 || { tail -20 .autopilot/web.log; exit 1; }; fi
    nohup uv run uvicorn jobmatch.api.main:app --host 127.0.0.1 --port $PORT >> .autopilot/web.log 2>&1 & echo $! > "$P"
    for _ in $(seq 90); do [ "$(curl -s -o /dev/null -w '%{http_code}' http://localhost:$PORT/healthz)" = 200 ] && { echo "up: http://localhost:$PORT"; exit 0; }; sleep 1; done
    tail -30 .autopilot/web.log; stop; exit 1 ;;
  *) echo "web.sh start|stop|reset"; exit 1 ;;
esac
