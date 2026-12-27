#!/bin/bash
# A throwaway local Postgres for tests and the preview. Never connects to anything else.
#   preview_db.sh up DIR     start a fresh or existing cluster in DIR, print its DATABASE_URL
#   preview_db.sh down DIR   stop it
#   preview_db.sh url DIR    print the DATABASE_URL
# Postgres.app here is 18 with pgvector 0.8.1. Production is Postgres 17 with pgvector 1.0, so avoid
# 18-only syntax and set hnsw.iterative_scan explicitly (it is off by default before pgvector 1.0).
# DIR must be a short path: Unix socket paths are limited to about 100 characters.
PGBIN=${PGBIN:-/Applications/Postgres.app/Contents/Versions/18/bin}
cmd=$1; D=$2
[ -n "$D" ] || { echo "usage: preview_db.sh up|down|url DIR"; exit 1; }
url() { echo "postgresql://postgres@/jobmatch?host=$D"; }
case "$cmd" in
  up)
    mkdir -p "$D"
    if [ ! -f "$D/db/PG_VERSION" ]; then
      "$PGBIN/initdb" -D "$D/db" -U postgres -A trust -E UTF8 --locale=C >"$D/init.log" 2>&1 || { cat "$D/init.log" >&2; exit 1; }
    fi
    if ! "$PGBIN/pg_ctl" -D "$D/db" status >/dev/null 2>&1; then
      "$PGBIN/pg_ctl" -D "$D/db" -w -l "$D/pg.log" -o "-k $D -c listen_addresses='' -c max_connections=60 -c fsync=off -c shared_buffers=256MB" start >/dev/null \
        || { tail -20 "$D/pg.log" >&2; exit 1; }
    fi
    "$PGBIN/psql" -X -q -h "$D" -U postgres -d postgres -tAc "SELECT 1 FROM pg_database WHERE datname='jobmatch'" | grep -q 1 \
      || "$PGBIN/createdb" -h "$D" -U postgres jobmatch || exit 1
    url ;;
  down) "$PGBIN/pg_ctl" -D "$D/db" -m fast stop >/dev/null 2>&1; true ;;
  url) url ;;
  *) echo "usage: preview_db.sh up|down|url DIR"; exit 1 ;;
esac
