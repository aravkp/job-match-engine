# Restore drill

An untested backup is not a backup. This drill restores the newest nightly backup into a throwaway database and checks it against the live one. It touches nothing that is running. Do it once before launch (PRD Phase 8), then after any change to `scripts/nightly_backup.sh`, the Postgres image or the bucket, and every three months.

Plan 30 to 60 minutes. Most of that is waiting.

## Before you start

- **Where:** on your laptop, since the private key must not be on the VM. The throwaway container needs about as much memory as the dump is large.
- **What you need:**
  - `BACKUP_ENCRYPTION_KEY`, from your password manager. It unlocks the private key and is never on the VM.
  - The private key file, as `BACKUP_PRIVATE_KEY_FILE`. A locked copy is in the bucket at `key/backup-key.pem`.
  - Your own AWS sign-in, to read the bucket. The VM can only add to it.
  - `pg_restore` 17 and the `aws` CLI.
  - Docker for the throwaway Postgres.
  - If the key is not in your password manager, stop here: that is the finding.
- **When:** not between 01:17 and 02:30 UTC (ingest, then backup), so the live database does not change while you compare.

## Steps and what to time

Keep a stopwatch running from step 1 and write down the time at the end of each step.

| Step | Time it |
|---|---|
| 1. Take a fresh backup | yes (T1) |
| 2. Start a throwaway Postgres | no |
| 3. Download, verify, decrypt and restore | yes (T2): the restore time |
| 4. Compare counts | no |
| 5. Run the app against the copy | yes (T3): until `/readyz` is 200 |

1. **Take a fresh backup** so the copy can be compared with the live database row for row. As root on the VM:
   ```sh
   sudo -i
   cd /home/ubuntu/job-match-engine
   systemctl start jobmatch-backup.service && journalctl -u jobmatch-backup.service -n 5
   ```
   Also note the time of the last *nightly* backup in the bucket (`aws s3 ls "$BACKUP_STORAGE_URI/"`). The gap between it and now is how much data a real failure would lose (the recovery point).

2. **Start a throwaway Postgres** with the same image as production:
   ```sh
   docker run -d --name jm-restore-drill -e POSTGRES_PASSWORD=drill -p 127.0.0.1:55432:5432 pgvector/pgvector:1.0.0-pg17
   until pg_isready -h 127.0.0.1 -p 55432 -U postgres; do sleep 1; done
   psql "postgresql://postgres:drill@127.0.0.1:55432/postgres" -c "CREATE DATABASE jobmatch;"
   export DRILL_URL="postgresql://postgres:drill@127.0.0.1:55432/jobmatch"
   ```

3. **Restore the newest backup.** `scripts/restore.sh` picks the newest backup under `BACKUP_STORAGE_URI` (`s3://<bucket>/nightly`, or a folder you downloaded it to), checks its SHA-256 sidecar, decrypts it in a private temporary folder and runs `pg_restore --exit-on-error`:
   ```sh
   time TARGET_DATABASE_URL="$DRILL_URL" ./scripts/restore.sh
   ```
   It must end with `Restored backup from s3://...`. Never set `ALLOW_MISSING_SHA256=1` in a drill: a missing sidecar is a finding.

4. **Compare the copy with the live database.** Save this as `/tmp/counts.sql`:
   ```sql
   SELECT format('SELECT %L AS table_name, count(*) FROM public.%I', tablename, tablename)
   FROM pg_tables WHERE schemaname = 'public' ORDER BY tablename \gexec
   SELECT 'fts_python', count(*) FROM postings WHERE fts @@ to_tsquery('english', 'python');
   SELECT 'alembic', version_num FROM alembic_version;
   SELECT 'hnsw_indexes', count(*) FROM pg_indexes WHERE indexdef ILIKE '%USING hnsw%';
   ```
   Then:
   ```sh
   psql "$DATABASE_URL" -At -F ' ' -f /tmp/counts.sql > /tmp/live.txt
   psql "$DRILL_URL"    -At -F ' ' -f /tmp/counts.sql > /tmp/drill.txt
   diff /tmp/live.txt /tmp/drill.txt && echo "counts match"
   ```

5. **Run the app against the copy** to prove it can serve, not only that rows exist. The API must not bind the live port, and it must not run the worker (no ingest into the copy):
   ```sh
   docker compose run -T --rm --no-deps --name jm-restore-api -e DATABASE_URL="$DRILL_URL" --network host api \
     uvicorn jobmatch.api.main:app --host 127.0.0.1 --port 8099 &
   until curl -fsS http://127.0.0.1:8099/readyz; do sleep 2; done
   # A throwaway account in the copy only:
   KEY=$(curl -fsS -X POST http://127.0.0.1:8099/v1/users -H "Content-Type: application/json" \
     -d '{"is_adult": true, "consent_version": "restore-drill"}' | python3 -c 'import json,sys; print(json.load(sys.stdin)["api_key"])')
   curl -fsS -X POST http://127.0.0.1:8099/v1/search -H "Authorization: Bearer $KEY" \
     -H "Content-Type: application/json" -d '{"query": "python backend engineer"}' \
     | python3 -c 'import json,sys; r=json.load(sys.stdin); print(len(r["results"]), r["degraded"])'
   ```
   With `--network host` the container reaches the drill database on `127.0.0.1:55432` and listens on `127.0.0.1:8099`, away from the live API.
   On a laptop without the compose file, run `uv run uvicorn jobmatch.api.main:app --port 8099` with `DATABASE_URL="$DRILL_URL"` instead.

6. **Clean up.** `docker rm -f jm-restore-api`, then `docker rm -f jm-restore-drill` and `rm /tmp/live.txt /tmp/drill.txt`. The copy holds user data, so do not keep it.

## What success looks like

- `restore.sh` exits 0, with the SHA-256 checked.
- `diff` prints nothing. Every table has the same row count, the full-text count matches, `alembic_version` is the same, and the HNSW index exists. The drill account from step 5 is made after the comparison, so it does not show in the diff.
- `/readyz` on the copy returns 200. A search returns results with `degraded` empty. `rerank_unavailable` or `embedding_unavailable` means the drill host has no model files, not that the backup is bad.
- **Restore time** (T2) plus time to serve (T3) is under 30 minutes. That is the recovery time if the VM is lost; add the time to provision a new VM (docs/DEPLOY.md).
- **Recovery point:** the last nightly backup is under 26 hours old.

## Record it

Write the date, backup object name, dump size, T1, T2, T3, the recovery point and pass or fail in `bench/results/restore-<YYYY-MM-DD>.md`. No row counts of user tables, keys or hostnames go in the file: the repo is public. A real number in the README must link to that file (`scripts/check_readme.py` checks this).

If anything failed, add it to `docs/WHAT_BROKE.md` (symptom, cause, fix, how it is now prevented) and run the drill again after the fix.

| Failure | Likely cause |
|---|---|
| `SHA-256 mismatch` | A partial upload, or the wrong sidecar |
| `bad decrypt` | Wrong `BACKUP_ENCRYPTION_KEY`, or a private key that does not match the certificate on the VM |
| `pg_restore: error: unsupported version` | `pg_dump` on the VM is newer than the drill's `pg_restore`; use client 17 on both |
| `extension "vector" is not available` | The drill image is not `pgvector/pgvector` |
| Counts differ | The nightly ingest ran during the drill; take a fresh backup and compare again |
