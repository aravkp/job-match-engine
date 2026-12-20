-- SQL statements for the Postgres work queue and daily ingest scheduler.
-- Placeholders are psycopg named style.

-- name: enqueue_job
INSERT INTO jobs (kind, dedupe_key, payload, run_after)
VALUES (%(kind)s, %(dedupe_key)s, %(payload)s::jsonb, COALESCE(%(run_after)s::timestamptz, now()))
ON CONFLICT (kind, dedupe_key) WHERE status IN ('queued', 'running') DO NOTHING
RETURNING id;

-- name: dead_letter_stale_jobs
UPDATE jobs
SET status = 'dead',
    locked_at = NULL,
    locked_by = NULL,
    last_error = COALESCE(last_error, 'Lock timeout exceeded max attempts')
WHERE id IN (
    SELECT id FROM jobs
    WHERE kind = %(kind)s
      AND status = 'running'
      AND attempts >= %(max_attempts)s
      AND locked_at < now() - make_interval(secs => %(lock_timeout_seconds)s)
    FOR UPDATE SKIP LOCKED
)
RETURNING id;

-- name: dead_letter_stale_jobs_at
UPDATE jobs
SET status = 'dead',
    locked_at = NULL,
    locked_by = NULL,
    last_error = COALESCE(last_error, 'Lock timeout exceeded max attempts')
WHERE id IN (
    SELECT id FROM jobs
    WHERE kind = %(kind)s
      AND status = 'running'
      AND attempts >= %(max_attempts)s
      AND locked_at < %(now)s::timestamptz - make_interval(secs => %(lock_timeout_seconds)s)
    FOR UPDATE SKIP LOCKED
)
RETURNING id;

-- name: claim_jobs_at
UPDATE jobs
SET status = 'running',
    locked_at = %(now)s::timestamptz,
    locked_by = %(worker)s,
    attempts = attempts + 1
WHERE id IN (
    SELECT id FROM jobs
    WHERE kind = %(kind)s
      AND attempts < %(max_attempts)s
      AND ((status = 'queued' AND run_after <= %(now)s::timestamptz)
           OR (status = 'running'
               AND locked_at < %(now)s::timestamptz - make_interval(secs => %(lock_timeout_seconds)s)))
    ORDER BY run_after, id
    FOR UPDATE SKIP LOCKED
    LIMIT %(n)s
)
RETURNING id, payload, attempts;

-- name: has_job_lock
SELECT 1
FROM jobs
WHERE id = %(job_id)s
  AND status = 'running'
  AND locked_by = %(worker)s;

-- name: complete_job
UPDATE jobs
SET status = 'done',
    locked_at = NULL,
    locked_by = NULL,
    last_error = NULL
WHERE id = %(job_id)s
  AND status = 'running'
  AND (%(worker)s::text IS NULL OR locked_by = %(worker)s)
RETURNING id;

-- name: lock_running_job_for_failure
SELECT attempts, now()
FROM jobs
WHERE id = %(job_id)s
  AND status = 'running'
  AND (%(worker)s::text IS NULL OR locked_by = %(worker)s)
FOR UPDATE;

-- name: retry_job
UPDATE jobs
SET status = 'queued',
    run_after = %(run_after)s::timestamptz,
    locked_at = NULL,
    locked_by = NULL,
    last_error = %(last_error)s
WHERE id = %(job_id)s
  AND status = 'running'
  AND (%(worker)s::text IS NULL OR locked_by = %(worker)s)
RETURNING id, status, attempts, run_after;

-- name: defer_job
UPDATE jobs
SET status = 'queued',
    run_after = %(run_after)s::timestamptz,
    locked_at = NULL,
    locked_by = NULL,
    attempts = GREATEST(attempts - 1, 0),
    last_error = %(last_error)s
WHERE id = %(job_id)s
  AND status = 'running'
  AND (%(worker)s::text IS NULL OR locked_by = %(worker)s)
RETURNING id, status, attempts, run_after;

-- name: dead_letter_job
UPDATE jobs
SET status = 'dead',
    locked_at = NULL,
    locked_by = NULL,
    last_error = %(last_error)s
WHERE id = %(job_id)s
  AND status = 'running'
  AND (%(worker)s::text IS NULL OR locked_by = %(worker)s)
RETURNING id, status, attempts, run_after;

-- name: release_job
UPDATE jobs
SET status = 'queued',
    locked_at = NULL,
    locked_by = NULL,
    attempts = GREATEST(attempts - 1, 0)
WHERE id = %(job_id)s
  AND status = 'running'
  AND (%(worker)s::text IS NULL OR locked_by = %(worker)s)
RETURNING id;

-- name: release_worker_jobs
UPDATE jobs
SET status = 'queued',
    locked_at = NULL,
    locked_by = NULL,
    attempts = GREATEST(attempts - 1, 0)
WHERE status = 'running'
  AND locked_by = %(worker)s
  AND NOT (id = ANY(%(exclude_ids)s::bigint[]))
RETURNING id;

-- name: get_job
SELECT id, kind, dedupe_key, payload, status, attempts, run_after, locked_at, locked_by, last_error, created_at
FROM jobs
WHERE id = %(job_id)s;

-- name: get_last_successful_source_run
SELECT max(started_at)
FROM source_runs
WHERE status = 'success';

-- name: get_last_source_run_attempt
SELECT max(started_at)
FROM source_runs;

-- name: try_advisory_lock
SELECT pg_try_advisory_lock(%(key)s::bigint);

-- name: advisory_unlock
SELECT pg_advisory_unlock(%(key)s::bigint);
