-- SQL statements for source_runs lifecycle, job enqueueing, and configurable expiry.
-- Placeholders are psycopg named style.

-- name: ensure_source
INSERT INTO sources (kind, board_token, display_name, enabled)
VALUES (%(kind)s, %(board_token)s, %(display_name)s, %(enabled)s)
ON CONFLICT (kind, board_token) DO UPDATE SET
    display_name = EXCLUDED.display_name,
    enabled = EXCLUDED.enabled
RETURNING id;

-- name: open_source_run
INSERT INTO source_runs (source_id, started_at, status)
VALUES (%(source_id)s, COALESCE(%(started_at)s::timestamptz, now()), 'running')
RETURNING id, source_id, started_at, finished_at, status, fetched, inserted, changed, expired, expiry_skipped, error;

-- name: finish_source_run
UPDATE source_runs
SET finished_at = COALESCE(%(finished_at)s::timestamptz, now()),
    status = %(status)s,
    fetched = %(fetched)s,
    inserted = %(inserted)s,
    changed = %(changed)s,
    expired = %(expired)s,
    expiry_skipped = %(expiry_skipped)s,
    error = %(error)s
WHERE id = %(run_id)s
RETURNING id, source_id, started_at, finished_at, status, fetched, inserted, changed, expired, expiry_skipped, error;

-- name: get_previous_successful_run
SELECT id, fetched, started_at
FROM source_runs
WHERE source_id = %(source_id)s
  AND status = 'success'
  AND expiry_skipped = false
  AND id <> %(current_run_id)s
ORDER BY started_at DESC, id DESC
LIMIT 1;

-- name: record_run_expiry
UPDATE source_runs
SET expired = %(expired)s,
    expiry_skipped = %(expiry_skipped)s
WHERE id = %(run_id)s;

-- name: mark_missing_with_threshold
UPDATE postings SET
    missing_runs = missing_runs + 1,
    status = CASE WHEN missing_runs + 1 >= %(expire_after_missing_runs)s THEN 'expired' ELSE status END
WHERE source_id = %(source_id)s AND status = 'active' AND last_seen_at < %(run_started_at)s
RETURNING id, status;

-- Real sources only: made-up preview data has fixed dates.
-- name: expire_old_postings
UPDATE postings p
SET status = 'expired'
FROM sources s
WHERE s.id = p.source_id
  AND s.kind <> 'synthetic'
  AND p.status = 'active'
  AND (p.posted_at IS NULL OR p.posted_at < %(cutoff)s)
RETURNING p.id;

-- name: enqueue_posting_job
INSERT INTO jobs (kind, dedupe_key, payload)
VALUES (%(kind)s, %(dedupe_key)s, %(payload)s::jsonb)
ON CONFLICT (kind, dedupe_key) WHERE status IN ('queued', 'running') DO NOTHING
RETURNING id;

-- name: count_active_postings
SELECT count(*)
FROM postings
WHERE source_id = %(source_id)s AND status = 'active';

-- Read before the upsert: the upsert itself flips status back to 'active' and cannot say what was there before.
-- name: get_posting_ingest_state
SELECT p.id, p.status, pe.fields AS source_fields
FROM postings p
LEFT JOIN posting_extractions pe
    ON pe.posting_id = p.id
   AND pe.extractor = %(extractor)s
   AND pe.content_hash = p.content_hash
WHERE p.source_id = %(source_id)s AND p.external_id = %(external_id)s;
