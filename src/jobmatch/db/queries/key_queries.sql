-- The SQL that is easy to get wrong. Each statement was executed against db/schema.sql.
-- Placeholders are psycopg named style.

-- 1. UPSERT ONE POSTING.
-- Do not put "WHERE content_hash differs" on the DO UPDATE: unchanged rows would then keep an old
-- last_seen_at and get expired. Update always; report whether content changed.
-- name: upsert_posting
WITH prev AS (
    SELECT content_hash FROM postings
    WHERE source_id = %(source_id)s AND external_id = %(external_id)s
)
INSERT INTO postings (source_id, external_id, url, apply_url, title, company, company_norm,
                      location_raw, description, posted_at, content_hash)
VALUES (%(source_id)s, %(external_id)s, %(url)s, %(apply_url)s, %(title)s, %(company)s,
        %(company_norm)s, %(location_raw)s, %(description)s, %(posted_at)s, %(content_hash)s)
ON CONFLICT (source_id, external_id) DO UPDATE SET
    url = EXCLUDED.url, apply_url = EXCLUDED.apply_url, title = EXCLUDED.title,
    company = EXCLUDED.company, company_norm = EXCLUDED.company_norm,
    location_raw = EXCLUDED.location_raw, description = EXCLUDED.description,
    posted_at = COALESCE(EXCLUDED.posted_at, postings.posted_at),
    content_hash = EXCLUDED.content_hash,
    last_seen_at = now(), missing_runs = 0, status = 'active'
RETURNING id,
    (SELECT count(*) = 0 FROM prev) AS is_new,
    COALESCE((SELECT content_hash FROM prev) <> %(content_hash)s, false) AS is_changed;

-- 2. EXPIRE. Run only after a run with status 'success' AND fetched >= 50 percent of the previous
-- successful run. Otherwise set expiry_skipped = true and do nothing.
-- name: mark_missing
UPDATE postings SET
    missing_runs = missing_runs + 1,
    status = CASE WHEN missing_runs + 1 >= 2 THEN 'expired' ELSE status END
WHERE source_id = %(source_id)s AND status = 'active' AND last_seen_at < %(run_started_at)s
RETURNING id, status;

-- 3. CLAIM WORK. Also reclaims jobs whose worker died (locked for more than 15 minutes).
-- name: claim_jobs
UPDATE jobs SET status = 'running', locked_at = now(), locked_by = %(worker)s, attempts = attempts + 1
WHERE id IN (
    SELECT id FROM jobs
    WHERE kind = %(kind)s
      AND ((status = 'queued' AND run_after <= now())
           OR (status = 'running' AND locked_at < now() - interval '15 minutes'))
    ORDER BY run_after
    FOR UPDATE SKIP LOCKED
    LIMIT %(n)s
)
RETURNING id, payload, attempts;

-- 4. KEYWORD RETRIEVAL. Terms are joined with OR. websearch_to_tsquery joins with AND and returns
-- nothing for a profile-length query.
-- name: fts_search
WITH tq AS MATERIALIZED (
    SELECT string_agg(quote_literal(lexeme), ' | ')::tsquery AS q
    FROM unnest(to_tsvector('english', norm_tech(%(query)s)))
)
SELECT p.id, ts_rank_cd(p.fts, tq.q) AS score
FROM postings p, tq
WHERE p.status = 'active' AND p.canonical_id IS NULL AND p.fts @@ tq.q
ORDER BY score DESC, p.id
LIMIT %(n)s;

-- 5. VECTOR RETRIEVAL with filters. The cast and "model_id = 1" must match the partial index.
-- Inline the model id as a literal from config: a bound parameter can stop the planner from
-- proving the partial-index predicate once it switches to a generic plan.
-- Before it, in the same transaction:
--   SET LOCAL hnsw.ef_search = 100;
--   SET LOCAL hnsw.iterative_scan = strict_order;   -- default in pgvector 1.0, off in 0.8
-- name: vector_search
SELECT p.id, 1 - (e.embedding::halfvec(384) <=> %(qvec)s::halfvec(384)) AS score
FROM posting_embeddings e
JOIN postings p ON p.id = e.posting_id
WHERE e.model_id = 1 AND p.status = 'active' AND p.canonical_id IS NULL
  AND (%(remote_types)s::text[] IS NULL OR p.remote_type = ANY(%(remote_types)s::text[])
       OR (p.remote_type IS NULL AND %(include_unknown)s))
ORDER BY e.embedding::halfvec(384) <=> %(qvec)s::halfvec(384)
LIMIT %(n)s;
