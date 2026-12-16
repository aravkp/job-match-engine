-- SQL statements for post-ingest maintenance, extraction worker loading, and dev seeding.
-- Placeholders are psycopg named style.

-- name: count_all_postings
SELECT count(*)
FROM postings;

-- name: has_synthetic_source
SELECT EXISTS (
    SELECT 1
    FROM sources
    WHERE kind = 'synthetic'
);

-- name: delete_lexeme_df
DELETE FROM lexeme_df;

-- name: insert_lexeme_df
INSERT INTO lexeme_df (lexeme, ndoc)
SELECT word, ndoc
FROM ts_stat(
    'SELECT fts FROM postings WHERE status = ''active'' AND canonical_id IS NULL'
);

-- name: count_lexeme_df
SELECT count(*)
FROM lexeme_df;

-- name: delete_expired_posting_embeddings
DELETE FROM posting_embeddings pe
USING postings p
WHERE pe.posting_id = p.id
  AND p.status = 'expired'
  AND p.last_seen_at < COALESCE(%(now)s::timestamptz, now()) - make_interval(days => %(days)s)
RETURNING pe.posting_id;

-- name: get_posting_for_extraction
SELECT
    p.id,
    p.external_id,
    p.url,
    p.apply_url,
    p.title,
    p.company,
    p.company_norm,
    p.location_raw,
    p.description,
    p.posted_at,
    p.content_hash,
    p.remote_type,
    s.kind
FROM postings p
JOIN sources s ON s.id = p.source_id
WHERE p.id = %(posting_id)s;
