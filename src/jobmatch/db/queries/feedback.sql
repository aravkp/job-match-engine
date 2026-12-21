-- SQL statements for user feedback events and profile embedding shifts.
-- Placeholders are psycopg named style.

-- name: posting_exists
SELECT id
FROM postings
WHERE id = %(posting_id)s;

-- name: user_search_exists
SELECT id
FROM search_logs
WHERE id = %(search_id)s
  AND user_id = %(user_id)s;

-- name: insert_feedback_event
INSERT INTO feedback_events (
    user_id,
    posting_id,
    search_id,
    kind,
    rank,
    created_at
)
VALUES (
    %(user_id)s,
    %(posting_id)s,
    %(search_id)s,
    %(kind)s,
    %(rank)s,
    COALESCE(%(created_at)s::timestamptz, now())
)
RETURNING id, created_at;

-- name: list_user_feedback_events
SELECT posting_id, kind
FROM feedback_events
WHERE user_id = %(user_id)s
ORDER BY created_at ASC, id ASC;

-- name: list_user_feedback_events_for_postings
SELECT posting_id, kind
FROM feedback_events
WHERE user_id = %(user_id)s
  AND posting_id = ANY(%(posting_ids)s::bigint[])
ORDER BY created_at ASC, id ASC;

-- name: get_profile_with_embeddings
SELECT
    data,
    model_id,
    base_embedding::real[],
    adjusted_embedding::real[]
FROM profiles
WHERE user_id = %(user_id)s;

-- name: update_profile_embeddings
UPDATE profiles
SET model_id = %(model_id)s,
    base_embedding = %(base_embedding)s::halfvec,
    adjusted_embedding = %(adjusted_embedding)s::halfvec
WHERE user_id = %(user_id)s;

-- name: get_posting_embeddings_for_ids
SELECT posting_id, embedding::real[]
FROM posting_embeddings
WHERE model_id = %(model_id)s
  AND posting_id = ANY(%(posting_ids)s::bigint[]);
