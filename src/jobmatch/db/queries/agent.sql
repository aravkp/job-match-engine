-- name: get_agent_posting_texts
SELECT p.id, left(p.description, %(chars)s)
FROM postings p
WHERE p.id = ANY(%(posting_ids)s::bigint[])
  AND p.status = 'active'
  AND p.canonical_id IS NULL;

-- name: get_user_preferences
SELECT preferences FROM user_memory WHERE user_id = %(user_id)s;

-- name: upsert_user_preferences
INSERT INTO user_memory (user_id, preferences, updated_at)
VALUES (%(user_id)s, %(preferences)s, now())
ON CONFLICT (user_id) DO UPDATE SET preferences = EXCLUDED.preferences, updated_at = now()
RETURNING preferences;
