-- Erasure, export and the inactivity purge (docs/PRIVACY.md). Every table tied to a user is reached from
-- users(id) by ON DELETE CASCADE, so deleting the users row deletes everything; tests/test_accounts.py checks
-- that list against the catalog.

-- name: upsert_user_profile
INSERT INTO profiles (user_id, data, model_id, base_embedding, adjusted_embedding, updated_at)
VALUES (%(user_id)s, %(data)s, NULL, NULL, NULL, COALESCE(%(now)s::timestamptz, now()))
ON CONFLICT (user_id) DO UPDATE
SET data = EXCLUDED.data,
    model_id = NULL,
    base_embedding = NULL,
    adjusted_embedding = NULL,
    updated_at = EXCLUDED.updated_at
RETURNING data, updated_at;

-- name: get_user_profile_with_time
SELECT data, updated_at
FROM profiles
WHERE user_id = %(user_id)s;

-- name: delete_user
DELETE FROM users
WHERE id = %(user_id)s
RETURNING id;

-- name: export_user
SELECT jsonb_build_object(
    'account', (SELECT to_jsonb(u) - 'key_hash' FROM users u WHERE u.id = %(user_id)s),
    'profile', (SELECT to_jsonb(p) - 'user_id' FROM profiles p WHERE p.user_id = %(user_id)s),
    'searches', COALESCE((
        SELECT jsonb_agg(to_jsonb(s) - 'user_id' ORDER BY s.created_at, s.id)
        FROM search_logs s WHERE s.user_id = %(user_id)s), '[]'::jsonb),
    'feedback', COALESCE((
        SELECT jsonb_agg(to_jsonb(f) - 'user_id' ORDER BY f.created_at, f.id)
        FROM feedback_events f WHERE f.user_id = %(user_id)s), '[]'::jsonb),
    'conversations', COALESCE((
        SELECT jsonb_agg(
            (to_jsonb(c) - 'user_id') || jsonb_build_object('messages', COALESCE((
                SELECT jsonb_agg(to_jsonb(m) - 'conversation_id' ORDER BY m.id)
                FROM messages m WHERE m.conversation_id = c.id), '[]'::jsonb))
            ORDER BY c.created_at, c.id)
        FROM conversations c WHERE c.user_id = %(user_id)s), '[]'::jsonb),
    'memory', (SELECT to_jsonb(um) - 'user_id' FROM user_memory um WHERE um.user_id = %(user_id)s)
);

-- name: purge_inactive_users
WITH doomed AS (
    SELECT id
    FROM users
    WHERE last_active_at < %(cutoff)s
    ORDER BY last_active_at
    LIMIT %(batch_size)s
    FOR UPDATE SKIP LOCKED
)
DELETE FROM users u
USING doomed d
WHERE u.id = d.id
RETURNING u.id;
