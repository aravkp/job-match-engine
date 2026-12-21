-- SQL queries for agent tools, opt-in, conversation history, and user memory.

-- name: get_agent_posting_texts
SELECT p.id, left(p.description, %(chars)s)
FROM postings p
WHERE p.id = ANY(%(posting_ids)s::bigint[])
  AND p.status = 'active'
  AND p.canonical_id IS NULL;

-- name: get_user_preferences
SELECT preferences FROM user_memory WHERE user_id = %(user_id)s;

-- name: get_user_memory_with_time
SELECT preferences, updated_at FROM user_memory WHERE user_id = %(user_id)s;

-- name: upsert_user_preferences
INSERT INTO user_memory (user_id, preferences, updated_at)
VALUES (%(user_id)s, %(preferences)s, now())
ON CONFLICT (user_id) DO UPDATE SET preferences = EXCLUDED.preferences, updated_at = now()
RETURNING preferences;

-- name: enable_user_agent
UPDATE users
SET agent_enabled = true
WHERE id = %(user_id)s
RETURNING agent_enabled;

-- name: create_conversation
INSERT INTO conversations (user_id)
VALUES (%(user_id)s)
RETURNING id, created_at;

-- name: conversation_owned_by_user
SELECT 1
FROM conversations
WHERE id = %(conversation_id)s AND user_id = %(user_id)s;

-- name: get_latest_conversation_id
SELECT id
FROM conversations
WHERE user_id = %(user_id)s
ORDER BY created_at DESC, id DESC
LIMIT 1;

-- name: count_user_turns_since
SELECT COUNT(*)
FROM messages m
JOIN conversations c ON c.id = m.conversation_id
WHERE c.user_id = %(user_id)s
  AND m.role = 'user'
  AND m.created_at >= %(since)s::timestamptz
  AND (%(upper_now)s::timestamptz IS NULL OR m.created_at <= %(upper_now)s::timestamptz);

-- name: get_next_turn_number
SELECT COALESCE(MAX(turn), 0) + 1
FROM messages
WHERE conversation_id = %(conversation_id)s;

-- name: insert_message
INSERT INTO messages (conversation_id, turn, role, content, created_at)
VALUES (
    %(conversation_id)s,
    %(turn)s,
    %(role)s,
    %(content)s::jsonb,
    COALESCE(%(now)s::timestamptz, now())
)
RETURNING id, created_at;

-- name: get_recent_conversation_messages
WITH recent_turns AS (
    SELECT DISTINCT turn
    FROM messages
    WHERE conversation_id = %(conversation_id)s
      AND role IN ('user', 'assistant')
    ORDER BY turn DESC
    LIMIT %(history_turns)s
)
SELECT m.id, m.conversation_id, m.turn, m.role, m.content, m.created_at
FROM messages m
JOIN recent_turns rt ON rt.turn = m.turn
WHERE m.conversation_id = %(conversation_id)s
  AND m.role IN ('user', 'assistant')
ORDER BY m.turn ASC, m.id ASC;

-- name: get_recent_user_messages
WITH recent_turns AS (
    SELECT m.conversation_id, m.turn, MAX(m.created_at) AS last_at
    FROM messages m
    JOIN conversations c ON c.id = m.conversation_id
    WHERE c.user_id = %(user_id)s
      AND m.role IN ('user', 'assistant')
    GROUP BY m.conversation_id, m.turn
    ORDER BY last_at DESC, m.turn DESC
    LIMIT %(history_turns)s
)
SELECT m.id, m.conversation_id, m.turn, m.role, m.content, m.created_at
FROM messages m
JOIN recent_turns rt ON rt.conversation_id = m.conversation_id AND rt.turn = m.turn
WHERE m.role IN ('user', 'assistant')
ORDER BY rt.last_at ASC, m.turn ASC, m.id ASC;

-- name: get_conversation_assistant_contents
SELECT content
FROM messages
WHERE conversation_id = %(conversation_id)s
  AND role = 'assistant'
ORDER BY turn ASC, id ASC;

-- name: delete_user_memory
DELETE FROM user_memory
WHERE user_id = %(user_id)s;

-- name: delete_user_conversations
DELETE FROM conversations
WHERE user_id = %(user_id)s;
