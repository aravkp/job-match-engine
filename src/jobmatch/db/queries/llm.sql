-- SQL statements for LLM quota accounting, cache, and call logs.
-- Placeholders are psycopg named style.

-- name: acquire_quota_lock
SELECT pg_advisory_xact_lock(%(lock_key)s::bigint);

-- name: get_quota_usage
SELECT
    COUNT(*) FILTER (WHERE created_at > %(minute_start)s::timestamptz) AS rpm_used,
    COALESCE(SUM(COALESCE(input_tokens, 0)) FILTER (WHERE created_at > %(minute_start)s::timestamptz), 0) AS tpm_used,
    MIN(created_at) FILTER (WHERE created_at > %(minute_start)s::timestamptz) AS oldest_minute_at,
    COUNT(*) FILTER (WHERE created_at >= %(day_start)s::timestamptz) AS rpd_used,
    COUNT(*) FILTER (WHERE created_at >= %(day_start)s::timestamptz AND purpose = %(purpose)s) AS purpose_rpd_used
FROM llm_calls
WHERE model = %(model)s
  AND status IN ('ok', 'invalid', 'error', 'reserved')
  AND created_at >= LEAST(%(minute_start)s::timestamptz, %(day_start)s::timestamptz)
  AND (%(upper_now)s::timestamptz IS NULL OR created_at <= %(upper_now)s::timestamptz);

-- name: get_minute_token_events
SELECT created_at, COALESCE(input_tokens, 0) AS input_tokens
FROM llm_calls
WHERE model = %(model)s
  AND status IN ('ok', 'invalid', 'error', 'reserved')
  AND created_at > %(minute_start)s::timestamptz
  AND (%(upper_now)s::timestamptz IS NULL OR created_at <= %(upper_now)s::timestamptz)
ORDER BY created_at ASC, id ASC;

-- name: reserve_llm_call
INSERT INTO llm_calls (request_id, purpose, model, status, input_tokens, created_at)
VALUES (
    %(request_id)s,
    %(purpose)s,
    %(model)s,
    'reserved',
    %(estimated_input_tokens)s,
    COALESCE(%(now)s::timestamptz, clock_timestamp())
)
RETURNING id, created_at;

-- name: finish_llm_call
UPDATE llm_calls
SET status = %(status)s,
    input_tokens = %(input_tokens)s,
    output_tokens = %(output_tokens)s,
    thought_tokens = %(thought_tokens)s,
    latency_ms = %(latency_ms)s,
    paid_equivalent_usd = %(paid_equivalent_usd)s
WHERE id = %(call_id)s
RETURNING id;

-- name: insert_llm_call
INSERT INTO llm_calls (
    request_id,
    purpose,
    model,
    status,
    input_tokens,
    output_tokens,
    thought_tokens,
    latency_ms,
    paid_equivalent_usd,
    created_at
)
VALUES (
    %(request_id)s,
    %(purpose)s,
    %(model)s,
    %(status)s,
    %(input_tokens)s,
    %(output_tokens)s,
    %(thought_tokens)s,
    %(latency_ms)s,
    %(paid_equivalent_usd)s,
    COALESCE(%(now)s::timestamptz, now())
)
RETURNING id, created_at;

-- name: get_llm_cache
SELECT response
FROM llm_cache
WHERE key = %(key)s;

-- name: put_llm_cache
INSERT INTO llm_cache (key, purpose, model, response, created_at)
VALUES (
    %(key)s,
    %(purpose)s,
    %(model)s,
    %(response)s::jsonb,
    COALESCE(%(now)s::timestamptz, now())
)
ON CONFLICT (key) DO UPDATE SET
    purpose = EXCLUDED.purpose,
    model = EXCLUDED.model,
    response = EXCLUDED.response,
    created_at = EXCLUDED.created_at
RETURNING key;
