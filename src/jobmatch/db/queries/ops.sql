-- Operator metrics and the status page. Only counts, times and fixed labels: no query text or profile values.

-- name: ops_ingest_sources
SELECT
    s.kind,
    s.board_token,
    s.enabled,
    max(r.finished_at) FILTER (WHERE r.status = 'success') AS last_success_at,
    (array_agg(r.status ORDER BY r.started_at DESC) FILTER (WHERE r.id IS NOT NULL))[1] AS last_status,
    count(r.id) FILTER (WHERE r.status = 'success') AS runs_success,
    count(r.id) FILTER (WHERE r.status = 'partial') AS runs_partial,
    count(r.id) FILTER (WHERE r.status = 'failed') AS runs_failed,
    count(r.id) FILTER (WHERE r.status = 'running') AS runs_running
FROM sources s
LEFT JOIN source_runs r ON r.source_id = s.id
GROUP BY s.id, s.kind, s.board_token, s.enabled
ORDER BY s.kind, s.board_token;

-- name: ops_search_stage_latency
SELECT
    stage.key,
    count(*) AS samples,
    percentile_cont(0.5) WITHIN GROUP (ORDER BY stage.value::float8) AS p50,
    percentile_cont(0.95) WITHIN GROUP (ORDER BY stage.value::float8) AS p95
FROM search_logs s
CROSS JOIN LATERAL jsonb_each_text(s.stage_ms) AS stage(key, value)
WHERE s.created_at >= %(since)s
  AND stage.value ~ '^[0-9]+(\.[0-9]+)?$'
GROUP BY stage.key
ORDER BY stage.key;

-- name: ops_llm_today
SELECT
    purpose,
    status,
    count(*) AS calls,
    COALESCE(sum(input_tokens), 0) AS input_tokens,
    COALESCE(sum(output_tokens), 0) AS output_tokens,
    COALESCE(sum(thought_tokens), 0) AS thought_tokens
FROM llm_calls
WHERE created_at >= %(day_start)s
GROUP BY purpose, status
ORDER BY purpose, status;
