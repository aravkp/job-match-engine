-- SQL statements for API users, authentication, search logging, job views, and admin runs.
-- Placeholders are psycopg named style.

-- name: create_user
INSERT INTO users (key_hash, consent_version, consent_at, is_adult)
VALUES (
    %(key_hash)s,
    %(consent_version)s,
    COALESCE(%(consent_at)s::timestamptz, now()),
    %(is_adult)s
)
RETURNING id, consent_version, consent_at, is_adult, agent_enabled;

-- name: get_user_by_key_hash
SELECT id, is_adult, agent_enabled, consent_version, consent_at, created_at, last_active_at
FROM users
WHERE key_hash = %(key_hash)s;

-- name: touch_user_last_active
UPDATE users
SET last_active_at = COALESCE(%(now)s::timestamptz, now())
WHERE id = %(user_id)s;

-- name: get_user_profile
SELECT data
FROM profiles
WHERE user_id = %(user_id)s;

-- name: insert_search_log
INSERT INTO search_logs (
    user_id,
    surface,
    query_text,
    filters,
    system_version,
    result_ids,
    stage_ms,
    degraded
)
VALUES (
    %(user_id)s,
    %(surface)s,
    %(query_text)s,
    %(filters)s::jsonb,
    %(system_version)s,
    %(result_ids)s::bigint[],
    %(stage_ms)s::jsonb,
    %(degraded)s::text[]
)
RETURNING id;

-- name: get_job_detail
SELECT
    p.id,
    p.title,
    p.company,
    p.location_raw,
    p.url,
    p.apply_url,
    s.kind,
    s.display_name,
    p.status,
    p.canonical_id,
    p.posted_at,
    p.first_seen_at,
    p.last_seen_at,
    p.description,
    p.title_norm,
    p.role_family,
    p.seniority,
    p.min_years,
    p.remote_type,
    p.countries,
    p.cities,
    p.eligible_countries,
    p.salary_min_inr,
    p.salary_max_inr,
    p.visa_sponsorship,
    p.skills
FROM postings p
JOIN sources s ON s.id = p.source_id
WHERE p.id = %(posting_id)s;

-- name: get_jobs_by_ids_for_compare
SELECT
    p.id,
    p.title,
    p.company,
    p.location_raw,
    p.url,
    p.apply_url,
    s.kind,
    s.display_name,
    p.status,
    p.canonical_id,
    p.posted_at,
    p.first_seen_at,
    p.last_seen_at,
    p.description,
    p.title_norm,
    p.role_family,
    p.seniority,
    p.min_years,
    p.remote_type,
    p.countries,
    p.cities,
    p.eligible_countries,
    p.salary_min_inr,
    p.salary_max_inr,
    p.visa_sponsorship,
    p.skills
FROM postings p
JOIN sources s ON s.id = p.source_id
WHERE p.id = ANY(%(posting_ids)s::bigint[]);

-- name: get_latest_successful_ingest_at
SELECT max(COALESCE(finished_at, started_at))
FROM source_runs
WHERE status = 'success';

-- name: list_admin_source_runs
SELECT
    sr.id,
    sr.source_id,
    s.kind,
    s.board_token,
    s.display_name,
    sr.started_at,
    sr.finished_at,
    sr.status,
    sr.fetched,
    sr.inserted,
    sr.changed,
    sr.expired,
    sr.expiry_skipped,
    sr.error
FROM source_runs sr
JOIN sources s ON s.id = sr.source_id
WHERE (%(source_id)s::integer IS NULL OR sr.source_id = %(source_id)s::integer)
ORDER BY sr.started_at DESC, sr.id DESC
LIMIT %(limit)s;
