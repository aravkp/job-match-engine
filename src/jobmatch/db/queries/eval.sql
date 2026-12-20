-- SQL statements for eval corpus snapshot export and isolated snapshot loading.
-- Placeholders are psycopg named style.

-- name: export_snapshot_postings
SELECT
    p.id,
    s.kind AS source_kind,
    s.board_token,
    s.display_name AS source_display_name,
    p.external_id,
    p.url,
    p.apply_url,
    p.title,
    p.company,
    p.company_norm,
    p.location_raw,
    p.description,
    p.posted_at,
    p.first_seen_at,
    p.last_seen_at,
    p.content_hash,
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
    p.skills,
    pe.model_id,
    pe.content_hash AS embedding_content_hash,
    pe.embedding::real[] AS embedding
FROM postings p
JOIN sources s ON s.id = p.source_id
LEFT JOIN posting_embeddings pe
    ON pe.posting_id = p.id AND pe.model_id = %(model_id)s
WHERE p.status = 'active'
  AND p.canonical_id IS NULL
ORDER BY p.id ASC;

-- name: list_snapshot_embedding_models
SELECT id, name, dims, file_sha256, doc_template
FROM embedding_models
WHERE id = ANY(%(model_ids)s::smallint[])
ORDER BY id ASC;

-- name: insert_snapshot_embedding_model
INSERT INTO embedding_models (id, name, dims, file_sha256, doc_template)
VALUES (%(id)s, %(name)s, %(dims)s, %(file_sha256)s, %(doc_template)s)
ON CONFLICT (id) DO NOTHING;

-- name: insert_snapshot_source
INSERT INTO sources (kind, board_token, display_name, enabled)
VALUES (%(kind)s, %(board_token)s, %(display_name)s, false)
ON CONFLICT (kind, board_token) DO UPDATE SET
    display_name = EXCLUDED.display_name
RETURNING id;

-- name: insert_snapshot_posting
INSERT INTO postings (
    id, source_id, external_id, url, apply_url, title, company, company_norm,
    location_raw, description, posted_at, first_seen_at, last_seen_at,
    content_hash, status, missing_runs, canonical_id,
    title_norm, role_family, seniority, min_years, remote_type,
    countries, cities, eligible_countries, salary_min_inr, salary_max_inr,
    visa_sponsorship, skills
)
OVERRIDING SYSTEM VALUE
VALUES (
    %(id)s, %(source_id)s, %(external_id)s, %(url)s, %(apply_url)s, %(title)s, %(company)s, %(company_norm)s,
    %(location_raw)s, %(description)s, %(posted_at)s, %(first_seen_at)s, %(last_seen_at)s,
    %(content_hash)s, 'active', 0, NULL,
    %(title_norm)s, %(role_family)s, %(seniority)s, %(min_years)s, %(remote_type)s,
    %(countries)s, %(cities)s, %(eligible_countries)s, %(salary_min_inr)s, %(salary_max_inr)s,
    %(visa_sponsorship)s, %(skills)s
);

-- name: sync_postings_id_seq
SELECT setval(
    pg_get_serial_sequence('postings', 'id'),
    COALESCE((SELECT max(id) FROM postings), 1),
    EXISTS (SELECT 1 FROM postings)
);

-- name: insert_snapshot_posting_embedding
INSERT INTO posting_embeddings (posting_id, model_id, content_hash, embedding)
VALUES (%(posting_id)s, %(model_id)s, %(content_hash)s, %(embedding)s::halfvec);
