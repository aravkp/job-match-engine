-- SQL statements for search retrieval, term DF lookup, and result hydration.
-- Placeholders are psycopg named style.

-- name: extract_query_lexemes
SELECT lexeme
FROM unnest(to_tsvector('english'::regconfig, norm_tech(%(query)s)))
ORDER BY positions[1] ASC, lexeme ASC;

-- name: count_active_canonical_postings
SELECT count(*)
FROM postings
WHERE status = 'active' AND canonical_id IS NULL;

-- name: get_lexeme_dfs
SELECT lexeme, ndoc
FROM lexeme_df
WHERE lexeme = ANY(%(lexemes)s::text[]);

-- name: get_postings_by_ids
SELECT
    p.id,
    p.title,
    p.company,
    p.location_raw,
    p.url,
    p.apply_url,
    p.remote_type,
    p.countries,
    p.cities,
    p.eligible_countries,
    p.seniority,
    p.min_years,
    p.salary_min_inr,
    p.salary_max_inr,
    p.skills,
    p.posted_at
FROM postings p
WHERE p.id = ANY(%(posting_ids)s::bigint[])
  AND p.status = 'active'
  AND p.canonical_id IS NULL;

-- name: get_rerank_texts_by_ids
SELECT
    p.id,
    p.title,
    p.company,
    p.location_raw,
    p.skills,
    p.description
FROM postings p
WHERE p.id = ANY(%(posting_ids)s::bigint[])
  AND p.status = 'active'
  AND p.canonical_id IS NULL;
