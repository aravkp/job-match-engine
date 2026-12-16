-- SQL statements for storing extraction provenance and updating posting filter columns.
-- Placeholders are psycopg named style.

-- name: upsert_posting_extraction
INSERT INTO posting_extractions (posting_id, content_hash, extractor, fields)
VALUES (%(posting_id)s, %(content_hash)s, %(extractor)s, %(fields)s::jsonb)
ON CONFLICT (posting_id, extractor, content_hash) DO UPDATE SET
    fields = EXCLUDED.fields,
    created_at = now()
RETURNING posting_id, extractor, content_hash, created_at;

-- name: get_posting_extraction
SELECT posting_id, content_hash, extractor, fields, created_at
FROM posting_extractions
WHERE posting_id = %(posting_id)s
  AND extractor = %(extractor)s
  AND content_hash = %(content_hash)s;

-- name: update_posting_filter_columns
UPDATE postings
SET title_norm = %(title_norm)s,
    role_family = %(role_family)s,
    seniority = %(seniority)s,
    min_years = %(min_years)s,
    remote_type = %(remote_type)s,
    countries = %(countries)s,
    cities = %(cities)s,
    eligible_countries = %(eligible_countries)s,
    salary_min_inr = %(salary_min_inr)s,
    salary_max_inr = %(salary_max_inr)s,
    visa_sponsorship = %(visa_sponsorship)s,
    skills = %(skills)s
WHERE id = %(posting_id)s
RETURNING id;
