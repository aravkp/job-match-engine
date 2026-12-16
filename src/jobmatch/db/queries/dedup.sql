-- SQL statements for company-scoped posting deduplication and canonical updates.
-- Placeholders are psycopg named style.

-- name: list_active_dedup_companies
SELECT DISTINCT company_norm
FROM postings
WHERE status = 'active'
ORDER BY company_norm;

-- name: get_posting_company_norm
SELECT company_norm
FROM postings
WHERE id = %(posting_id)s
  AND status = 'active';

-- name: get_active_postings_for_company
SELECT id, company_norm, title, location_raw, url, description, first_seen_at, canonical_id, cities
FROM postings
WHERE status = 'active'
  AND company_norm = %(company_norm)s
ORDER BY first_seen_at ASC, id ASC;

-- name: get_embeddings_for_postings
SELECT posting_id, embedding::real[]
FROM posting_embeddings
WHERE model_id = %(model_id)s
  AND posting_id = ANY(%(posting_ids)s);

-- name: update_posting_canonical_id
UPDATE postings
SET canonical_id = %(canonical_id)s
WHERE id = %(posting_id)s
  AND canonical_id IS DISTINCT FROM %(canonical_id)s
RETURNING id;

-- name: update_posting_cities
UPDATE postings
SET cities = %(cities)s
WHERE id = %(posting_id)s
  AND cities IS DISTINCT FROM %(cities)s
RETURNING id;
