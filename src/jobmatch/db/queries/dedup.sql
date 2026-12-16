-- SQL statements for company-scoped posting deduplication and canonical updates.
-- Placeholders are psycopg named style.

-- name: list_active_dedup_companies
SELECT DISTINCT company_norm
FROM postings
WHERE status = 'active'
ORDER BY company_norm;

-- name: get_posting_company_norm
-- No status filter: a job for a posting that has since expired still re-deduplicates its
-- company, so duplicates of an expired canonical row are promoted.
SELECT company_norm
FROM postings
WHERE id = %(posting_id)s;

-- name: get_active_postings_for_company
SELECT
    p.id,
    p.company_norm,
    p.title,
    p.location_raw,
    p.url,
    p.description,
    p.first_seen_at,
    p.canonical_id,
    p.cities,
    COALESCE(
        CASE
            WHEN %(use_llm_cities)s::boolean THEN (
                SELECT ARRAY(SELECT jsonb_array_elements_text(pe.fields->'cities'))
                FROM posting_extractions pe
                WHERE pe.posting_id = p.id
                  AND pe.content_hash = p.content_hash
                  AND pe.extractor NOT IN ('rules-v1', 'source')
                  AND CASE
                        WHEN jsonb_typeof(pe.fields->'cities') = 'array'
                        THEN jsonb_array_length(pe.fields->'cities')
                        ELSE 0
                      END > 0
                ORDER BY pe.created_at DESC, pe.extractor DESC
                LIMIT 1
            )
            ELSE NULL
        END,
        (
            SELECT ARRAY(SELECT jsonb_array_elements_text(pe.fields->'cities'))
            FROM posting_extractions pe
            WHERE pe.posting_id = p.id
              AND pe.content_hash = p.content_hash
              AND pe.extractor = 'rules-v1'
              AND CASE
                    WHEN jsonb_typeof(pe.fields->'cities') = 'array'
                    THEN jsonb_array_length(pe.fields->'cities')
                    ELSE 0
                  END > 0
            ORDER BY pe.created_at DESC
            LIMIT 1
        )
    ) AS own_cities
FROM postings p
WHERE p.status = 'active'
  AND p.company_norm = %(company_norm)s
ORDER BY p.first_seen_at ASC, p.id ASC;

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
