-- SQL statements for embedding_models registration and posting_embeddings upserts.
-- Placeholders are psycopg named style.

-- name: get_embedding_model
SELECT id, name, dims, file_sha256, doc_template
FROM embedding_models
WHERE id = %(id)s;

-- name: ensure_embedding_model
INSERT INTO embedding_models (id, name, dims, file_sha256, doc_template)
VALUES (%(id)s, %(name)s, %(dims)s, %(file_sha256)s, %(doc_template)s)
ON CONFLICT (id) DO NOTHING
RETURNING id;

-- name: get_posting_for_embedding
SELECT id, title, company, skills, description, content_hash
FROM postings
WHERE id = %(posting_id)s;

-- name: get_posting_embedding_hash
SELECT content_hash
FROM posting_embeddings
WHERE posting_id = %(posting_id)s
  AND model_id = %(model_id)s;

-- name: upsert_posting_embedding
INSERT INTO posting_embeddings (posting_id, model_id, content_hash, embedding)
VALUES (%(posting_id)s, %(model_id)s, %(content_hash)s, %(embedding)s::halfvec)
ON CONFLICT (posting_id, model_id) DO UPDATE SET
    content_hash = EXCLUDED.content_hash,
    embedding = EXCLUDED.embedding
WHERE posting_embeddings.content_hash IS DISTINCT FROM EXCLUDED.content_hash
RETURNING posting_id;
