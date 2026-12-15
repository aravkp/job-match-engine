-- Reference schema. The first Alembic migration should reproduce this file.
-- Executed against PostgreSQL 16 + pgvector 1.0.0. See docs/DEPLOY.md for measured sizes.

CREATE EXTENSION IF NOT EXISTS vector;

-- Postgres tokenises both 'C++' and 'C#' to 'c'. Rewrite such names before building or querying
-- tsvectors. Use this on the document side and on the query side, or they will not match.
CREATE FUNCTION norm_tech(t text) RETURNS text
LANGUAGE sql IMMUTABLE PARALLEL SAFE RETURNS NULL ON NULL INPUT AS $$
    SELECT replace(replace(replace(replace(replace(lower(t),
        'c++', ' cplusplus '), 'c#', ' csharp '), 'f#', ' fsharp '),
        '.net', ' dotnet '), 'ci/cd', ' cicd ')
$$;

-- ---------- ingestion ----------

CREATE TABLE sources (
    id              smallint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    kind            text NOT NULL,                      -- greenhouse | ashby | lever | hn
    board_token     text NOT NULL,                      -- one row per board, not per ATS
    display_name    text NOT NULL,
    enabled         boolean NOT NULL DEFAULT true,
    UNIQUE (kind, board_token)
);

CREATE TABLE source_runs (
    id              bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    source_id       smallint NOT NULL REFERENCES sources(id),
    started_at      timestamptz NOT NULL DEFAULT now(),
    finished_at     timestamptz,
    status          text NOT NULL DEFAULT 'running'
                    CHECK (status IN ('running', 'success', 'partial', 'failed')),
    fetched         integer NOT NULL DEFAULT 0,
    inserted        integer NOT NULL DEFAULT 0,
    changed         integer NOT NULL DEFAULT 0,
    expired         integer NOT NULL DEFAULT 0,
    expiry_skipped  boolean NOT NULL DEFAULT false,     -- true when a safety rule blocked expiry
    error           text
);
CREATE INDEX source_runs_recent_idx ON source_runs (source_id, started_at DESC);

CREATE TABLE postings (
    id              bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    source_id       smallint NOT NULL REFERENCES sources(id),
    external_id     text NOT NULL,
    url             text NOT NULL,
    apply_url       text,
    title           text NOT NULL,
    company         text NOT NULL,
    company_norm    text NOT NULL,
    location_raw    text,
    description     text NOT NULL,                      -- plain text, contact details redacted
    posted_at       timestamptz,                        -- NULL when the source does not say
    first_seen_at   timestamptz NOT NULL DEFAULT now(),
    last_seen_at    timestamptz NOT NULL DEFAULT now(),
    content_hash    bytea NOT NULL,                     -- sha256 of normalised content
    status          text NOT NULL DEFAULT 'active' CHECK (status IN ('active', 'expired')),
    missing_runs    smallint NOT NULL DEFAULT 0,
    canonical_id    bigint REFERENCES postings(id) ON DELETE SET NULL,  -- NULL = this row is canonical

    -- Filter columns. Filled from source fields first, then from extraction. NULL = unknown.
    title_norm      text,
    role_family     text,
    seniority       text CHECK (seniority IN ('intern','entry','mid','senior','staff_plus','manager')),
    min_years       smallint,
    remote_type     text CHECK (remote_type IN ('remote','hybrid','onsite')),
    countries       text[],                             -- ISO 3166-1 alpha-2, where the job is based
    cities          text[],
    eligible_countries text[],                          -- who may apply; {'*'} = anywhere
    salary_min_inr  bigint,                             -- annual, converted with config/fx.yaml
    salary_max_inr  bigint,
    visa_sponsorship text CHECK (visa_sponsorship IN ('yes','no')),
    skills          text[] NOT NULL DEFAULT '{}',       -- canonical skill names

    fts             tsvector GENERATED ALWAYS AS (
                        setweight(to_tsvector('english'::regconfig, norm_tech(title)), 'A') ||
                        setweight(to_tsvector('english'::regconfig, norm_tech(description)), 'C')
                    ) STORED,
    UNIQUE (source_id, external_id)
);
CREATE INDEX postings_fts_idx       ON postings USING gin (fts);
CREATE INDEX postings_skills_idx    ON postings USING gin (skills);
CREATE INDEX postings_live_idx      ON postings (posted_at DESC NULLS LAST)
    WHERE status = 'active' AND canonical_id IS NULL;
CREATE INDEX postings_company_idx   ON postings (company_norm);
CREATE INDEX postings_canonical_idx ON postings (canonical_id) WHERE canonical_id IS NOT NULL;

-- Provenance for every extracted value. postings holds the current values only.
CREATE TABLE posting_extractions (
    posting_id      bigint NOT NULL REFERENCES postings(id) ON DELETE CASCADE,
    content_hash    bytea NOT NULL,
    extractor       text NOT NULL,                      -- 'rules-v1' | 'gemini-3.5-flash-lite/p3'
    fields          jsonb NOT NULL,
    created_at      timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (posting_id, extractor, content_hash)
);

-- ---------- embeddings ----------

CREATE TABLE embedding_models (
    id              smallint PRIMARY KEY,
    name            text NOT NULL,
    dims            smallint NOT NULL,
    file_sha256     text NOT NULL,
    doc_template    text NOT NULL,                      -- changing the template = new model row
    UNIQUE (name, file_sha256, doc_template)
);

-- The column has no fixed dimension, so a new model with other dims needs no table change.
CREATE TABLE posting_embeddings (
    posting_id      bigint NOT NULL REFERENCES postings(id) ON DELETE CASCADE,
    model_id        smallint NOT NULL REFERENCES embedding_models(id),
    content_hash    bytea NOT NULL,
    embedding       halfvec NOT NULL,
    PRIMARY KEY (posting_id, model_id)
);
-- One partial index per model. Queries must repeat both the cast and the model_id predicate.
CREATE INDEX posting_embeddings_m1_hnsw ON posting_embeddings
    USING hnsw ((embedding::halfvec(384)) halfvec_cosine_ops)
    WITH (m = 16, ef_construction = 64)
    WHERE model_id = 1;

-- Document frequency per lexeme, rebuilt after each ingest with ts_stat(). Used to drop very common
-- terms from OR queries, which are slow because every matching row must be ranked.
CREATE TABLE lexeme_df (
    lexeme          text PRIMARY KEY,
    ndoc            integer NOT NULL
);

-- ---------- work queue ----------

CREATE TABLE jobs (
    id              bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    kind            text NOT NULL,                      -- ingest_source | extract | embed | dedup
    dedupe_key      text NOT NULL,
    payload         jsonb NOT NULL DEFAULT '{}',
    status          text NOT NULL DEFAULT 'queued'
                    CHECK (status IN ('queued','running','done','dead')),
    attempts        smallint NOT NULL DEFAULT 0,
    run_after       timestamptz NOT NULL DEFAULT now(),
    locked_at       timestamptz,
    locked_by       text,
    last_error      text,
    created_at      timestamptz NOT NULL DEFAULT now()
);
CREATE UNIQUE INDEX jobs_pending_key_idx ON jobs (kind, dedupe_key) WHERE status IN ('queued','running');
CREATE INDEX jobs_claim_idx ON jobs (kind, run_after) WHERE status = 'queued';

-- ---------- users (no email, no name, no resume text) ----------

CREATE TABLE users (
    id              uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    key_hash        bytea NOT NULL UNIQUE,              -- sha256 of a random 256-bit key
    created_at      timestamptz NOT NULL DEFAULT now(),
    last_active_at  timestamptz NOT NULL DEFAULT now(),
    consent_version text NOT NULL,
    consent_at      timestamptz NOT NULL,
    is_adult        boolean NOT NULL CHECK (is_adult),
    agent_enabled   boolean NOT NULL DEFAULT false      -- separate opt-in, see docs/PRIVACY.md
);

CREATE TABLE profiles (
    user_id         uuid PRIMARY KEY REFERENCES users(id) ON DELETE CASCADE,
    data            jsonb NOT NULL,                     -- validated by the Profile Pydantic model
    model_id        smallint REFERENCES embedding_models(id),
    base_embedding     halfvec,
    adjusted_embedding halfvec,                         -- base plus feedback shift
    updated_at      timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE search_logs (
    id              uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id         uuid REFERENCES users(id) ON DELETE CASCADE,
    surface         text NOT NULL CHECK (surface IN ('search','recommend','agent')),
    query_text      text,
    filters         jsonb NOT NULL DEFAULT '{}',
    system_version  text NOT NULL,
    result_ids      bigint[] NOT NULL,                  -- in rank order, so position is recoverable
    stage_ms        jsonb NOT NULL,
    degraded        text[] NOT NULL DEFAULT '{}',       -- e.g. {'rerank_timeout'}
    created_at      timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX search_logs_user_idx ON search_logs (user_id, created_at DESC);

CREATE TABLE feedback_events (
    id              bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    user_id         uuid NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    posting_id      bigint NOT NULL REFERENCES postings(id) ON DELETE CASCADE,
    search_id       uuid REFERENCES search_logs(id) ON DELETE SET NULL,
    kind            text NOT NULL CHECK (kind IN ('click','save','dismiss','apply','unsave')),
    rank            smallint,
    created_at      timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX feedback_user_idx ON feedback_events (user_id, created_at DESC);

-- ---------- agent ----------

CREATE TABLE conversations (
    id              uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id         uuid NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    created_at      timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE messages (
    id              bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    conversation_id uuid NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    turn            integer NOT NULL,
    role            text NOT NULL CHECK (role IN ('user','assistant','tool')),
    content         jsonb NOT NULL,                     -- display form, redacted
    created_at      timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX messages_conv_idx ON messages (conversation_id, id);

CREATE TABLE user_memory (
    user_id         uuid PRIMARY KEY REFERENCES users(id) ON DELETE CASCADE,
    preferences     jsonb NOT NULL DEFAULT '{}',        -- each value stores the message id it came from
    updated_at      timestamptz NOT NULL DEFAULT now()
);

-- ---------- LLM accounting ----------

-- Only calls that contain no user text are cached: extraction, judge, eval reranking.
CREATE TABLE llm_cache (
    key             bytea PRIMARY KEY,                  -- sha256(model, prompt_version, schema, input)
    purpose         text NOT NULL,
    model           text NOT NULL,
    response        jsonb NOT NULL,
    created_at      timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE llm_calls (
    id              bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    request_id      text,
    purpose         text NOT NULL CHECK (purpose IN ('extract','agent','judge','rerank_eval','probe')),
    model           text NOT NULL,
    status          text NOT NULL,                      -- ok | rate_limited | invalid | error | cache_hit
    input_tokens    integer,
    output_tokens   integer,
    thought_tokens  integer,
    latency_ms      integer,
    paid_equivalent_usd numeric(10,6),                  -- what the call would cost on the paid tier
    created_at      timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX llm_calls_quota_idx ON llm_calls (model, created_at DESC);
