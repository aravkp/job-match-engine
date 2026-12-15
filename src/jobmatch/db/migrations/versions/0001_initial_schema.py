"""Initial schema matching db/schema.sql.

Revision ID: 0001_initial_schema
Revises:
Create Date: 2026-12-16 00:00:00+00:00

"""

from __future__ import annotations

from collections.abc import Sequence

from alembic import op

revision: str = "0001_initial_schema"
down_revision: str | Sequence[str] | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_UPGRADE_STATEMENTS: tuple[str, ...] = (
    "CREATE EXTENSION IF NOT EXISTS vector;",
    (
        "CREATE FUNCTION norm_tech(t text) RETURNS text\n"
        "LANGUAGE sql IMMUTABLE PARALLEL SAFE RETURNS NULL ON NULL INPUT AS $$\n"
        "    SELECT replace(replace(replace(replace(replace(lower(t),\n"
        "        'c++', ' cplusplus '), 'c#', ' csharp '), 'f#', ' fsharp '),\n"
        "        '.net', ' dotnet '), 'ci/cd', ' cicd ')\n"
        "$$;"
    ),
    """
    CREATE TABLE sources (
        id              smallint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
        kind            text NOT NULL,
        board_token     text NOT NULL,
        display_name    text NOT NULL,
        enabled         boolean NOT NULL DEFAULT true,
        UNIQUE (kind, board_token)
    );
    """,
    """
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
        expiry_skipped  boolean NOT NULL DEFAULT false,
        error           text
    );
    """,
    "CREATE INDEX source_runs_recent_idx ON source_runs (source_id, started_at DESC);",
    """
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
        description     text NOT NULL,
        posted_at       timestamptz,
        first_seen_at   timestamptz NOT NULL DEFAULT now(),
        last_seen_at    timestamptz NOT NULL DEFAULT now(),
        content_hash    bytea NOT NULL,
        status          text NOT NULL DEFAULT 'active' CHECK (status IN ('active', 'expired')),
        missing_runs    smallint NOT NULL DEFAULT 0,
        canonical_id    bigint REFERENCES postings(id) ON DELETE SET NULL,

        title_norm      text,
        role_family     text,
        seniority       text CHECK (seniority IN ('intern','entry','mid','senior','staff_plus','manager')),
        min_years       smallint,
        remote_type     text CHECK (remote_type IN ('remote','hybrid','onsite')),
        countries       text[],
        cities          text[],
        eligible_countries text[],
        salary_min_inr  bigint,
        salary_max_inr  bigint,
        visa_sponsorship text CHECK (visa_sponsorship IN ('yes','no')),
        skills          text[] NOT NULL DEFAULT '{}',

        fts             tsvector GENERATED ALWAYS AS (
                            setweight(to_tsvector('english'::regconfig, norm_tech(title)), 'A') ||
                            setweight(to_tsvector('english'::regconfig, norm_tech(description)), 'C')
                        ) STORED,
        UNIQUE (source_id, external_id)
    );
    """,
    "CREATE INDEX postings_fts_idx       ON postings USING gin (fts);",
    "CREATE INDEX postings_skills_idx    ON postings USING gin (skills);",
    """
    CREATE INDEX postings_live_idx      ON postings (posted_at DESC NULLS LAST)
        WHERE status = 'active' AND canonical_id IS NULL;
    """,
    "CREATE INDEX postings_company_idx   ON postings (company_norm);",
    "CREATE INDEX postings_canonical_idx ON postings (canonical_id) WHERE canonical_id IS NOT NULL;",
    """
    CREATE TABLE posting_extractions (
        posting_id      bigint NOT NULL REFERENCES postings(id) ON DELETE CASCADE,
        content_hash    bytea NOT NULL,
        extractor       text NOT NULL,
        fields          jsonb NOT NULL,
        created_at      timestamptz NOT NULL DEFAULT now(),
        PRIMARY KEY (posting_id, extractor, content_hash)
    );
    """,
    """
    CREATE TABLE embedding_models (
        id              smallint PRIMARY KEY,
        name            text NOT NULL,
        dims            smallint NOT NULL,
        file_sha256     text NOT NULL,
        doc_template    text NOT NULL,
        UNIQUE (name, file_sha256, doc_template)
    );
    """,
    """
    CREATE TABLE posting_embeddings (
        posting_id      bigint NOT NULL REFERENCES postings(id) ON DELETE CASCADE,
        model_id        smallint NOT NULL REFERENCES embedding_models(id),
        content_hash    bytea NOT NULL,
        embedding       halfvec NOT NULL,
        PRIMARY KEY (posting_id, model_id)
    );
    """,
    """
    CREATE INDEX posting_embeddings_m1_hnsw ON posting_embeddings
        USING hnsw ((embedding::halfvec(384)) halfvec_cosine_ops)
        WITH (m = 16, ef_construction = 64)
        WHERE model_id = 1;
    """,
    """
    CREATE TABLE lexeme_df (
        lexeme          text PRIMARY KEY,
        ndoc            integer NOT NULL
    );
    """,
    """
    CREATE TABLE jobs (
        id              bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
        kind            text NOT NULL,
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
    """,
    "CREATE UNIQUE INDEX jobs_pending_key_idx ON jobs (kind, dedupe_key) WHERE status IN ('queued','running');",
    "CREATE INDEX jobs_claim_idx ON jobs (kind, run_after) WHERE status = 'queued';",
    """
    CREATE TABLE users (
        id              uuid PRIMARY KEY DEFAULT gen_random_uuid(),
        key_hash        bytea NOT NULL UNIQUE,
        created_at      timestamptz NOT NULL DEFAULT now(),
        last_active_at  timestamptz NOT NULL DEFAULT now(),
        consent_version text NOT NULL,
        consent_at      timestamptz NOT NULL,
        is_adult        boolean NOT NULL CHECK (is_adult),
        agent_enabled   boolean NOT NULL DEFAULT false
    );
    """,
    """
    CREATE TABLE profiles (
        user_id         uuid PRIMARY KEY REFERENCES users(id) ON DELETE CASCADE,
        data            jsonb NOT NULL,
        model_id        smallint REFERENCES embedding_models(id),
        base_embedding     halfvec,
        adjusted_embedding halfvec,
        updated_at      timestamptz NOT NULL DEFAULT now()
    );
    """,
    """
    CREATE TABLE search_logs (
        id              uuid PRIMARY KEY DEFAULT gen_random_uuid(),
        user_id         uuid REFERENCES users(id) ON DELETE CASCADE,
        surface         text NOT NULL CHECK (surface IN ('search','recommend','agent')),
        query_text      text,
        filters         jsonb NOT NULL DEFAULT '{}',
        system_version  text NOT NULL,
        result_ids      bigint[] NOT NULL,
        stage_ms        jsonb NOT NULL,
        degraded        text[] NOT NULL DEFAULT '{}',
        created_at      timestamptz NOT NULL DEFAULT now()
    );
    """,
    "CREATE INDEX search_logs_user_idx ON search_logs (user_id, created_at DESC);",
    """
    CREATE TABLE feedback_events (
        id              bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
        user_id         uuid NOT NULL REFERENCES users(id) ON DELETE CASCADE,
        posting_id      bigint NOT NULL REFERENCES postings(id) ON DELETE CASCADE,
        search_id       uuid REFERENCES search_logs(id) ON DELETE SET NULL,
        kind            text NOT NULL CHECK (kind IN ('click','save','dismiss','apply','unsave')),
        rank            smallint,
        created_at      timestamptz NOT NULL DEFAULT now()
    );
    """,
    "CREATE INDEX feedback_user_idx ON feedback_events (user_id, created_at DESC);",
    """
    CREATE TABLE conversations (
        id              uuid PRIMARY KEY DEFAULT gen_random_uuid(),
        user_id         uuid NOT NULL REFERENCES users(id) ON DELETE CASCADE,
        created_at      timestamptz NOT NULL DEFAULT now()
    );
    """,
    """
    CREATE TABLE messages (
        id              bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
        conversation_id uuid NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
        turn            integer NOT NULL,
        role            text NOT NULL CHECK (role IN ('user','assistant','tool')),
        content         jsonb NOT NULL,
        created_at      timestamptz NOT NULL DEFAULT now()
    );
    """,
    "CREATE INDEX messages_conv_idx ON messages (conversation_id, id);",
    """
    CREATE TABLE user_memory (
        user_id         uuid PRIMARY KEY REFERENCES users(id) ON DELETE CASCADE,
        preferences     jsonb NOT NULL DEFAULT '{}',
        updated_at      timestamptz NOT NULL DEFAULT now()
    );
    """,
    """
    CREATE TABLE llm_cache (
        key             bytea PRIMARY KEY,
        purpose         text NOT NULL,
        model           text NOT NULL,
        response        jsonb NOT NULL,
        created_at      timestamptz NOT NULL DEFAULT now()
    );
    """,
    """
    CREATE TABLE llm_calls (
        id              bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
        request_id      text,
        purpose         text NOT NULL CHECK (purpose IN ('extract','agent','judge','rerank_eval','probe')),
        model           text NOT NULL,
        status          text NOT NULL,
        input_tokens    integer,
        output_tokens   integer,
        thought_tokens  integer,
        latency_ms      integer,
        paid_equivalent_usd numeric(10,6),
        created_at      timestamptz NOT NULL DEFAULT now()
    );
    """,
    "CREATE INDEX llm_calls_quota_idx ON llm_calls (model, created_at DESC);",
)

_DOWNGRADE_STATEMENTS: tuple[str, ...] = (
    "DROP TABLE IF EXISTS llm_calls;",
    "DROP TABLE IF EXISTS llm_cache;",
    "DROP TABLE IF EXISTS user_memory;",
    "DROP TABLE IF EXISTS messages;",
    "DROP TABLE IF EXISTS conversations;",
    "DROP TABLE IF EXISTS feedback_events;",
    "DROP TABLE IF EXISTS search_logs;",
    "DROP TABLE IF EXISTS profiles;",
    "DROP TABLE IF EXISTS users;",
    "DROP TABLE IF EXISTS jobs;",
    "DROP TABLE IF EXISTS lexeme_df;",
    "DROP TABLE IF EXISTS posting_embeddings;",
    "DROP TABLE IF EXISTS embedding_models;",
    "DROP TABLE IF EXISTS posting_extractions;",
    "DROP TABLE IF EXISTS postings;",
    "DROP TABLE IF EXISTS source_runs;",
    "DROP TABLE IF EXISTS sources;",
    "DROP FUNCTION IF EXISTS norm_tech(text);",
    "DROP EXTENSION IF EXISTS vector;",
)


def upgrade() -> None:
    """Create the initial schema matching db/schema.sql."""
    for stmt in _UPGRADE_STATEMENTS:
        op.execute(stmt)


def downgrade() -> None:
    """Drop every extension, function, table, and index created by upgrade."""
    for stmt in _DOWNGRADE_STATEMENTS:
        op.execute(stmt)
