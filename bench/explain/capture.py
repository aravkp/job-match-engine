"""Capture EXPLAIN (ANALYZE, BUFFERS) plans for key queries into bench/explain/*.txt."""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

import psycopg
from psycopg import Connection, sql
from psycopg.rows import TupleRow
from pydantic import BaseModel, ConfigDict, Field

from jobmatch.config import load_limits
from jobmatch.db.pool import set_hnsw_search_params
from jobmatch.db.sql import get_query
from jobmatch.embed.handler import format_halfvec_literal
from jobmatch.ingest.maintenance import database_has_synthetic_data
from jobmatch.ingest.seed import select_seed_encoder
from jobmatch.models.search import Filters
from jobmatch.search.fulltext import _select_lexemes_by_df, build_fulltext_search_sql
from jobmatch.search.vector import build_vector_search_sql

DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent
_SAMPLE_QUERY = "python postgresql backend engineer"


class EmptyDatabaseError(RuntimeError):
    """Raised when the target database has no sources or postings to explain."""


class DatabaseSummary(BaseModel):
    """Sanitized database metadata and row counts recorded at the top of each plan file."""

    model_config = ConfigDict(extra="forbid")

    database_name: str
    server_version: str
    pgvector_version: str | None
    is_synthetic: bool
    postings_total: int = Field(ge=0)
    postings_active_canonical: int = Field(ge=0)
    posting_embeddings_m1: int = Field(ge=0)
    lexeme_df_rows: int = Field(ge=0)
    jobs_rows: int = Field(ge=0)


class CapturedPlan(BaseModel):
    """Metadata and output path for one captured EXPLAIN (ANALYZE, BUFFERS) file."""

    model_config = ConfigDict(extra="forbid")

    name: str
    path: Path
    lines: int = Field(ge=1)


def _scalar_int(conn: Connection[TupleRow], query: str) -> int:
    row = conn.execute(query).fetchone()
    return int(row[0]) if row is not None and row[0] is not None else 0


def collect_database_summary(conn: Connection[TupleRow]) -> DatabaseSummary:
    """Read sanitized Postgres/pgvector version, synthetic marker, and table row counts."""
    db_row = conn.execute("SELECT current_database(), version()").fetchone()
    database_name = str(db_row[0]) if db_row is not None else "unknown"
    full_version = str(db_row[1]) if db_row is not None else "unknown"
    server_version = full_version.split(" on ", 1)[0].strip()

    ext_row = conn.execute("SELECT extversion FROM pg_extension WHERE extname = 'vector'").fetchone()
    pgvector_version = str(ext_row[0]) if ext_row is not None and ext_row[0] is not None else None

    return DatabaseSummary(
        database_name=database_name,
        server_version=server_version,
        pgvector_version=pgvector_version,
        is_synthetic=database_has_synthetic_data(conn),
        postings_total=_scalar_int(conn, "SELECT count(*) FROM postings"),
        postings_active_canonical=_scalar_int(
            conn,
            "SELECT count(*) FROM postings WHERE status = 'active' AND canonical_id IS NULL",
        ),
        posting_embeddings_m1=_scalar_int(
            conn,
            "SELECT count(*) FROM posting_embeddings WHERE model_id = 1",
        ),
        lexeme_df_rows=_scalar_int(conn, "SELECT count(*) FROM lexeme_df"),
        jobs_rows=_scalar_int(conn, "SELECT count(*) FROM jobs"),
    )


def _resolve_pruned_lexemes(conn: Connection[TupleRow], query: str, *, max_df_ratio: float) -> list[str]:
    lexeme_rows = conn.execute(
        get_query("extract_query_lexemes", "search.sql"),
        {"query": query},
    ).fetchall()
    query_lexemes = list(dict.fromkeys(str(row[0]) for row in lexeme_rows if row[0]))
    if not query_lexemes:
        return ["python", "postgresql"]
    total_docs = _scalar_int(
        conn,
        "SELECT count(*) FROM postings WHERE status = 'active' AND canonical_id IS NULL",
    )
    if total_docs == 0:
        return query_lexemes
    df_rows = conn.execute(get_query("get_lexeme_dfs", "search.sql"), {"lexemes": query_lexemes}).fetchall()
    df_by_lexeme = {str(row[0]): int(row[1]) for row in df_rows}
    kept, _ = _select_lexemes_by_df(
        query_lexemes,
        df_by_lexeme=df_by_lexeme,
        total_docs=total_docs,
        max_df_ratio=max_df_ratio,
    )
    return kept or query_lexemes


def _explain_query(
    conn: Connection[TupleRow],
    query_sql: str | sql.Composed,
    params: dict[str, object],
    *,
    hnsw_ef_search: int | None = None,
    setup_sql: str | None = None,
) -> tuple[str, list[str]]:
    """Run EXPLAIN (ANALYZE, BUFFERS) inside a rolled-back transaction and return rendered SQL + plan lines."""
    conn.rollback()
    try:
        conn.execute("SET LOCAL TIME ZONE 'UTC'")
        if hnsw_ef_search is not None:
            set_hnsw_search_params(conn, ef_search=hnsw_ef_search, iterative_scan="strict_order")
        if setup_sql is not None:
            conn.execute(setup_sql)
        explain_stmt: sql.Composed
        if isinstance(query_sql, sql.Composed):
            rendered_sql = query_sql.as_string(conn)
            explain_stmt = sql.SQL("EXPLAIN (ANALYZE, BUFFERS) ") + query_sql
        else:
            rendered_sql = query_sql
            explain_stmt = sql.SQL("EXPLAIN (ANALYZE, BUFFERS) ") + sql.SQL(query_sql)
        rows = conn.execute(explain_stmt, params).fetchall()
        plan_lines = [str(row[0]) for row in rows]
    finally:
        conn.rollback()
    return rendered_sql.strip(), plan_lines


def _format_plan_file(
    *,
    name: str,
    summary: DatabaseSummary,
    captured_at: datetime,
    notes: str,
    rendered_sql: str,
    plan_lines: Sequence[str],
) -> str:
    data_label = (
        "made-up data (SYNTHETIC; sources.kind = 'synthetic')"
        if summary.is_synthetic
        else "real data (no synthetic source marker)"
    )
    vector_label = summary.pgvector_version or "not installed"
    sql_commented = "\n".join(f"#   {line}" for line in rendered_sql.splitlines())
    header = "\n".join(
        [
            f"# Key Query Plan: {name}",
            f"# Captured at (UTC): {captured_at.isoformat()}",
            f"# Database: {summary.database_name} ({summary.server_version}, pgvector {vector_label})",
            f"# Data origin: {data_label}",
            (
                "# Row counts: "
                f"postings={summary.postings_total} rows, "
                f"postings_active_canonical={summary.postings_active_canonical} rows, "
                f"posting_embeddings_m1={summary.posting_embeddings_m1} rows, "
                f"lexeme_df={summary.lexeme_df_rows} rows, "
                f"jobs={summary.jobs_rows} rows"
            ),
            f"# Notes: {notes}",
            "# SQL:",
            sql_commented,
            "#",
        ]
    )
    return header + "\n" + "\n".join(plan_lines) + "\n"


def capture_key_query_plans(
    conn: Connection[TupleRow],
    *,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    analyze_tables: bool = True,
) -> list[CapturedPlan]:
    """Run EXPLAIN (ANALYZE, BUFFERS) for all key queries and write one file per query."""
    summary = collect_database_summary(conn)
    source_row = conn.execute("SELECT id FROM sources ORDER BY id LIMIT 1").fetchone()
    if source_row is None or summary.postings_total == 0:
        source_state = "present" if source_row is not None else "none"
        raise EmptyDatabaseError(
            "Cannot capture query plans on an empty database "
            f"(sources={source_state}, postings={summary.postings_total}). "
            "Run ingestion or 'jobmatch dev seed' first."
        )
    sample_source_id = int(source_row[0])

    if analyze_tables:
        conn.rollback()
        for table in ("sources", "postings", "posting_embeddings", "lexeme_df", "jobs"):
            conn.execute(sql.SQL("ANALYZE {}").format(sql.Identifier(table)))
        conn.commit()
        summary = collect_database_summary(conn)

    limits = load_limits()
    captured_at = datetime.now(UTC)

    encoder, encoder_mode = select_seed_encoder(limits.embedding)
    qvec_literal = format_halfvec_literal(encoder.encode_query(_SAMPLE_QUERY))
    pruned_lexemes = _resolve_pruned_lexemes(
        conn,
        _SAMPLE_QUERY,
        max_df_ratio=limits.retrieval.fts_max_df_ratio,
    )

    sample_filters = Filters(
        remote_types=["remote"],
        countries=["IN"],
        min_salary_inr=1_000_000,
        include_unknown=True,
    )

    fts_sql, fts_params = build_fulltext_search_sql(None)
    fts_filtered_sql, fts_filtered_params = build_fulltext_search_sql(sample_filters)

    vec_sql, vec_params = build_vector_search_sql(
        model_id=limits.embedding.model_id,
        dims=limits.embedding.dims,
        filters=None,
        exact=False,
    )
    vec_filtered_sql, vec_filtered_params = build_vector_search_sql(
        model_id=limits.embedding.model_id,
        dims=limits.embedding.dims,
        filters=sample_filters,
        exact=False,
    )

    claimable_job_row = conn.execute(
        """
        SELECT 1 FROM jobs
        WHERE kind = 'embed'
          AND ((status = 'queued' AND run_after <= now())
               OR (status = 'running' AND locked_at < now() - interval '15 minutes'))
        LIMIT 1
        """
    ).fetchone()
    claim_setup_sql: str | None = None
    claim_notes = (
        f"db/key_queries.sql claim_jobs (kind='embed', limit={limits.queue.batch_size}) "
        "executed inside a rolled-back transaction."
    )
    if claimable_job_row is None:
        claim_setup_sql = (
            "INSERT INTO jobs (kind, dedupe_key, payload, status) "
            "VALUES ('embed', 'explain-probe-job', '{}'::jsonb, 'queued') "
            "ON CONFLICT DO NOTHING"
        )
        claim_notes = (
            f"db/key_queries.sql claim_jobs (kind='embed', limit={limits.queue.batch_size}) "
            "executed inside a rolled-back transaction (with 1 temporary queued probe job "
            "inserted in-transaction so the FOR UPDATE SKIP LOCKED subquery executes)."
        )

    query_specs: list[tuple[str, str | sql.Composed, dict[str, object], int | None, str | None, str]] = [
        (
            "fts_search",
            fts_sql,
            {**fts_params, "lexemes": pruned_lexemes, "n": limits.retrieval.candidates_per_retriever},
            None,
            None,
            (
                f"Unfiltered OR-joined FTS with lexeme_df pruning "
                f"(lexemes={pruned_lexemes}, limit={limits.retrieval.candidates_per_retriever})."
            ),
        ),
        (
            "fts_search_filtered",
            fts_filtered_sql,
            {**fts_filtered_params, "lexemes": pruned_lexemes, "n": limits.retrieval.candidates_per_retriever},
            None,
            None,
            (
                "Filtered OR-joined FTS (remote_types=['remote'], countries=['IN'], "
                f"min_salary_inr=1000000, include_unknown=True, limit={limits.retrieval.candidates_per_retriever})."
            ),
        ),
        (
            "vector_search_hnsw",
            vec_sql,
            {**vec_params, "qvec": qvec_literal, "n": limits.retrieval.candidates_per_retriever},
            limits.retrieval.ef_search,
            None,
            (
                f"Unfiltered HNSW halfvec(384) search (encoder={encoder_mode}, "
                f"ef_search={limits.retrieval.ef_search}, iterative_scan=strict_order, "
                f"limit={limits.retrieval.candidates_per_retriever})."
            ),
        ),
        (
            "vector_search_filtered",
            vec_filtered_sql,
            {**vec_filtered_params, "qvec": qvec_literal, "n": limits.retrieval.candidates_per_retriever},
            limits.retrieval.ef_search,
            None,
            (
                f"Filtered HNSW halfvec(384) search (encoder={encoder_mode}, "
                "remote_types=['remote'], countries=['IN'], min_salary_inr=1000000, "
                f"include_unknown=True, ef_search={limits.retrieval.ef_search}, iterative_scan=strict_order)."
            ),
        ),
        (
            "upsert_posting",
            get_query("upsert_posting"),
            {
                "source_id": sample_source_id,
                "external_id": "explain-probe-posting",
                "url": "https://example.invalid/jobs/explain-probe-posting",
                "apply_url": None,
                "title": "Explain Probe Backend Engineer",
                "company": "Examplecorp",
                "company_norm": "examplecorp",
                "location_raw": "Bengaluru, India",
                "description": "Synthetic explain probe posting.",
                "posted_at": captured_at,
                "content_hash": b"\x99" * 32,
            },
            None,
            None,
            "db/key_queries.sql upsert_posting executed inside a rolled-back transaction.",
        ),
        (
            "mark_missing",
            get_query("mark_missing"),
            {
                "source_id": sample_source_id,
                "run_started_at": captured_at,
            },
            None,
            None,
            "db/key_queries.sql mark_missing executed inside a rolled-back transaction.",
        ),
        (
            "claim_jobs",
            get_query("claim_jobs"),
            {
                "kind": "embed",
                "worker": "explain-probe-worker",
                "n": limits.queue.batch_size,
            },
            None,
            claim_setup_sql,
            claim_notes,
        ),
    ]

    rendered_plans: list[tuple[str, Path, str, int]] = []
    for name, stmt, params, ef_search, setup_sql, notes in query_specs:
        rendered_sql, plan_lines = _explain_query(
            conn,
            stmt,
            params,
            hnsw_ef_search=ef_search,
            setup_sql=setup_sql,
        )
        content = _format_plan_file(
            name=name,
            summary=summary,
            captured_at=captured_at,
            notes=notes,
            rendered_sql=rendered_sql,
            plan_lines=plan_lines,
        )
        out_path = output_dir / f"{name}.txt"
        rendered_plans.append((name, out_path, content, len(plan_lines)))

    output_dir.mkdir(parents=True, exist_ok=True)
    captured: list[CapturedPlan] = []
    for name, out_path, content, line_count in rendered_plans:
        out_path.write_text(content, encoding="utf-8")
        captured.append(CapturedPlan(name=name, path=out_path, lines=line_count))
    return captured


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Capture EXPLAIN (ANALYZE, BUFFERS) plans for key jobmatch queries.",
    )
    parser.add_argument(
        "--database-url",
        default=os.environ.get("DATABASE_URL", ""),
        help="Postgres connection URL (defaults to DATABASE_URL environment variable).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Output directory for per-query plan files (default: bench/explain).",
    )
    parser.add_argument(
        "--no-analyze",
        action="store_true",
        help="Skip running ANALYZE on key tables before capturing plans.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for capturing EXPLAIN (ANALYZE, BUFFERS) plans."""
    args = _parse_args(argv)
    db_url = str(args.database_url).strip()
    if not db_url:
        print("DATABASE_URL must be set or passed via --database-url", file=sys.stderr)
        return 2

    try:
        with psycopg.connect(db_url, autocommit=False) as conn:
            plans = capture_key_query_plans(
                conn,
                output_dir=args.out_dir,
                analyze_tables=not args.no_analyze,
            )
    except EmptyDatabaseError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    except psycopg.errors.UndefinedTable as exc:
        print(
            "Cannot capture query plans: the database is not migrated "
            f"({exc.diag.message_primary}). Run 'alembic upgrade head' first.",
            file=sys.stderr,
        )
        return 1
    for plan in plans:
        print(f"Captured {plan.name} -> {plan.path} ({plan.lines} plan lines)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
