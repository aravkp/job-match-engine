"""Tests for the SQL query loader and executing every query in key_queries.sql."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from psycopg import Connection
from psycopg.rows import TupleRow

from jobmatch.db import get_query, load_queries, parse_sql_queries, set_hnsw_search_params

PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXPECTED_KEY_QUERIES = {
    "upsert_posting",
    "mark_missing",
    "claim_jobs",
    "fts_search",
    "vector_search",
}


def test_key_queries_matches_reference_and_loads_all_blocks() -> None:
    reference = (PROJECT_ROOT / "db" / "key_queries.sql").read_text(encoding="utf-8")
    packaged = (PROJECT_ROOT / "src" / "jobmatch" / "db" / "queries" / "key_queries.sql").read_text(encoding="utf-8")
    assert packaged == reference

    queries = load_queries("key_queries.sql")
    assert set(queries.keys()) == EXPECTED_KEY_QUERIES
    for name in EXPECTED_KEY_QUERIES:
        assert get_query(name) == queries[name]
        assert "-- name:" not in queries[name]


def test_parse_sql_queries_rejects_duplicates_and_empty_bodies() -> None:
    with pytest.raises(ValueError, match="Duplicate"):
        parse_sql_queries("-- name: a\nSELECT 1;\n-- name: a\nSELECT 2;\n")
    with pytest.raises(ValueError, match="empty body"):
        parse_sql_queries("-- name: empty\n-- comment only\n")


def test_get_query_raises_on_missing_name_or_file() -> None:
    with pytest.raises(KeyError, match="does_not_exist"):
        get_query("does_not_exist")
    with pytest.raises(FileNotFoundError):
        load_queries("missing.sql")


def _insert_source(conn: Connection[TupleRow], board_slug: str = "examplecorp") -> int:
    row = conn.execute(
        "INSERT INTO sources (kind, board_token, display_name) VALUES (%s, %s, %s) RETURNING id",
        ("greenhouse", board_slug, "Examplecorp"),
    ).fetchone()
    assert row is not None
    return int(row[0])


def _vec_literal(value: float, first: float | None = None, dims: int = 384) -> str:
    vals = [value] * dims
    if first is not None:
        vals[0] = first
    return "[" + ",".join(f"{v:.4f}" for v in vals) + "]"


def test_upsert_posting_and_mark_missing(db_conn: Connection[TupleRow]) -> None:
    source_id = _insert_source(db_conn)
    upsert_sql = get_query("upsert_posting")
    mark_missing_sql = get_query("mark_missing")

    base_params = {
        "source_id": source_id,
        "external_id": "job-101",
        "url": "https://example.com/jobs/101",
        "apply_url": "https://example.com/jobs/101/apply",
        "title": "Backend Engineer (C++)",
        "company": "Examplecorp",
        "company_norm": "examplecorp",
        "location_raw": "Bengaluru, India",
        "description": "Synthetic posting for C++ systems and Postgres work.",
        "posted_at": datetime(2026, 12, 10, 12, 0, tzinfo=UTC),
        "content_hash": b"\x01" * 32,
    }

    first = db_conn.execute(upsert_sql, base_params).fetchone()
    assert first is not None
    posting_id, is_new, is_changed = first
    assert is_new is True
    assert is_changed is False

    second = db_conn.execute(upsert_sql, base_params).fetchone()
    assert second == (posting_id, False, False)

    changed_params = dict(base_params, content_hash=b"\x02" * 32, description="Updated synthetic description.")
    third = db_conn.execute(upsert_sql, changed_params).fetchone()
    assert third == (posting_id, False, True)

    # Simulate an older last_seen_at so mark_missing increments missing_runs and expires on run 2.
    future_run_start = datetime.now(UTC) + timedelta(minutes=5)
    miss_1 = db_conn.execute(mark_missing_sql, {"source_id": source_id, "run_started_at": future_run_start}).fetchall()
    assert miss_1 == [(posting_id, "active")]

    miss_2 = db_conn.execute(mark_missing_sql, {"source_id": source_id, "run_started_at": future_run_start}).fetchall()
    assert miss_2 == [(posting_id, "expired")]

    # Reappearing posting becomes active again with missing_runs reset.
    reappeared = db_conn.execute(upsert_sql, changed_params).fetchone()
    assert reappeared == (posting_id, False, False)
    status_row = db_conn.execute("SELECT status, missing_runs FROM postings WHERE id = %s", (posting_id,)).fetchone()
    assert status_row == ("active", 0)


def test_claim_jobs_claims_due_and_stale_jobs(db_conn: Connection[TupleRow]) -> None:
    claim_sql = get_query("claim_jobs")
    due_row = db_conn.execute(
        "INSERT INTO jobs (kind, dedupe_key, payload) VALUES ('extract', 'k1', '{\"id\": 1}') RETURNING id"
    ).fetchone()
    stale_row = db_conn.execute(
        """
        INSERT INTO jobs (kind, dedupe_key, payload, status, locked_at, locked_by)
        VALUES ('extract', 'k2', '{"id": 2}', 'running', now() - interval '20 minutes', 'dead-worker')
        RETURNING id
        """
    ).fetchone()
    db_conn.execute(
        """
        INSERT INTO jobs (kind, dedupe_key, payload, run_after)
        VALUES ('extract', 'k3', '{"id": 3}', now() + interval '1 hour')
        """
    )
    assert due_row is not None and stale_row is not None

    claimed = db_conn.execute(claim_sql, {"kind": "extract", "worker": "worker-1", "n": 10}).fetchall()
    claimed_ids = {row[0] for row in claimed}
    assert claimed_ids == {due_row[0], stale_row[0]}
    assert all(row[2] == 1 for row in claimed)


def test_fts_search_uses_norm_tech_and_returns_ranked_rows(db_conn: Connection[TupleRow]) -> None:
    source_id = _insert_source(db_conn, "acmelabs")
    upsert_sql = get_query("upsert_posting")
    fts_sql = get_query("fts_search")

    cpp_row = db_conn.execute(
        upsert_sql,
        {
            "source_id": source_id,
            "external_id": "cpp-1",
            "url": "https://example.com/cpp-1",
            "apply_url": None,
            "title": "Systems Engineer C++",
            "company": "Acme Labs",
            "company_norm": "acme labs",
            "location_raw": "Remote",
            "description": "SYNTHETIC C++ storage engine role.",
            "posted_at": None,
            "content_hash": b"\x11" * 32,
        },
    ).fetchone()
    csharp_row = db_conn.execute(
        upsert_sql,
        {
            "source_id": source_id,
            "external_id": "cs-1",
            "url": "https://example.com/cs-1",
            "apply_url": None,
            "title": "Platform Engineer C#",
            "company": "Acme Labs",
            "company_norm": "acme labs",
            "location_raw": "Remote",
            "description": "SYNTHETIC C# web services role.",
            "posted_at": None,
            "content_hash": b"\x12" * 32,
        },
    ).fetchone()
    assert cpp_row is not None and csharp_row is not None

    results = db_conn.execute(fts_sql, {"query": "C++ storage", "n": 10}).fetchall()
    returned_ids = [row[0] for row in results]
    assert returned_ids == [cpp_row[0]]
    assert results[0][1] > 0.0


def test_vector_search_filters_and_iterative_scan(db_conn: Connection[TupleRow]) -> None:
    source_id = _insert_source(db_conn, "vectortest")
    upsert_sql = get_query("upsert_posting")
    vector_sql = get_query("vector_search")

    db_conn.execute(
        """
        INSERT INTO embedding_models (id, name, dims, file_sha256, doc_template)
        VALUES (1, 'synthetic-model', 384, 'deadbeef', 'title|company')
        """
    )

    p_remote = db_conn.execute(
        upsert_sql,
        {
            "source_id": source_id,
            "external_id": "v-remote",
            "url": "https://example.com/v1",
            "apply_url": None,
            "title": "ML Engineer",
            "company": "Examplecorp",
            "company_norm": "examplecorp",
            "location_raw": "Remote",
            "description": "SYNTHETIC remote ML role.",
            "posted_at": None,
            "content_hash": b"\x21" * 32,
        },
    ).fetchone()
    p_unknown = db_conn.execute(
        upsert_sql,
        {
            "source_id": source_id,
            "external_id": "v-unknown",
            "url": "https://example.com/v2",
            "apply_url": None,
            "title": "Data Engineer",
            "company": "Examplecorp",
            "company_norm": "examplecorp",
            "location_raw": None,
            "description": "SYNTHETIC unknown remote-type role.",
            "posted_at": None,
            "content_hash": b"\x22" * 32,
        },
    ).fetchone()
    p_onsite = db_conn.execute(
        upsert_sql,
        {
            "source_id": source_id,
            "external_id": "v-onsite",
            "url": "https://example.com/v3",
            "apply_url": None,
            "title": "Onsite Engineer",
            "company": "Examplecorp",
            "company_norm": "examplecorp",
            "location_raw": "Bengaluru",
            "description": "SYNTHETIC onsite role.",
            "posted_at": None,
            "content_hash": b"\x23" * 32,
        },
    ).fetchone()
    assert p_remote is not None and p_unknown is not None and p_onsite is not None

    db_conn.execute("UPDATE postings SET remote_type = 'remote' WHERE id = %s", (p_remote[0],))
    db_conn.execute("UPDATE postings SET remote_type = 'onsite' WHERE id = %s", (p_onsite[0],))

    insert_emb = (
        "INSERT INTO posting_embeddings (posting_id, model_id, content_hash, embedding) VALUES (%s, 1, %s, %s::halfvec)"
    )
    db_conn.execute(insert_emb, (p_remote[0], b"\x21" * 32, _vec_literal(0.0, first=1.0)))
    db_conn.execute(insert_emb, (p_unknown[0], b"\x22" * 32, _vec_literal(0.1, first=0.9)))
    db_conn.execute(insert_emb, (p_onsite[0], b"\x23" * 32, _vec_literal(0.5, first=0.2)))

    qvec = _vec_literal(0.0, first=1.0)
    with db_conn.transaction():
        set_hnsw_search_params(db_conn, ef_search=100, iterative_scan="strict_order")
        only_remote = db_conn.execute(
            vector_sql,
            {"qvec": qvec, "remote_types": ["remote"], "include_unknown": False, "n": 10},
        ).fetchall()
        assert [r[0] for r in only_remote] == [p_remote[0]]
        assert only_remote[0][1] == pytest.approx(1.0, abs=1e-3)

        remote_and_unknown = db_conn.execute(
            vector_sql,
            {"qvec": qvec, "remote_types": ["remote"], "include_unknown": True, "n": 10},
        ).fetchall()
        assert [r[0] for r in remote_and_unknown] == [p_remote[0], p_unknown[0]]

        unfiltered = db_conn.execute(
            vector_sql,
            {"qvec": qvec, "remote_types": None, "include_unknown": False, "n": 10},
        ).fetchall()
        assert [r[0] for r in unfiltered] == [p_remote[0], p_unknown[0], p_onsite[0]]
