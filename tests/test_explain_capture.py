"""Tests for bench/explain/capture.py and committed bench/explain/*.txt plans."""

from __future__ import annotations

import re
import uuid
from pathlib import Path

import pytest
from psycopg import Connection
from psycopg.rows import TupleRow
from psycopg_pool import ConnectionPool

from bench.explain.capture import EmptyDatabaseError, capture_key_query_plans
from bench.explain.capture import main as capture_main
from jobmatch.config import load_fx, load_limits
from jobmatch.embed.handler import format_halfvec_literal
from jobmatch.ingest.seed import DeterministicFakeEncoder, seed_dev_database
from tests.conftest import _create_database, _drop_database

PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXPLAIN_DIR = PROJECT_ROOT / "bench" / "explain"
EXPECTED_PLAN_NAMES: tuple[str, ...] = (
    "fts_search",
    "fts_search_filtered",
    "vector_search_hnsw",
    "vector_search_filtered",
    "upsert_posting",
    "mark_missing",
    "claim_jobs",
)
VALID_DATA_ORIGIN_LINES: frozenset[str] = frozenset(
    {
        "# Data origin: made-up data (SYNTHETIC; sources.kind = 'synthetic')",
        "# Data origin: real data (no synthetic source marker)",
    }
)
ROW_COUNTS_RE = re.compile(r"^# Row counts: .*postings=\d+ rows", re.MULTILINE)


def test_capture_key_query_plans_writes_headers_and_does_not_mutate(
    db_pool: ConnectionPool[Connection[TupleRow]],
    tmp_path: Path,
) -> None:
    limits = load_limits()
    encoder = DeterministicFakeEncoder(limits.embedding)
    seed_res = seed_dev_database(db_pool, n=30, encoder=encoder, fx=load_fx())
    assert not seed_res.skipped

    with db_pool.connection() as conn:
        plans = capture_key_query_plans(conn, output_dir=tmp_path)
        postings_after = conn.execute("SELECT count(*) FROM postings").fetchone()
        jobs_after = conn.execute("SELECT count(*) FROM jobs").fetchone()

    assert postings_after == (30,)
    assert jobs_after == (0,)
    assert [plan.name for plan in plans] == list(EXPECTED_PLAN_NAMES)

    for plan in plans:
        text = plan.path.read_text(encoding="utf-8")
        assert "# Database:" in text
        assert "# Data origin: made-up data (SYNTHETIC; sources.kind = 'synthetic')" in text.splitlines()
        assert "postings=30 rows" in text
        assert "Execution Time:" in text
        assert "Buffers:" in text
        if plan.name == "claim_jobs":
            assert "(never executed)" not in text


def test_capture_key_query_plans_empty_database_fails_without_writing_files(
    db_pool: ConnectionPool[Connection[TupleRow]],
    migrated_db_url: str,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    out_dir = tmp_path / "empty_out"
    with db_pool.connection() as conn, pytest.raises(EmptyDatabaseError, match="empty database"):
        capture_key_query_plans(conn, output_dir=out_dir)
    assert not out_dir.exists()

    rc = capture_main(["--database-url", migrated_db_url, "--out-dir", str(out_dir)])
    captured = capsys.readouterr()
    assert rc == 1
    assert "empty database" in captured.err
    assert "Traceback" not in captured.err
    assert not out_dir.exists()


def test_capture_main_unmigrated_database_fails_cleanly_without_writing_files(
    db_base_url: str,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    db_name = f"jm_unmigrated_{uuid.uuid4().hex[:8]}"
    unmigrated_url = _create_database(db_base_url, db_name)
    out_dir = tmp_path / "unmigrated_out"
    try:
        rc = capture_main(["--database-url", unmigrated_url, "--out-dir", str(out_dir)])
    finally:
        _drop_database(db_base_url, db_name)
    captured = capsys.readouterr()
    assert rc == 1
    assert "not migrated" in captured.err
    assert "alembic upgrade head" in captured.err
    assert "Traceback" not in captured.err
    assert not out_dir.exists()


def test_capture_key_query_plans_non_synthetic_uses_real_origin_label(
    db_pool: ConnectionPool[Connection[TupleRow]],
    tmp_path: Path,
) -> None:
    limits = load_limits()
    encoder = DeterministicFakeEncoder(limits.embedding)
    qvec = format_halfvec_literal(encoder.encode_query("python postgresql backend engineer"))

    with db_pool.connection() as conn:
        source_row = conn.execute(
            """
            INSERT INTO sources (kind, board_token, display_name)
            VALUES ('greenhouse', 'examplecorp', 'Examplecorp')
            RETURNING id
            """
        ).fetchone()
        assert source_row is not None
        source_id = int(source_row[0])
        posting_row = conn.execute(
            """
            INSERT INTO postings (
                source_id, external_id, url, title, company, company_norm,
                location_raw, description, content_hash
            )
            VALUES (
                %s, 'ext-1', 'https://example.invalid/1', 'Backend Engineer',
                'Examplecorp', 'examplecorp', 'Remote - India',
                'Python PostgreSQL engineer', %s
            )
            RETURNING id
            """,
            (source_id, b"\x01" * 32),
        ).fetchone()
        assert posting_row is not None
        posting_id = int(posting_row[0])
        conn.execute(
            """
            INSERT INTO embedding_models (id, name, dims, file_sha256, doc_template)
            VALUES (%s, %s, %s, %s, %s)
            ON CONFLICT (id) DO NOTHING
            """,
            (
                limits.embedding.model_id,
                limits.embedding.name,
                limits.embedding.dims,
                limits.embedding.files.model.sha256,
                limits.embedding.doc_template,
            ),
        )
        conn.execute(
            """
            INSERT INTO posting_embeddings (posting_id, model_id, content_hash, embedding)
            VALUES (%s, %s, %s, %s::halfvec)
            """,
            (posting_id, limits.embedding.model_id, b"\x01" * 32, qvec),
        )
        conn.commit()

        plans = capture_key_query_plans(conn, output_dir=tmp_path)

    assert len(plans) == len(EXPECTED_PLAN_NAMES)
    for plan in plans:
        lines = plan.path.read_text(encoding="utf-8").splitlines()
        assert "# Data origin: real data (no synthetic source marker)" in lines
        assert any(ROW_COUNTS_RE.match(line) for line in lines)


def test_committed_explain_plans_present_with_required_headers() -> None:
    for name in EXPECTED_PLAN_NAMES:
        plan_file = EXPLAIN_DIR / f"{name}.txt"
        assert plan_file.is_file(), f"Missing committed explain plan: {plan_file}"
        text = plan_file.read_text(encoding="utf-8")
        lines = text.splitlines()
        assert any(line.startswith("# Database: ") for line in lines)
        assert any(line in VALID_DATA_ORIGIN_LINES for line in lines), (
            f"{plan_file.name} must carry an explicit Data origin header"
        )
        assert ROW_COUNTS_RE.search(text) is not None, (
            f"{plan_file.name} must record postings=<N> rows in # Row counts:"
        )
        assert "Execution Time:" in text
