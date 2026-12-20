"""Tests for bench/explain/capture.py and committed bench/explain/*.txt plans."""

from __future__ import annotations

from pathlib import Path

from psycopg import Connection
from psycopg.rows import TupleRow
from psycopg_pool import ConnectionPool

from bench.explain.capture import capture_key_query_plans
from jobmatch.config import load_fx, load_limits
from jobmatch.ingest.seed import DeterministicFakeEncoder, seed_dev_database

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
        assert "made-up data" in text
        assert "postings=30 rows" in text
        assert "Execution Time:" in text
        assert "Buffers:" in text


def test_committed_explain_plans_present_with_required_headers() -> None:
    for name in EXPECTED_PLAN_NAMES:
        plan_file = EXPLAIN_DIR / f"{name}.txt"
        assert plan_file.is_file(), f"Missing committed explain plan: {plan_file}"
        text = plan_file.read_text(encoding="utf-8")
        assert "# Database:" in text
        assert "made-up data" in text
        assert "postings=" in text and "rows" in text
        assert "Execution Time:" in text
