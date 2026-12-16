"""Re-ingest edge cases: a posting coming back after its embedding was purged, and source-only field changes.

All fixture data written here is SYNTHETIC: made-up companies and made-up text.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import psycopg
import pytest
from psycopg import Connection
from psycopg.rows import TupleRow
from psycopg_pool import ConnectionPool
from typer.testing import CliRunner

from jobmatch.cli import app
from jobmatch.embed.handler import make_embed_handler
from jobmatch.ingest.seed import DeterministicFakeEncoder
from jobmatch.worker import Worker, create_default_handler_registry

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SMOKE_FIXTURES_DIR = PROJECT_ROOT / "tests" / "fixtures" / "ingest_smoke"

runner = CliRunner()


def _greenhouse_job(job_id: int) -> dict[str, object]:
    return {
        "id": job_id,
        "title": f"Platform Engineer {job_id}",
        "updated_at": "2026-12-10T14:30:00Z",
        "location": {"name": "Pune, India"},
        "absolute_url": f"https://job-boards.greenhouse.io/examplecorp/jobs/{job_id}",
        "content": f"<p>SYNTHETIC: Examplecorp role {job_id} building Go services and Terraform modules.</p>",
        "departments": [],
        "offices": [],
        "metadata": None,
    }


def _write_greenhouse_board(fixtures_dir: Path, job_ids: list[int]) -> None:
    (fixtures_dir / "greenhouse").mkdir(parents=True, exist_ok=True)
    (fixtures_dir / "boards.yaml").write_text(
        "# SYNTHETIC made-up board list.\n"
        "greenhouse:\n"
        "  - {token: examplecorp, name: Examplecorp, hires_in_india: true}\n",
        encoding="utf-8",
    )
    payload = {
        "_synthetic": "SYNTHETIC made-up fixture data for Examplecorp. No real company text.",
        "jobs": [_greenhouse_job(job_id) for job_id in job_ids],
        "meta": {"total": len(job_ids)},
    }
    (fixtures_dir / "greenhouse" / "examplecorp.json").write_text(json.dumps(payload), encoding="utf-8")


def _ingest(fixtures_dir: Path) -> str:
    result = runner.invoke(app, ["ingest", "--fixtures", str(fixtures_dir)])
    assert result.exit_code == 0, result.output
    return result.output


def _fake_worker(pool: ConnectionPool[Connection[TupleRow]], worker_id: str) -> Worker:
    registry = create_default_handler_registry()
    registry.register("embed", make_embed_handler(encoder=DeterministicFakeEncoder()), replace=True)
    return Worker(pool, registry=registry, worker_id=worker_id)


def _drain(worker: Worker) -> int:
    total = 0
    while (n := worker.run_once()) > 0:
        total += n
    return total


def _posting_state(conn: Connection[TupleRow], external_id: str) -> tuple[object, ...] | None:
    return conn.execute(
        """
        SELECT p.status, p.missing_runs,
               EXISTS (SELECT 1 FROM posting_embeddings pe WHERE pe.posting_id = p.id) AS has_embedding
        FROM postings p
        WHERE p.external_id = %(external_id)s
        """,
        {"external_id": external_id},
    ).fetchone()


def test_posting_reappearing_unchanged_after_embedding_purge_is_reembedded(
    migrated_db_url: str,
    db_pool: ConnectionPool[Connection[TupleRow]],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("DATABASE_URL", migrated_db_url)
    worker = _fake_worker(db_pool, "t11-reactivate")
    all_four = tmp_path / "all_four"
    three = tmp_path / "three"
    _write_greenhouse_board(all_four, [930001, 930002, 930003, 930004])
    _write_greenhouse_board(three, [930001, 930002, 930003])

    _ingest(all_four)
    assert _drain(worker) == 9  # 4 extract + 4 embed + 1 dedup

    # Two runs without 930004 expire it (expire_after_missing_runs = 2, 3/4 passes the 50 percent gate).
    _ingest(three)
    _ingest(three)
    _drain(worker)
    with db_pool.connection() as conn:
        assert _posting_state(conn, "930004") == ("expired", 2, True)
        conn.execute("UPDATE postings SET last_seen_at = now() - interval '15 days' WHERE external_id = '930004'")

    purge_out = _ingest(three)
    assert "expired_embeddings_deleted=1" in purge_out
    with db_pool.connection() as conn:
        assert _posting_state(conn, "930004") == ("expired", 2, False)

    back_out = _ingest(all_four)
    assert "inserted=0 changed=0 expired=0 expiry_skipped=False reactivated=1 queued=2" in back_out
    # extract + embed for the returning posting, and a dedup pass so it is checked once embedded.
    assert "summary: status=completed boards=1 ok=1 partial=0 failed=0 inserted=0 changed=0 expired=0 queued=3" in (
        back_out
    )
    with db_pool.connection() as conn:
        kinds = conn.execute("SELECT kind FROM jobs WHERE status = 'queued' ORDER BY kind").fetchall()
        assert kinds == [("dedup",), ("embed",), ("extract",)]

    _drain(worker)
    with db_pool.connection() as conn:
        assert _posting_state(conn, "930004") == ("active", 0, True)

    # Now that it is active and embedded, an identical run queues nothing.
    again = _ingest(all_four)
    assert "inserted=0 changed=0 expired=0 expiry_skipped=False reactivated=0 queued=0" in again
    assert "inserted=0 changed=0 expired=0 queued=0" in again


def test_posting_expired_within_retention_reactivates_without_reencoding(
    migrated_db_url: str,
    db_pool: ConnectionPool[Connection[TupleRow]],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("DATABASE_URL", migrated_db_url)
    worker = _fake_worker(db_pool, "t11-reactivate-recent")
    all_four = tmp_path / "all_four"
    three = tmp_path / "three"
    _write_greenhouse_board(all_four, [931001, 931002, 931003, 931004])
    _write_greenhouse_board(three, [931001, 931002, 931003])

    _ingest(all_four)
    _drain(worker)
    _ingest(three)
    _ingest(three)
    with db_pool.connection() as conn:
        assert _posting_state(conn, "931004") == ("expired", 2, True)
        before = conn.execute(
            "SELECT pe.embedding::text FROM posting_embeddings pe JOIN postings p ON p.id = pe.posting_id "
            "WHERE p.external_id = '931004'"
        ).fetchone()

    out = _ingest(all_four)
    assert "reactivated=1" in out
    _drain(worker)
    with db_pool.connection() as conn:
        assert _posting_state(conn, "931004") == ("active", 0, True)
        after = conn.execute(
            "SELECT pe.embedding::text FROM posting_embeddings pe JOIN postings p ON p.id = pe.posting_id "
            "WHERE p.external_id = '931004'"
        ).fetchone()
    assert after == before


def _ashby_remote_type(conn: Connection[TupleRow]) -> object:
    row = conn.execute(
        """
        SELECT p.remote_type FROM postings p JOIN sources s ON s.id = p.source_id
        WHERE s.kind = 'ashby' AND p.external_id = 'ashby-smoke-201'
        """
    ).fetchone()
    assert row is not None
    return row[0]


def _rewrite_ashby_job(fixtures_dir: Path, **changes: object) -> None:
    path = fixtures_dir / "ashby" / "acmelabs.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    job = data["jobs"][0]
    for key, value in changes.items():
        if value is None:
            job.pop(key, None)
        else:
            job[key] = value
    path.write_text(json.dumps(data), encoding="utf-8")


def test_source_remote_type_only_change_is_stored_and_reextracted(
    migrated_db_url: str,
    db_pool: ConnectionPool[Connection[TupleRow]],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("DATABASE_URL", migrated_db_url)
    worker = _fake_worker(db_pool, "t11-source-change")
    fixtures_dir = tmp_path / "smoke"
    shutil.copytree(SMOKE_FIXTURES_DIR, fixtures_dir)

    _ingest(fixtures_dir)
    _drain(worker)
    with db_pool.connection() as conn:
        assert _ashby_remote_type(conn) == "hybrid"
        hash_before = conn.execute("SELECT content_hash FROM postings WHERE external_id = 'ashby-smoke-201'").fetchone()

    _rewrite_ashby_job(fixtures_dir, workplaceType="Remote")
    out = _ingest(fixtures_dir)
    # Content hash does not cover remote_type; the change is still reported and re-extracted.
    assert "board=ashby:acmelabs status=success fetched=1 inserted=0 changed=1 expired=0" in out
    with db_pool.connection() as conn:
        assert (
            conn.execute("SELECT content_hash FROM postings WHERE external_id = 'ashby-smoke-201'").fetchone()
            == hash_before
        )
        queued = conn.execute("SELECT kind FROM jobs WHERE status = 'queued' ORDER BY kind").fetchall()
        assert ("extract",) in queued
        assert ("embed",) not in queued
    _drain(worker)
    with db_pool.connection() as conn:
        assert _ashby_remote_type(conn) == "remote"

    # Identical rerun after the change queues nothing.
    rerun = _ingest(fixtures_dir)
    assert "board=ashby:acmelabs status=success fetched=1 inserted=0 changed=0 expired=0" in rerun
    assert "inserted=0 changed=0 expired=0 queued=0" in rerun

    # The board stops sending a workplace type: the stored source value is cleared, not kept.
    _rewrite_ashby_job(fixtures_dir, workplaceType=None, isRemote=None)
    removed = _ingest(fixtures_dir)
    assert "board=ashby:acmelabs status=success fetched=1 inserted=0 changed=1 expired=0" in removed
    _drain(worker)
    with db_pool.connection() as conn:
        source_fields = conn.execute(
            """
            SELECT pe.fields->>'remote_type' FROM posting_extractions pe
            JOIN postings p ON p.id = pe.posting_id AND pe.content_hash = p.content_hash
            WHERE p.external_id = 'ashby-smoke-201' AND pe.extractor = 'source'
            """
        ).fetchone()
        assert source_fields == (None,)
        # With no board value, precedence falls through to the rules extractor (LLM fields are off here).
        assert _ashby_remote_type(conn) == _rules_remote_type(conn)
        assert _ashby_remote_type(conn) != "remote"

    final = _ingest(fixtures_dir)
    assert "inserted=0 changed=0 expired=0 queued=0" in final


def _rules_remote_type(conn: Connection[TupleRow]) -> object:
    row = conn.execute(
        """
        SELECT pe.fields->>'remote_type' FROM posting_extractions pe
        JOIN postings p ON p.id = pe.posting_id AND pe.content_hash = p.content_hash
        WHERE p.external_id = 'ashby-smoke-201' AND pe.extractor = 'rules-v1'
        """
    ).fetchone()
    assert row is not None
    return row[0]


def test_content_round_trip_does_not_reuse_stale_source_row(
    migrated_db_url: str,
    db_pool: ConnectionPool[Connection[TupleRow]],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A -> B -> A content with the board's workplace type dropped on the way back must not revive the old value."""
    monkeypatch.setenv("DATABASE_URL", migrated_db_url)
    worker = _fake_worker(db_pool, "t11-round-trip")
    fixtures_dir = tmp_path / "smoke"
    shutil.copytree(SMOKE_FIXTURES_DIR, fixtures_dir)
    path = fixtures_dir / "ashby" / "acmelabs.json"
    original_title = json.loads(path.read_text(encoding="utf-8"))["jobs"][0]["title"]
    # No pay, so the returning content hash equals the first one and only remote_type differs.
    _rewrite_ashby_job(fixtures_dir, compensation=None)

    _ingest(fixtures_dir)
    _drain(worker)
    _rewrite_ashby_job(fixtures_dir, title=f"{original_title} II")
    _ingest(fixtures_dir)
    _drain(worker)
    _rewrite_ashby_job(fixtures_dir, title=original_title, workplaceType=None, isRemote=None)
    _ingest(fixtures_dir)
    _drain(worker)

    with psycopg.connect(migrated_db_url) as conn:
        row = conn.execute(
            """
            SELECT pe.fields->>'remote_type' FROM posting_extractions pe
            JOIN postings p ON p.id = pe.posting_id AND pe.content_hash = p.content_hash
            WHERE p.external_id = 'ashby-smoke-201' AND pe.extractor = 'source'
            """
        ).fetchone()
    assert row == (None,)
