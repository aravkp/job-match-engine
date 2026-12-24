"""Tests for idempotent posting upsert, conditional job enqueueing, source_runs lifecycle, and safe expiry."""

from __future__ import annotations

import copy
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import httpx
import pytest
import respx
from psycopg import Connection
from psycopg.rows import TupleRow
from psycopg_pool import ConnectionPool

from jobmatch.config import IngestConfig, load_limits
from jobmatch.db import get_query, load_queries
from jobmatch.ingest import (
    BoardConfig,
    BoardRunReport,
    PoliteHttpClient,
    create_default_registry,
    evaluate_expiry_gate,
    run_board_ingest,
    run_boards_ingest,
)
from jobmatch.ingest.adapters.base import SourceAdapter
from jobmatch.models.posting import RawPosting

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures" / "adapters"


def _load_json(filename: str) -> dict[str, object]:
    loaded = json.loads((FIXTURES_DIR / filename).read_text(encoding="utf-8"))
    assert isinstance(loaded, dict)
    return loaded


def _fast_ingest_config(
    *,
    expire_after_missing_runs: int = 2,
    min_fetch_ratio_for_expiry: float = 0.5,
) -> IngestConfig:
    return load_limits().ingest.model_copy(
        update={
            "seconds_between_requests": 0.0,
            "expire_after_missing_runs": expire_after_missing_runs,
            "min_fetch_ratio_for_expiry": min_fetch_ratio_for_expiry,
        }
    )


def _greenhouse_payload_subset(count: int) -> dict[str, object]:
    jobs: list[dict[str, object]] = []
    for idx in range(count):
        jobs.append(
            {
                "id": 910000 + idx,
                "title": f"SYNTHETIC Engineer {idx}",
                "updated_at": "2026-12-10T14:30:00Z",
                "first_published": "2026-12-01T09:00:00Z",
                "location": {"name": "Bengaluru, India"},
                "absolute_url": f"https://job-boards.greenhouse.io/examplecorp/jobs/{910000 + idx}",
                "content": f"<p>SYNTHETIC job description #{idx} for Examplecorp.</p>",
                "offices": [{"id": 21, "name": "Bengaluru", "location": "Bengaluru, India"}],
            }
        )
    return {"jobs": jobs, "meta": {"total": count}}


class _BrokenAdapter:
    kind = "broken"

    def fetch_board(self, board: BoardConfig, client: PoliteHttpClient) -> list[RawPosting]:
        del board, client
        raise RuntimeError("SYNTHETIC upstream adapter crash")


class _PartialNormalizationAdapter:
    kind = "partialtest"

    def fetch_board(self, board: BoardConfig, client: PoliteHttpClient) -> list[RawPosting]:
        del client
        return [
            RawPosting(
                external_id="ok-1",
                url=f"https://example.invalid/{board.slug}/ok-1",
                title="SYNTHETIC Valid Role",
                company=board.name,
                description="SYNTHETIC valid posting text.",
            ),
            RawPosting(
                external_id="bad-1",
                url=f"https://example.invalid/{board.slug}/bad-1",
                title="<span>   </span>",
                company=board.name,
                description="SYNTHETIC posting whose title becomes empty after HTML stripping.",
            ),
        ]


def test_ingest_sql_queries_loadable() -> None:
    queries = load_queries("ingest.sql")
    expected = {
        "ensure_source",
        "open_source_run",
        "finish_source_run",
        "get_previous_successful_run",
        "record_run_expiry",
        "mark_missing_with_threshold",
        "expire_old_postings",
        "enqueue_posting_job",
        "count_active_postings",
        "get_posting_ingest_state",
    }
    assert set(queries.keys()) == expected
    for name in expected:
        assert get_query(name, "ingest.sql") == queries[name]


def test_evaluate_expiry_gate_unit() -> None:
    assert evaluate_expiry_gate(
        run_status="failed",
        fetched=10,
        previous_fetched=10,
        active_before=0,
        min_fetch_ratio_for_expiry=0.5,
    ) == (False, "run_status_not_success", None)

    assert evaluate_expiry_gate(
        run_status="partial",
        fetched=10,
        previous_fetched=10,
        active_before=0,
        min_fetch_ratio_for_expiry=0.5,
    ) == (False, "run_status_not_success", None)

    assert evaluate_expiry_gate(
        run_status="success",
        fetched=10,
        previous_fetched=None,
        active_before=0,
        min_fetch_ratio_for_expiry=0.5,
    ) == (True, "first_successful_run", None)

    assert evaluate_expiry_gate(
        run_status="success",
        fetched=5,
        previous_fetched=10,
        active_before=0,
        min_fetch_ratio_for_expiry=0.5,
    ) == (True, "applied", 5)

    assert evaluate_expiry_gate(
        run_status="success",
        fetched=4,
        previous_fetched=10,
        active_before=0,
        min_fetch_ratio_for_expiry=0.5,
    ) == (False, "below_min_fetch_ratio", 5)

    assert evaluate_expiry_gate(
        run_status="success",
        fetched=0,
        previous_fetched=None,
        active_before=0,
        min_fetch_ratio_for_expiry=0.5,
    ) == (False, "empty_fetch", None)

    assert evaluate_expiry_gate(
        run_status="success",
        fetched=0,
        previous_fetched=0,
        active_before=0,
        min_fetch_ratio_for_expiry=0.5,
    ) == (False, "empty_fetch", None)

    assert evaluate_expiry_gate(
        run_status="success",
        fetched=0,
        previous_fetched=5,
        active_before=0,
        min_fetch_ratio_for_expiry=0.5,
    ) == (False, "below_min_fetch_ratio", 3)


def test_evaluate_expiry_gate_compares_against_active_postings() -> None:
    # No trusted run, but 10 postings already active (e.g. from partial runs): 1 is not enough.
    assert evaluate_expiry_gate(
        run_status="success",
        fetched=1,
        previous_fetched=None,
        active_before=10,
        min_fetch_ratio_for_expiry=0.5,
    ) == (False, "below_min_fetch_ratio", 5)
    assert evaluate_expiry_gate(
        run_status="success",
        fetched=5,
        previous_fetched=None,
        active_before=10,
        min_fetch_ratio_for_expiry=0.5,
    ) == (True, "applied", 5)
    # A stale small trusted run does not vouch for a board that has grown since.
    assert evaluate_expiry_gate(
        run_status="success",
        fetched=2,
        previous_fetched=2,
        active_before=10,
        min_fetch_ratio_for_expiry=0.5,
    ) == (False, "below_min_fetch_ratio", 5)
    # The larger reference wins in the other direction too.
    assert evaluate_expiry_gate(
        run_status="success",
        fetched=4,
        previous_fetched=10,
        active_before=3,
        min_fetch_ratio_for_expiry=0.5,
    ) == (False, "below_min_fetch_ratio", 5)
    assert evaluate_expiry_gate(
        run_status="success",
        fetched=0,
        previous_fetched=None,
        active_before=4,
        min_fetch_ratio_for_expiry=0.5,
    ) == (False, "empty_fetch", 2)
    with pytest.raises(ValueError, match="active_before"):
        evaluate_expiry_gate(
            run_status="success",
            fetched=1,
            previous_fetched=None,
            active_before=-1,
            min_fetch_ratio_for_expiry=0.5,
        )


def test_same_fixture_fetch_twice_is_idempotent_and_queues_no_jobs(
    db_pool: ConnectionPool[Connection[TupleRow]],
) -> None:
    payload = _load_json("greenhouse.json")
    board = BoardConfig(kind="greenhouse", slug="examplecorp", name="Examplecorp")
    url = "https://boards-api.greenhouse.io/v1/boards/examplecorp/jobs?content=true"
    cfg = _fast_ingest_config()

    with respx.mock(assert_all_called=True) as mock:
        mock.get(url).mock(return_value=httpx.Response(200, json=payload))
        with PoliteHttpClient(cfg) as client:
            first = run_board_ingest(db_pool, board, client=client, ingest_config=cfg)

    assert first.run.status == "success"
    assert first.run.fetched == 2
    assert first.run.inserted == 2
    assert first.run.changed == 0
    assert first.run.expired == 0
    assert first.run.expiry_skipped is False
    assert first.jobs_enqueued == 4

    with respx.mock(assert_all_called=True) as mock:
        mock.get(url).mock(return_value=httpx.Response(200, json=payload))
        with PoliteHttpClient(cfg) as client:
            second = run_board_ingest(db_pool, board, client=client, ingest_config=cfg)

    assert second.run.status == "success"
    assert second.run.fetched == 2
    assert second.run.inserted == 0
    assert second.run.changed == 0
    assert second.run.expired == 0
    assert second.run.expiry_skipped is False
    assert second.jobs_enqueued == 0

    with db_pool.connection() as conn:
        job_counts = conn.execute("SELECT kind, count(*) FROM jobs GROUP BY kind ORDER BY kind").fetchall()
    assert job_counts == [("embed", 2), ("extract", 2)]


def test_changed_description_queues_exactly_one_embed_and_one_extract(
    db_pool: ConnectionPool[Connection[TupleRow]],
) -> None:
    initial_payload = _load_json("greenhouse.json")
    updated_payload = copy.deepcopy(initial_payload)
    jobs_list = updated_payload["jobs"]
    assert isinstance(jobs_list, list)
    first_job = jobs_list[0]
    assert isinstance(first_job, dict)
    first_job["content"] = "<p>SYNTHETIC updated description: now includes distributed ranking.</p>"

    board = BoardConfig(kind="greenhouse", slug="examplecorp", name="Examplecorp")
    url = "https://boards-api.greenhouse.io/v1/boards/examplecorp/jobs?content=true"
    cfg = _fast_ingest_config()

    with respx.mock(assert_all_called=True) as mock:
        mock.get(url).mock(return_value=httpx.Response(200, json=initial_payload))
        with PoliteHttpClient(cfg) as client:
            first = run_board_ingest(db_pool, board, client=client, ingest_config=cfg)
    assert first.jobs_enqueued == 4

    with db_pool.connection() as conn:
        changed_posting_row = conn.execute(
            "SELECT id, content_hash FROM postings WHERE external_id = '900101'"
        ).fetchone()
        assert changed_posting_row is not None
        changed_posting_id = int(changed_posting_row[0])
        old_hash = bytes(changed_posting_row[1]).hex()
        max_job_id_before = conn.execute("SELECT max(id) FROM jobs").fetchone()
        assert max_job_id_before is not None
        last_job_id = int(max_job_id_before[0])

    with respx.mock(assert_all_called=True) as mock:
        mock.get(url).mock(return_value=httpx.Response(200, json=updated_payload))
        with PoliteHttpClient(cfg) as client:
            second = run_board_ingest(db_pool, board, client=client, ingest_config=cfg)

    assert second.run.status == "success"
    assert second.run.inserted == 0
    assert second.run.changed == 1
    assert second.jobs_enqueued == 2

    with db_pool.connection() as conn:
        new_hash_row = conn.execute(
            "SELECT content_hash FROM postings WHERE id = %s",
            (changed_posting_id,),
        ).fetchone()
        assert new_hash_row is not None
        new_hash = bytes(new_hash_row[0]).hex()
        assert new_hash != old_hash

        new_jobs = conn.execute(
            "SELECT kind, payload FROM jobs WHERE id > %s ORDER BY kind",
            (last_job_id,),
        ).fetchall()

    assert len(new_jobs) == 2
    assert [row[0] for row in new_jobs] == ["embed", "extract"]
    for _kind, payload_obj in new_jobs:
        assert payload_obj == {"posting_id": changed_posting_id, "content_hash": new_hash}


def test_last_seen_at_advances_on_unchanged_posting(
    db_pool: ConnectionPool[Connection[TupleRow]],
) -> None:
    payload = _load_json("greenhouse.json")
    board = BoardConfig(kind="greenhouse", slug="examplecorp", name="Examplecorp")
    url = "https://boards-api.greenhouse.io/v1/boards/examplecorp/jobs?content=true"
    cfg = _fast_ingest_config()

    with respx.mock(assert_all_called=True) as mock:
        mock.get(url).mock(return_value=httpx.Response(200, json=payload))
        with PoliteHttpClient(cfg) as client:
            run_board_ingest(db_pool, board, client=client, ingest_config=cfg)

    # Simulate an older last_seen_at from a prior day to prove ON CONFLICT always updates it.
    with db_pool.connection() as conn, conn.transaction():
        stale_ts = datetime.now(UTC) - timedelta(days=1)
        conn.execute("UPDATE postings SET last_seen_at = %s", (stale_ts,))
        before_rows = conn.execute("SELECT id, last_seen_at FROM postings ORDER BY id").fetchall()

    with respx.mock(assert_all_called=True) as mock:
        mock.get(url).mock(return_value=httpx.Response(200, json=payload))
        with PoliteHttpClient(cfg) as client:
            second = run_board_ingest(db_pool, board, client=client, ingest_config=cfg)

    assert second.run.inserted == 0
    assert second.run.changed == 0

    with db_pool.connection() as conn:
        after_rows = conn.execute("SELECT id, last_seen_at FROM postings ORDER BY id").fetchall()

    assert len(before_rows) == len(after_rows) == 2
    for (before_id, before_ts), (after_id, after_ts) in zip(before_rows, after_rows, strict=True):
        assert before_id == after_id
        assert after_ts > before_ts + timedelta(hours=23)


def test_missing_from_one_successful_run_stays_active(
    db_pool: ConnectionPool[Connection[TupleRow]],
) -> None:
    full_payload = _load_json("greenhouse.json")
    one_missing_payload = copy.deepcopy(full_payload)
    jobs_list = one_missing_payload["jobs"]
    assert isinstance(jobs_list, list)
    one_missing_payload["jobs"] = [jobs_list[0]]

    board = BoardConfig(kind="greenhouse", slug="examplecorp", name="Examplecorp")
    url = "https://boards-api.greenhouse.io/v1/boards/examplecorp/jobs?content=true"
    cfg = _fast_ingest_config()

    with respx.mock(assert_all_called=True) as mock:
        mock.get(url).mock(return_value=httpx.Response(200, json=full_payload))
        with PoliteHttpClient(cfg) as client:
            run1 = run_board_ingest(db_pool, board, client=client, ingest_config=cfg)
    assert run1.run.inserted == 2

    with respx.mock(assert_all_called=True) as mock:
        mock.get(url).mock(return_value=httpx.Response(200, json=one_missing_payload))
        with PoliteHttpClient(cfg) as client:
            run2 = run_board_ingest(db_pool, board, client=client, ingest_config=cfg)

    assert run2.run.status == "success"
    assert run2.run.fetched == 1
    assert run2.run.expiry_skipped is False
    assert run2.run.expired == 0

    with db_pool.connection() as conn:
        rows = conn.execute("SELECT external_id, status, missing_runs FROM postings ORDER BY external_id").fetchall()
    assert rows == [("900101", "active", 0), ("900102", "active", 1)]


def test_missing_from_two_consecutive_successful_runs_expires_only_own_board(
    db_pool: ConnectionPool[Connection[TupleRow]],
) -> None:
    full_payload = _load_json("greenhouse.json")
    one_missing_payload = copy.deepcopy(full_payload)
    jobs_list = one_missing_payload["jobs"]
    assert isinstance(jobs_list, list)
    one_missing_payload["jobs"] = [jobs_list[0]]

    other_board_payload = _load_json("ashby.json")
    board = BoardConfig(kind="greenhouse", slug="examplecorp", name="Examplecorp")
    other_board = BoardConfig(kind="ashby", slug="acmelabs", name="Acme Labs")
    gh_url = "https://boards-api.greenhouse.io/v1/boards/examplecorp/jobs?content=true"
    ashby_url = "https://api.ashbyhq.com/posting-api/job-board/acmelabs?includeCompensation=true"
    cfg = _fast_ingest_config()

    with respx.mock(assert_all_called=True) as mock:
        mock.get(gh_url).mock(return_value=httpx.Response(200, json=full_payload))
        mock.get(ashby_url).mock(return_value=httpx.Response(200, json=other_board_payload))
        with PoliteHttpClient(cfg) as client:
            run_boards_ingest(db_pool, [board, other_board], client=client, ingest_config=cfg)

    # Miss 1 and Miss 2 on Greenhouse board only; Ashby board is not run again.
    for expected_expired in (0, 1):
        with respx.mock(assert_all_called=True) as mock:
            mock.get(gh_url).mock(return_value=httpx.Response(200, json=one_missing_payload))
            with PoliteHttpClient(cfg) as client:
                run = run_board_ingest(db_pool, board, client=client, ingest_config=cfg)
        assert run.run.status == "success"
        assert run.run.expiry_skipped is False
        assert run.run.expired == expected_expired

    with db_pool.connection() as conn:
        gh_rows = conn.execute(
            """
            SELECT p.external_id, p.status, p.missing_runs
            FROM postings p
            JOIN sources s ON s.id = p.source_id
            WHERE s.kind = 'greenhouse'
            ORDER BY p.external_id
            """
        ).fetchall()
        ashby_rows = conn.execute(
            """
            SELECT p.status, p.missing_runs
            FROM postings p
            JOIN sources s ON s.id = p.source_id
            WHERE s.kind = 'ashby'
            """
        ).fetchall()

    assert gh_rows == [("900101", "active", 0), ("900102", "expired", 2)]
    assert ashby_rows == [("active", 0), ("active", 0)]


def test_expire_after_missing_runs_threshold_from_config(
    db_pool: ConnectionPool[Connection[TupleRow]],
) -> None:
    full_payload = _load_json("greenhouse.json")
    one_missing_payload = copy.deepcopy(full_payload)
    jobs_list = one_missing_payload["jobs"]
    assert isinstance(jobs_list, list)
    one_missing_payload["jobs"] = [jobs_list[0]]

    board = BoardConfig(kind="greenhouse", slug="examplecorp", name="Examplecorp")
    url = "https://boards-api.greenhouse.io/v1/boards/examplecorp/jobs?content=true"
    cfg = _fast_ingest_config(expire_after_missing_runs=3)

    with respx.mock(assert_all_called=True) as mock:
        mock.get(url).mock(return_value=httpx.Response(200, json=full_payload))
        with PoliteHttpClient(cfg) as client:
            run_board_ingest(db_pool, board, client=client, ingest_config=cfg)

    for expected_missing, expected_status, expected_expired in (
        (1, "active", 0),
        (2, "active", 0),
        (3, "expired", 1),
    ):
        with respx.mock(assert_all_called=True) as mock:
            mock.get(url).mock(return_value=httpx.Response(200, json=one_missing_payload))
            with PoliteHttpClient(cfg) as client:
                run = run_board_ingest(db_pool, board, client=client, ingest_config=cfg)
        assert run.run.expired == expected_expired
        with db_pool.connection() as conn:
            row = conn.execute("SELECT status, missing_runs FROM postings WHERE external_id = '900102'").fetchone()
        assert row == (expected_status, expected_missing)


def test_failed_fetch_expires_nothing_and_sets_expiry_skipped(
    db_pool: ConnectionPool[Connection[TupleRow]],
) -> None:
    payload = _load_json("greenhouse.json")
    board = BoardConfig(kind="greenhouse", slug="examplecorp", name="Examplecorp")
    url = "https://boards-api.greenhouse.io/v1/boards/examplecorp/jobs?content=true"
    cfg = _fast_ingest_config()

    with respx.mock(assert_all_called=True) as mock:
        mock.get(url).mock(return_value=httpx.Response(200, json=payload))
        with PoliteHttpClient(cfg) as client:
            run_board_ingest(db_pool, board, client=client, ingest_config=cfg)

    with respx.mock(assert_all_called=True) as mock:
        mock.get(url).mock(return_value=httpx.Response(404, text="not found"))
        with PoliteHttpClient(cfg) as client:
            failed = run_board_ingest(db_pool, board, client=client, ingest_config=cfg)

    assert failed.run.status == "failed"
    assert failed.run.expiry_skipped is True
    assert failed.run.expired == 0
    assert failed.run.finished_at is not None
    assert failed.run.error is not None and "HttpStatusError" in failed.run.error

    with db_pool.connection() as conn:
        rows = conn.execute("SELECT external_id, status, missing_runs FROM postings ORDER BY external_id").fetchall()
    assert rows == [("900101", "active", 0), ("900102", "active", 0)]


def test_low_fetch_under_50_percent_expires_nothing_and_sets_expiry_skipped(
    db_pool: ConnectionPool[Connection[TupleRow]],
) -> None:
    four_jobs = _greenhouse_payload_subset(4)
    one_job = _greenhouse_payload_subset(1)
    two_jobs = _greenhouse_payload_subset(2)

    board = BoardConfig(kind="greenhouse", slug="examplecorp", name="Examplecorp")
    url = "https://boards-api.greenhouse.io/v1/boards/examplecorp/jobs?content=true"
    cfg = _fast_ingest_config()

    with respx.mock(assert_all_called=True) as mock:
        mock.get(url).mock(return_value=httpx.Response(200, json=four_jobs))
        with PoliteHttpClient(cfg) as client:
            run1 = run_board_ingest(db_pool, board, client=client, ingest_config=cfg)
    assert run1.run.inserted == 4

    # 1 of 4 is 25% (< 50%), so expiry must be skipped and missing_runs stays 0.
    with respx.mock(assert_all_called=True) as mock:
        mock.get(url).mock(return_value=httpx.Response(200, json=one_job))
        with PoliteHttpClient(cfg) as client:
            run2 = run_board_ingest(db_pool, board, client=client, ingest_config=cfg)

    assert run2.run.status == "success"
    assert run2.run.fetched == 1
    assert run2.run.expiry_skipped is True
    assert run2.run.expired == 0
    assert run2.expiry is not None
    assert run2.expiry.reason == "below_min_fetch_ratio"

    with db_pool.connection() as conn:
        rows = conn.execute("SELECT external_id, status, missing_runs FROM postings ORDER BY external_id").fetchall()
    assert rows == [
        ("910000", "active", 0),
        ("910001", "active", 0),
        ("910002", "active", 0),
        ("910003", "active", 0),
    ]

    # Recovery to 2 (>= 50% of previous run 1) permits expiry checks again.
    with respx.mock(assert_all_called=True) as mock:
        mock.get(url).mock(return_value=httpx.Response(200, json=two_jobs))
        with PoliteHttpClient(cfg) as client:
            run3 = run_board_ingest(db_pool, board, client=client, ingest_config=cfg)
    assert run3.run.expiry_skipped is False


def test_reappearing_posting_after_expiry_becomes_active_with_missing_runs_zero(
    db_pool: ConnectionPool[Connection[TupleRow]],
) -> None:
    full_payload = _load_json("greenhouse.json")
    one_missing_payload = copy.deepcopy(full_payload)
    jobs_list = one_missing_payload["jobs"]
    assert isinstance(jobs_list, list)
    one_missing_payload["jobs"] = [jobs_list[0]]

    board = BoardConfig(kind="greenhouse", slug="examplecorp", name="Examplecorp")
    url = "https://boards-api.greenhouse.io/v1/boards/examplecorp/jobs?content=true"
    cfg = _fast_ingest_config()

    with respx.mock(assert_all_called=True) as mock:
        mock.get(url).mock(return_value=httpx.Response(200, json=full_payload))
        with PoliteHttpClient(cfg) as client:
            run_board_ingest(db_pool, board, client=client, ingest_config=cfg)

    for _ in range(2):
        with respx.mock(assert_all_called=True) as mock:
            mock.get(url).mock(return_value=httpx.Response(200, json=one_missing_payload))
            with PoliteHttpClient(cfg) as client:
                run_board_ingest(db_pool, board, client=client, ingest_config=cfg)

    with db_pool.connection() as conn:
        expired_row = conn.execute("SELECT status, missing_runs FROM postings WHERE external_id = '900102'").fetchone()
    assert expired_row == ("expired", 2)

    # Reappears with unchanged content: active again, missing_runs=0.
    with respx.mock(assert_all_called=True) as mock:
        mock.get(url).mock(return_value=httpx.Response(200, json=full_payload))
        with PoliteHttpClient(cfg) as client:
            reappeared = run_board_ingest(db_pool, board, client=client, ingest_config=cfg)

    assert reappeared.run.status == "success"
    assert reappeared.run.inserted == 0
    assert reappeared.run.changed == 0
    assert reappeared.jobs_enqueued == 0

    with db_pool.connection() as conn:
        reactivated_row = conn.execute(
            "SELECT status, missing_runs FROM postings WHERE external_id = '900102'"
        ).fetchone()
    assert reactivated_row == ("active", 0)

    # Missing once after reappearing should stay active (missing_runs=1, not immediately expired).
    with respx.mock(assert_all_called=True) as mock:
        mock.get(url).mock(return_value=httpx.Response(200, json=one_missing_payload))
        with PoliteHttpClient(cfg) as client:
            run_board_ingest(db_pool, board, client=client, ingest_config=cfg)

    with db_pool.connection() as conn:
        after_one_miss = conn.execute(
            "SELECT status, missing_runs FROM postings WHERE external_id = '900102'"
        ).fetchone()
    assert after_one_miss == ("active", 1)


def test_one_board_raising_does_not_stop_others_and_marks_run_failed(
    db_pool: ConnectionPool[Connection[TupleRow]],
) -> None:
    registry = create_default_registry()
    broken_adapter: SourceAdapter = _BrokenAdapter()
    registry.register(broken_adapter)

    gh_payload = _load_json("greenhouse.json")
    ashby_payload = _load_json("ashby.json")
    cfg = _fast_ingest_config()

    boards = [
        BoardConfig(kind="broken", slug="crashcorp", name="Crashcorp"),
        BoardConfig(kind="greenhouse", slug="examplecorp", name="Examplecorp"),
        BoardConfig(kind="ashby", slug="acmelabs", name="Acme Labs"),
        BoardConfig(kind="greenhouse", slug="disabled-co", name="Disabled Co", enabled=False),
    ]

    gh_url = "https://boards-api.greenhouse.io/v1/boards/examplecorp/jobs?content=true"
    ashby_url = "https://api.ashbyhq.com/posting-api/job-board/acmelabs?includeCompensation=true"

    with respx.mock(assert_all_called=True) as mock:
        mock.get(gh_url).mock(return_value=httpx.Response(200, json=gh_payload))
        mock.get(ashby_url).mock(return_value=httpx.Response(200, json=ashby_payload))
        with PoliteHttpClient(cfg) as client:
            reports = run_boards_ingest(
                db_pool,
                boards,
                client=client,
                registry=registry,
                ingest_config=cfg,
            )

    assert len(reports) == 3

    failed_report, gh_report, ashby_report = reports
    assert failed_report.board.slug == "crashcorp"
    assert failed_report.run.status == "failed"
    assert failed_report.run.expiry_skipped is True
    assert failed_report.run.expired == 0
    assert failed_report.run.error is not None
    assert "RuntimeError: SYNTHETIC upstream adapter crash" in failed_report.run.error
    assert failed_report.jobs_enqueued == 0

    assert gh_report.board.slug == "examplecorp"
    assert gh_report.run.status == "success"
    assert gh_report.run.inserted == 2
    assert gh_report.jobs_enqueued == 4

    assert ashby_report.board.slug == "acmelabs"
    assert ashby_report.run.status == "success"
    assert ashby_report.run.inserted == 2
    assert ashby_report.jobs_enqueued == 4

    with db_pool.connection() as conn:
        db_runs = conn.execute(
            """
            SELECT s.kind, s.board_token, sr.status, sr.fetched, sr.inserted, sr.expiry_skipped, sr.error
            FROM source_runs sr
            JOIN sources s ON s.id = sr.source_id
            ORDER BY sr.id
            """
        ).fetchall()
        posting_count_row = conn.execute("SELECT count(*) FROM postings").fetchone()

    assert db_runs == [
        ("broken", "crashcorp", "failed", 0, 0, True, "RuntimeError: SYNTHETIC upstream adapter crash"),
        ("greenhouse", "examplecorp", "success", 2, 2, False, None),
        ("ashby", "acmelabs", "success", 2, 2, False, None),
    ]
    assert posting_count_row == (4,)


def test_partial_run_when_some_postings_fail_normalization(
    db_pool: ConnectionPool[Connection[TupleRow]],
) -> None:
    registry = create_default_registry()
    partial_adapter: SourceAdapter = _PartialNormalizationAdapter()
    registry.register(partial_adapter)
    board = BoardConfig(kind="partialtest", slug="partialco", name="Partial Co")
    cfg = _fast_ingest_config()

    with PoliteHttpClient(cfg) as client:
        report = run_board_ingest(db_pool, board, client=client, registry=registry, ingest_config=cfg)

    assert report.run.status == "partial"
    assert report.run.fetched == 2
    assert report.run.inserted == 1
    assert report.run.changed == 0
    assert report.run.expired == 0
    assert report.run.expiry_skipped is True
    assert report.run.error is not None and "1 of 2 postings failed normalization" in report.run.error
    assert report.jobs_enqueued == 2


def test_upsert_and_mark_missing_reject_invalid_ids(
    db_conn: Connection[TupleRow],
) -> None:
    from jobmatch.ingest.expire import expire_missing_postings
    from jobmatch.ingest.upsert import upsert_postings

    with pytest.raises(ValueError, match="source_id"):
        upsert_postings(db_conn, 0, [])

    with pytest.raises(ValueError, match="source_id"):
        expire_missing_postings(
            db_conn,
            source_id=0,
            run_id=1,
            run_started_at=datetime.now(UTC),
            run_status="success",
            fetched=0,
            active_before=0,
        )


def test_consecutive_empty_fetches_do_not_poison_baseline_or_expire(
    db_pool: ConnectionPool[Connection[TupleRow]],
) -> None:
    five_jobs = _greenhouse_payload_subset(5)
    empty_payload = _greenhouse_payload_subset(0)
    board = BoardConfig(kind="greenhouse", slug="examplecorp", name="Examplecorp")
    url = "https://boards-api.greenhouse.io/v1/boards/examplecorp/jobs?content=true"
    cfg = _fast_ingest_config()

    with respx.mock(assert_all_called=True) as mock:
        mock.get(url).mock(return_value=httpx.Response(200, json=five_jobs))
        with PoliteHttpClient(cfg) as client:
            first = run_board_ingest(db_pool, board, client=client, ingest_config=cfg)
    assert first.run.status == "success"
    assert first.run.inserted == 5
    assert first.run.expiry_skipped is False

    for _ in range(4):
        with respx.mock(assert_all_called=True) as mock:
            mock.get(url).mock(return_value=httpx.Response(200, json=empty_payload))
            with PoliteHttpClient(cfg) as client:
                empty_run = run_board_ingest(db_pool, board, client=client, ingest_config=cfg)
        assert empty_run.run.status == "success"
        assert empty_run.run.fetched == 0
        assert empty_run.run.expiry_skipped is True
        assert empty_run.run.expired == 0
        assert empty_run.expiry is not None
        assert empty_run.expiry.reason == "below_min_fetch_ratio"
        assert empty_run.expiry.previous_fetched == 5

    with db_pool.connection() as conn:
        rows = conn.execute("SELECT status, missing_runs FROM postings ORDER BY external_id").fetchall()
    assert rows == [("active", 0)] * 5


def test_repeated_40_percent_fetches_do_not_poison_baseline_or_expire(
    db_pool: ConnectionPool[Connection[TupleRow]],
) -> None:
    ten_jobs = _greenhouse_payload_subset(10)
    four_jobs = _greenhouse_payload_subset(4)
    board = BoardConfig(kind="greenhouse", slug="examplecorp", name="Examplecorp")
    url = "https://boards-api.greenhouse.io/v1/boards/examplecorp/jobs?content=true"
    cfg = _fast_ingest_config()

    with respx.mock(assert_all_called=True) as mock:
        mock.get(url).mock(return_value=httpx.Response(200, json=ten_jobs))
        with PoliteHttpClient(cfg) as client:
            first = run_board_ingest(db_pool, board, client=client, ingest_config=cfg)
    assert first.run.status == "success"
    assert first.run.inserted == 10
    assert first.run.expiry_skipped is False

    for _ in range(4):
        with respx.mock(assert_all_called=True) as mock:
            mock.get(url).mock(return_value=httpx.Response(200, json=four_jobs))
            with PoliteHttpClient(cfg) as client:
                shrunk_run = run_board_ingest(db_pool, board, client=client, ingest_config=cfg)
        assert shrunk_run.run.status == "success"
        assert shrunk_run.run.fetched == 4
        assert shrunk_run.run.expiry_skipped is True
        assert shrunk_run.run.expired == 0
        assert shrunk_run.expiry is not None
        assert shrunk_run.expiry.reason == "below_min_fetch_ratio"
        assert shrunk_run.expiry.previous_fetched == 10

    with db_pool.connection() as conn:
        rows = conn.execute("SELECT status, missing_runs FROM postings ORDER BY external_id").fetchall()
    assert rows == [("active", 0)] * 10


def test_empty_fetch_after_partial_run_without_trusted_baseline_does_not_expire(
    db_pool: ConnectionPool[Connection[TupleRow]],
) -> None:
    class _SwitchableAdapter:
        kind = "switchable"

        def __init__(self) -> None:
            self.return_empty = False

        def fetch_board(self, board: BoardConfig, client: PoliteHttpClient) -> list[RawPosting]:
            if self.return_empty:
                del client
                return []
            return _PartialNormalizationAdapter().fetch_board(board, client)

    adapter = _SwitchableAdapter()
    registry = create_default_registry()
    registry.register(adapter)
    board = BoardConfig(kind="switchable", slug="partial-then-empty", name="Partial Co")
    cfg = _fast_ingest_config()

    with PoliteHttpClient(cfg) as client:
        partial_run = run_board_ingest(db_pool, board, client=client, registry=registry, ingest_config=cfg)
    assert partial_run.run.status == "partial"
    assert partial_run.run.inserted == 1
    assert partial_run.run.expiry_skipped is True

    adapter.return_empty = True
    for _ in range(3):
        with PoliteHttpClient(cfg) as client:
            empty_run = run_board_ingest(db_pool, board, client=client, registry=registry, ingest_config=cfg)
        assert empty_run.run.status == "success"
        assert empty_run.run.fetched == 0
        assert empty_run.run.expiry_skipped is True
        assert empty_run.run.expired == 0
        assert empty_run.expiry is not None
        assert empty_run.expiry.reason == "empty_fetch"

    with db_pool.connection() as conn:
        rows = conn.execute("SELECT external_id, status, missing_runs FROM postings").fetchall()
    assert rows == [("ok-1", "active", 0)]


def test_duplicate_external_id_in_single_fetch_is_deduped_and_idempotent(
    db_pool: ConnectionPool[Connection[TupleRow]],
) -> None:
    class _DuplicateIdAdapter:
        kind = "dupid"

        def fetch_board(self, board: BoardConfig, client: PoliteHttpClient) -> list[RawPosting]:
            del client
            return [
                RawPosting(
                    external_id="dup-1",
                    url=f"https://example.invalid/{board.slug}/dup-1",
                    title="SYNTHETIC Duplicate Role",
                    company=board.name,
                    description="SYNTHETIC first version of description.",
                ),
                RawPosting(
                    external_id="dup-1",
                    url=f"https://example.invalid/{board.slug}/dup-1",
                    title="SYNTHETIC Duplicate Role",
                    company=board.name,
                    description="SYNTHETIC second version of description.",
                ),
            ]

    registry = create_default_registry()
    registry.register(_DuplicateIdAdapter())
    board = BoardConfig(kind="dupid", slug="dupco", name="Dup Co")
    cfg = _fast_ingest_config()

    with PoliteHttpClient(cfg) as client:
        first = run_board_ingest(db_pool, board, client=client, registry=registry, ingest_config=cfg)
    assert first.run.status == "success"
    assert first.run.inserted == 1
    assert first.run.changed == 0
    assert first.jobs_enqueued == 2

    with PoliteHttpClient(cfg) as client:
        second = run_board_ingest(db_pool, board, client=client, registry=registry, ingest_config=cfg)
    assert second.run.status == "success"
    assert second.run.inserted == 0
    assert second.run.changed == 0
    assert second.jobs_enqueued == 0


def test_ensure_source_error_does_not_stop_later_boards(
    db_pool: ConnectionPool[Connection[TupleRow]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import jobmatch.ingest.runs as runs_module

    real_ensure_source = runs_module.ensure_source

    def flaky_ensure_source(conn: Connection[TupleRow], board: BoardConfig) -> int:
        if board.slug == "broken-db":
            raise RuntimeError("SYNTHETIC ensure_source failure")
        return real_ensure_source(conn, board)

    monkeypatch.setattr(runs_module, "ensure_source", flaky_ensure_source)

    gh_payload = _load_json("greenhouse.json")
    gh_url = "https://boards-api.greenhouse.io/v1/boards/examplecorp/jobs?content=true"
    cfg = _fast_ingest_config()
    boards = [
        BoardConfig(kind="greenhouse", slug="broken-db", name="Broken DB Co"),
        BoardConfig(kind="greenhouse", slug="examplecorp", name="Examplecorp"),
    ]

    with respx.mock(assert_all_called=True) as mock:
        mock.get(gh_url).mock(return_value=httpx.Response(200, json=gh_payload))
        with PoliteHttpClient(cfg) as client:
            reports = run_boards_ingest(db_pool, boards, client=client, ingest_config=cfg)

    assert len(reports) == 1
    assert reports[0].board.slug == "examplecorp"
    assert reports[0].run.status == "success"
    assert reports[0].run.inserted == 2


class _ScriptedAdapter:
    """Returns `valid` well-formed postings plus `bad` that fail normalisation, set per run."""

    kind = "scripted"

    def __init__(self) -> None:
        self.valid = 0
        self.bad = 0

    def fetch_board(self, board: BoardConfig, client: PoliteHttpClient) -> list[RawPosting]:
        del client
        postings = [
            RawPosting(
                external_id=f"ok-{idx}",
                url=f"https://example.invalid/{board.slug}/ok-{idx}",
                title=f"SYNTHETIC Role {idx}",
                company=board.name,
                description=f"SYNTHETIC posting text number {idx}.",
            )
            for idx in range(self.valid)
        ]
        postings.extend(
            RawPosting(
                external_id=f"bad-{idx}",
                url=f"https://example.invalid/{board.slug}/bad-{idx}",
                title="<b> </b>",
                company=board.name,
                description="SYNTHETIC posting whose title is empty after HTML stripping.",
            )
            for idx in range(self.bad)
        )
        return postings


def _scripted_run(
    db_pool: ConnectionPool[Connection[TupleRow]],
    adapter: _ScriptedAdapter,
    *,
    valid: int,
    bad: int,
) -> BoardRunReport:
    registry = create_default_registry()
    registry.register(adapter)
    board = BoardConfig(kind="scripted", slug="scripted-co", name="Scripted Co")
    cfg = _fast_ingest_config()
    adapter.valid = valid
    adapter.bad = bad
    with PoliteHttpClient(cfg) as client:
        return run_board_ingest(db_pool, board, client=client, registry=registry, ingest_config=cfg)


def _status_counts(db_pool: ConnectionPool[Connection[TupleRow]]) -> dict[str, int]:
    with db_pool.connection() as conn:
        rows = conn.execute("SELECT status, count(*) FROM postings GROUP BY status").fetchall()
    return {str(status): int(count) for status, count in rows}


def test_tiny_success_runs_after_only_partial_runs_expire_nothing(
    db_pool: ConnectionPool[Connection[TupleRow]],
) -> None:
    # Regression: with no trusted baseline the gate used to wave expiry through and lose 9 of 10.
    adapter = _ScriptedAdapter()
    for _ in range(2):
        partial = _scripted_run(db_pool, adapter, valid=10, bad=1)
        assert partial.run.status == "partial"
        assert partial.run.expiry_skipped is True
    assert _status_counts(db_pool) == {"active": 10}

    for _ in range(2):
        tiny = _scripted_run(db_pool, adapter, valid=1, bad=0)
        assert tiny.run.status == "success"
        assert tiny.run.expiry_skipped is True
        assert tiny.run.expired == 0
        assert tiny.expiry is not None
        assert tiny.expiry.reason == "below_min_fetch_ratio"
        assert tiny.expiry.previous_fetched is None
        assert tiny.expiry.active_before == 10
        assert tiny.expiry.min_required_fetched == 5

    with db_pool.connection() as conn:
        rows = conn.execute("SELECT status, missing_runs FROM postings").fetchall()
    assert rows == [("active", 0)] * 10

    # A believable full listing afterwards is trusted and expiry proceeds normally.
    full = _scripted_run(db_pool, adapter, valid=9, bad=0)
    assert full.run.status == "success"
    assert full.run.expiry_skipped is False
    assert full.expiry is not None and full.expiry.reason == "applied"
    with db_pool.connection() as conn:
        missing = conn.execute(
            "SELECT external_id, status, missing_runs FROM postings WHERE missing_runs > 0"
        ).fetchall()
    assert missing == [("ok-9", "active", 1)]


def test_tiny_success_after_growth_through_partial_runs_expires_nothing(
    db_pool: ConnectionPool[Connection[TupleRow]],
) -> None:
    # A small trusted baseline must not vouch for a board that has since grown through partial runs.
    adapter = _ScriptedAdapter()
    first = _scripted_run(db_pool, adapter, valid=2, bad=0)
    assert first.run.status == "success" and first.run.expiry_skipped is False

    grown = _scripted_run(db_pool, adapter, valid=10, bad=1)
    assert grown.run.status == "partial"
    assert _status_counts(db_pool) == {"active": 10}

    for _ in range(2):
        tiny = _scripted_run(db_pool, adapter, valid=2, bad=0)
        assert tiny.run.status == "success"
        assert tiny.run.expiry_skipped is True
        assert tiny.expiry is not None
        assert tiny.expiry.previous_fetched == 2
        assert tiny.expiry.active_before == 10
        assert tiny.expiry.reason == "below_min_fetch_ratio"
    assert _status_counts(db_pool) == {"active": 10}


def test_expiry_gate_counts_distinct_postings_not_duplicates(
    db_pool: ConnectionPool[Connection[TupleRow]],
) -> None:
    class _DuplicatingAdapter(_ScriptedAdapter):
        kind = "duplicating"

        def __init__(self) -> None:
            super().__init__()
            self.copies = 1

        def fetch_board(self, board: BoardConfig, client: PoliteHttpClient) -> list[RawPosting]:
            return super().fetch_board(board, client) * self.copies

    adapter = _DuplicatingAdapter()
    registry = create_default_registry()
    registry.register(adapter)
    board = BoardConfig(kind="duplicating", slug="dup-co", name="Dup Co")
    cfg = _fast_ingest_config()

    def run(valid: int, copies: int) -> BoardRunReport:
        adapter.valid = valid
        adapter.copies = copies
        with PoliteHttpClient(cfg) as client:
            return run_board_ingest(db_pool, board, client=client, registry=registry, ingest_config=cfg)

    assert run(10, 1).run.expiry_skipped is False
    # 4 distinct postings listed 3 times each: 12 raw rows, but only 4 of 10 jobs are really there.
    for _ in range(2):
        shrunk = run(4, 3)
        assert shrunk.run.fetched == 12
        assert shrunk.run.expiry_skipped is True
        assert shrunk.expiry is not None and shrunk.expiry.reason == "below_min_fetch_ratio"
    assert _status_counts(db_pool) == {"active": 10}
