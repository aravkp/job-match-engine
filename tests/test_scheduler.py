"""Tests for daily UTC cron scheduling, missed-day catch-up, and manual ingest trigger."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import httpx
import pytest
import respx
from psycopg import Connection
from psycopg.rows import TupleRow
from psycopg_pool import ConnectionPool

from jobmatch.config import load_boards, load_limits
from jobmatch.ingest.adapters.base import BoardConfig
from jobmatch.ingest.http import PoliteHttpClient
from jobmatch.ingest.runs import ensure_source
from jobmatch.queue.schedule import (
    INGEST_ADVISORY_LOCK_KEY,
    CronSchedule,
    DailyScheduler,
    get_last_successful_ingest_at,
    trigger_ingest,
)

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures" / "adapters"


class FakeClock:
    """Mutable UTC clock for deterministic scheduler tests."""

    def __init__(self, initial: datetime) -> None:
        self.now = initial

    def __call__(self) -> datetime:
        return self.now

    def advance(self, delta: timedelta) -> datetime:
        self.now = self.now + delta
        return self.now


def _seed_source_run(
    conn: Connection[TupleRow],
    *,
    started_at: datetime,
    status: str = "success",
    slug: str = "examplecorp",
) -> None:
    source_id = ensure_source(conn, BoardConfig(kind="greenhouse", slug=slug, name="Examplecorp"))
    conn.execute(
        """
        INSERT INTO source_runs (
            source_id, started_at, finished_at, status, fetched, inserted, changed, expired, expiry_skipped
        )
        VALUES (%s, %s, %s, %s, 5, 5, 0, 0, false)
        """,
        (source_id, started_at, started_at + timedelta(seconds=5), status),
    )


def test_cron_schedule_parses_and_computes_slots() -> None:
    cron = CronSchedule("17 1 * * *")
    assert cron.matches(datetime(2026, 12, 16, 1, 17, 42, tzinfo=UTC)) is True
    assert cron.matches(datetime(2026, 12, 16, 1, 18, 0, tzinfo=UTC)) is False

    assert cron.latest_occurrence_at_or_before(datetime(2026, 12, 16, 1, 16, 59, tzinfo=UTC)) == datetime(
        2026, 12, 15, 1, 17, 0, tzinfo=UTC
    )
    assert cron.latest_occurrence_at_or_before(datetime(2026, 12, 16, 1, 17, 30, tzinfo=UTC)) == datetime(
        2026, 12, 16, 1, 17, 0, tzinfo=UTC
    )
    assert cron.next_occurrence_after(datetime(2026, 12, 16, 1, 17, 0, tzinfo=UTC)) == datetime(
        2026, 12, 17, 1, 17, 0, tzinfo=UTC
    )

    sunday_cron = CronSchedule("0 3 * * 7")
    assert sunday_cron.matches_date(datetime(2026, 12, 20, tzinfo=UTC).date()) is True  # Sunday
    assert sunday_cron.matches_date(datetime(2026, 12, 21, tzinfo=UTC).date()) is False  # Monday

    with pytest.raises(ValueError, match="5-field"):
        CronSchedule("17 1 * *")
    with pytest.raises(ValueError, match="bounds"):
        CronSchedule("60 1 * * *")


def test_scheduler_runs_once_a_day_at_configured_time(
    db_pool: ConnectionPool[Connection[TupleRow]],
) -> None:
    limits = load_limits()
    assert limits.ingest.daily_cron_utc == "17 1 * * *"

    clock = FakeClock(datetime(2026, 12, 16, 0, 30, 0, tzinfo=UTC))
    scheduler = DailyScheduler(limits.ingest.daily_cron_utc, clock=clock)
    runs: list[datetime] = []

    def _run() -> None:
        runs.append(clock())

    # Before 01:17 UTC: does not run.
    assert scheduler.run_if_due(db_pool, _run) is False
    clock.now = datetime(2026, 12, 16, 1, 16, 59, tzinfo=UTC)
    assert scheduler.run_if_due(db_pool, _run) is False
    assert runs == []

    # At 01:17 UTC: runs once.
    clock.now = datetime(2026, 12, 16, 1, 17, 0, tzinfo=UTC)
    assert scheduler.run_if_due(db_pool, _run) is True
    assert runs == [datetime(2026, 12, 16, 1, 17, 0, tzinfo=UTC)]

    # Later the same day: never runs twice.
    for later in (
        datetime(2026, 12, 16, 1, 17, 30, tzinfo=UTC),
        datetime(2026, 12, 16, 1, 18, 0, tzinfo=UTC),
        datetime(2026, 12, 16, 23, 59, 0, tzinfo=UTC),
    ):
        clock.now = later
        assert scheduler.run_if_due(db_pool, _run) is False
    assert len(runs) == 1

    # Next day before 01:17: waits; at 01:17: runs once.
    clock.now = datetime(2026, 12, 17, 1, 16, 0, tzinfo=UTC)
    assert scheduler.run_if_due(db_pool, _run) is False
    clock.now = datetime(2026, 12, 17, 1, 17, 0, tzinfo=UTC)
    assert scheduler.run_if_due(db_pool, _run) is True
    assert len(runs) == 2


def test_scheduler_catches_up_immediately_after_missed_day_and_never_twice_same_day(
    db_pool: ConnectionPool[Connection[TupleRow]],
) -> None:
    # Last successful run was Dec 14; Dec 15 was missed.
    with db_pool.connection() as conn, conn.transaction():
        _seed_source_run(conn, started_at=datetime(2026, 12, 14, 1, 17, 0, tzinfo=UTC), status="success")
        # A failed run on Dec 15 must NOT suppress catch-up.
        _seed_source_run(conn, started_at=datetime(2026, 12, 15, 1, 17, 0, tzinfo=UTC), status="failed")
        assert get_last_successful_ingest_at(conn) == datetime(2026, 12, 14, 1, 17, 0, tzinfo=UTC)

    # Start worker on Dec 16 at 00:10 UTC (before 01:17 UTC). Should catch up at once!
    clock = FakeClock(datetime(2026, 12, 16, 0, 10, 0, tzinfo=UTC))
    scheduler = DailyScheduler("17 1 * * *", clock=clock)
    runs: list[datetime] = []

    def _catch_up_run() -> None:
        runs.append(clock())
        with db_pool.connection() as conn, conn.transaction():
            _seed_source_run(conn, started_at=clock(), status="success")

    assert scheduler.run_if_due(db_pool, _catch_up_run) is True
    assert runs == [datetime(2026, 12, 16, 0, 10, 0, tzinfo=UTC)]

    # Later on Dec 16 (including at 01:17 UTC and across a fresh scheduler restart): never runs twice!
    clock.now = datetime(2026, 12, 16, 1, 17, 0, tzinfo=UTC)
    assert scheduler.run_if_due(db_pool, _catch_up_run) is False

    restarted_scheduler = DailyScheduler("17 1 * * *", clock=clock)
    assert restarted_scheduler.run_if_due(db_pool, _catch_up_run) is False
    assert len(runs) == 1

    # Next day BEFORE 01:17 (Dec 17 00:30): yesterday (Dec 16) did run at 00:10, so no catch-up needed.
    clock.now = datetime(2026, 12, 17, 0, 30, 0, tzinfo=UTC)
    restarted_day2 = DailyScheduler("17 1 * * *", clock=clock)
    assert restarted_day2.run_if_due(db_pool, _catch_up_run) is False

    # At Dec 17 01:17: runs normally.
    clock.now = datetime(2026, 12, 17, 1, 17, 0, tzinfo=UTC)
    assert restarted_day2.run_if_due(db_pool, _catch_up_run) is True
    assert len(runs) == 2


def test_scheduler_never_runs_twice_after_manual_trigger_same_day(
    db_pool: ConnectionPool[Connection[TupleRow]],
) -> None:
    payload = json.loads((FIXTURES_DIR / "greenhouse.json").read_text(encoding="utf-8"))
    boards = [BoardConfig(kind="greenhouse", slug="examplecorp", name="Examplecorp")]

    clock = FakeClock(datetime(2026, 12, 16, 0, 20, 0, tzinfo=UTC))
    with respx.mock(assert_all_called=True) as mock_router:
        mock_router.get("https://boards-api.greenhouse.io/v1/boards/examplecorp/jobs?content=true").mock(
            return_value=httpx.Response(200, json=payload)
        )
        with PoliteHttpClient(sleep=lambda _: None) as client:
            result = trigger_ingest(db_pool, boards=boards, client=client, clock=clock)

    assert result.status == "completed"
    assert result.boards_succeeded == 1
    assert result.inserted_total == 2

    # Scheduler starting at 01:17 UTC the same day sees today's successful source_runs row and skips.
    clock.now = datetime(2026, 12, 16, 1, 17, 0, tzinfo=UTC)
    scheduler = DailyScheduler("17 1 * * *", clock=clock)
    called = False

    def _should_not_run() -> None:
        nonlocal called
        called = True

    assert scheduler.run_if_due(db_pool, _should_not_run) is False
    assert called is False


def test_trigger_ingest_respects_advisory_lock(
    db_pool: ConnectionPool[Connection[TupleRow]],
) -> None:
    boards = [BoardConfig(kind="greenhouse", slug="examplecorp", name="Examplecorp")]

    with db_pool.connection() as holder:
        holder.autocommit = True
        row = holder.execute("SELECT pg_try_advisory_lock(%s)", (INGEST_ADVISORY_LOCK_KEY,)).fetchone()
        assert row == (True,)
        try:
            skipped = trigger_ingest(db_pool, boards=boards)
            assert skipped.status == "skipped_locked"
            assert skipped.boards_attempted == 0
        finally:
            holder.execute("SELECT pg_advisory_unlock(%s)", (INGEST_ADVISORY_LOCK_KEY,))
            holder.autocommit = False


def test_load_boards_parses_yaml_and_reports_missing_file(tmp_path: Path) -> None:
    missing = tmp_path / "boards.yaml"
    with pytest.raises(FileNotFoundError, match="boards.yaml"):
        load_boards(missing)

    boards_file = tmp_path / "boards.yaml"
    boards_file.write_text(
        """
greenhouse:
  - {token: examplecorp, name: Examplecorp, hires_in_india: true}
lever:
  - {token: acme, name: Acme Labs, region: eu, enabled: false}
""",
        encoding="utf-8",
    )
    loaded = load_boards(boards_file)
    assert len(loaded) == 2
    assert loaded[0].kind == "greenhouse"
    assert loaded[0].slug == "examplecorp"
    assert loaded[0].hires_in_india is True
    assert loaded[1].kind == "lever"
    assert loaded[1].region == "eu"
    assert loaded[1].enabled is False
