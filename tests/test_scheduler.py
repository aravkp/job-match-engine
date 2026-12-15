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

from jobmatch.config import QueueConfig, load_boards, load_limits
from jobmatch.ingest.adapters.base import BoardConfig
from jobmatch.ingest.http import PoliteHttpClient
from jobmatch.ingest.runs import ensure_source
from jobmatch.models.posting import NormalizedPosting, RawPosting
from jobmatch.queue.schedule import (
    INGEST_ADVISORY_LOCK_KEY,
    CronSchedule,
    DailyScheduler,
    get_last_ingest_attempt_at,
    get_last_successful_ingest_at,
    trigger_ingest,
)
from jobmatch.worker import HandlerRegistry, Worker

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
    # Last successful run was Dec 14; Dec 15 was missed (the worker was down, so no attempt at all).
    with db_pool.connection() as conn, conn.transaction():
        _seed_source_run(conn, started_at=datetime(2026, 12, 14, 1, 17, 0, tzinfo=UTC), status="success")
        assert get_last_successful_ingest_at(conn) == datetime(2026, 12, 14, 1, 17, 0, tzinfo=UTC)
        assert get_last_ingest_attempt_at(conn) == datetime(2026, 12, 14, 1, 17, 0, tzinfo=UTC)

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


@pytest.mark.parametrize("bad_status", ["partial", "failed"])
def test_attempted_but_unsuccessful_day_keeps_configured_time(
    db_pool: ConnectionPool[Connection[TupleRow]],
    bad_status: str,
) -> None:
    # Regression: a partial or failed day used to count as missed, so every later run moved to 00:00 UTC.
    with db_pool.connection() as conn, conn.transaction():
        _seed_source_run(conn, started_at=datetime(2026, 12, 14, 1, 17, 0, tzinfo=UTC), status="success")

    clock = FakeClock(datetime(2026, 12, 15, 0, 0, 0, tzinfo=UTC))
    scheduler = DailyScheduler("17 1 * * *", clock=clock)
    runs: list[datetime] = []

    def _unsuccessful_run() -> bool:
        runs.append(clock())
        with db_pool.connection() as conn, conn.transaction():
            _seed_source_run(conn, started_at=clock(), status=bad_status)
        return False

    end = datetime(2026, 12, 22, 0, 0, 0, tzinfo=UTC)
    while clock.now < end:
        scheduler.run_if_due(db_pool, _unsuccessful_run)
        clock.advance(timedelta(minutes=1))

    assert runs == [datetime(2026, 12, day, 1, 17, 0, tzinfo=UTC) for day in range(15, 22)]

    # A restart just after midnight following an unsuccessful day does not run early either.
    clock.now = datetime(2026, 12, 22, 0, 5, 0, tzinfo=UTC)
    assert DailyScheduler("17 1 * * *", clock=clock).run_if_due(db_pool, _unsuccessful_run) is False
    clock.now = datetime(2026, 12, 22, 1, 17, 0, tzinfo=UTC)
    assert DailyScheduler("17 1 * * *", clock=clock).run_if_due(db_pool, _unsuccessful_run) is True


def test_unsuccessful_day_then_missed_day_still_catches_up_at_once(
    db_pool: ConnectionPool[Connection[TupleRow]],
) -> None:
    # Dec 15 was attempted (partial); the worker was then down for all of Dec 16, so Dec 16 is missed.
    with db_pool.connection() as conn, conn.transaction():
        _seed_source_run(conn, started_at=datetime(2026, 12, 14, 1, 17, 0, tzinfo=UTC), status="success")
        _seed_source_run(conn, started_at=datetime(2026, 12, 15, 1, 17, 0, tzinfo=UTC), status="partial")

    clock = FakeClock(datetime(2026, 12, 17, 0, 5, 0, tzinfo=UTC))
    scheduler = DailyScheduler("17 1 * * *", clock=clock)
    runs: list[datetime] = []

    def _run() -> None:
        runs.append(clock())
        with db_pool.connection() as conn, conn.transaction():
            _seed_source_run(conn, started_at=clock(), status="success")

    assert scheduler.run_if_due(db_pool, _run) is True
    clock.now = datetime(2026, 12, 17, 1, 17, 0, tzinfo=UTC)
    assert scheduler.run_if_due(db_pool, _run) is False
    assert runs == [datetime(2026, 12, 17, 0, 5, 0, tzinfo=UTC)]


def test_only_if_is_rechecked_under_the_advisory_lock(
    db_pool: ConnectionPool[Connection[TupleRow]],
) -> None:
    # Two schedulers can both see the day as due before either takes the lock; the one that gets the
    # lock second must re-check under it and skip, without fetching and without recording an attempt.
    with db_pool.connection() as conn, conn.transaction():
        _seed_source_run(conn, started_at=datetime(2026, 12, 15, 1, 17, 0, tzinfo=UTC), status="success")

    clock = FakeClock(datetime(2026, 12, 16, 1, 17, 0, tzinfo=UTC))
    first = DailyScheduler("17 1 * * *", clock=clock)
    second = DailyScheduler("17 1 * * *", clock=clock)
    with db_pool.connection() as conn:
        assert first.is_due(conn) is True
        assert second.is_due(conn) is True

    # The first scheduler's run lands in source_runs before the second takes the lock.
    with db_pool.connection() as conn, conn.transaction():
        _seed_source_run(conn, started_at=clock(), status="success")

    boards = [BoardConfig(kind="greenhouse", slug="examplecorp", name="Examplecorp")]
    with respx.mock(assert_all_called=False) as mock_router:
        route = mock_router.get("https://boards-api.greenhouse.io/v1/boards/examplecorp/jobs?content=true").mock(
            return_value=httpx.Response(500)
        )
        with PoliteHttpClient(sleep=lambda _: None) as client:
            result = trigger_ingest(db_pool, boards=boards, client=client, clock=clock, only_if=second.is_due)
    assert result.status == "skipped_not_due"
    assert route.call_count == 0
    with db_pool.connection() as conn:
        count = conn.execute("SELECT count(*) FROM source_runs").fetchone()
        assert count == (2,)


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


def test_failed_ingest_does_not_retry_storm_same_day_or_across_restarts(
    db_pool: ConnectionPool[Connection[TupleRow]],
    tmp_path: Path,
) -> None:
    boards = [BoardConfig(kind="greenhouse", slug="examplecorp", name="Examplecorp")]
    clock = FakeClock(datetime(2026, 12, 16, 1, 17, 0, tzinfo=UTC))
    scheduler = DailyScheduler("17 1 * * *", clock=clock)

    def _advance_sleep(seconds: float) -> None:
        clock.advance(timedelta(seconds=seconds))

    with respx.mock(assert_all_called=True) as mock_router:
        route = mock_router.get("https://boards-api.greenhouse.io/v1/boards/examplecorp/jobs?content=true").mock(
            return_value=httpx.Response(404)
        )
        with PoliteHttpClient(sleep=lambda _: None) as client:
            worker = Worker(
                db_pool,
                registry=HandlerRegistry(),
                worker_id="storm-test-worker",
                kinds=(),
                queue_config=QueueConfig(poll_interval_seconds=5.0),
                clock=clock,
                scheduler=scheduler,
                ingest_runner=lambda: trigger_ingest(db_pool, boards=boards, client=client, clock=clock),
                sleep_fn=_advance_sleep,
            )
            worker.run(max_cycles=121, install_signals=False)

    assert route.call_count == 1
    with db_pool.connection() as conn:
        rows = conn.execute("SELECT status, started_at FROM source_runs ORDER BY id").fetchall()
        assert len(rows) == 1
        assert rows[0][0] == "failed"
        assert get_last_ingest_attempt_at(conn) == datetime(2026, 12, 16, 1, 17, 0, tzinfo=UTC)
        assert get_last_successful_ingest_at(conn) is None

    # A restarted scheduler on the same UTC day still sees the failed attempt and does not re-fetch.
    clock.now = datetime(2026, 12, 16, 9, 0, 0, tzinfo=UTC)
    restarted = DailyScheduler("17 1 * * *", clock=clock)
    assert restarted.run_if_due(db_pool, lambda: pytest.fail("must not re-run on same day")) is False


def test_missing_boards_yaml_does_not_retry_storm_in_worker(
    db_pool: ConnectionPool[Connection[TupleRow]],
    tmp_path: Path,
) -> None:
    missing_boards_calls = 0
    clock_missing = FakeClock(datetime(2026, 12, 16, 1, 17, 0, tzinfo=UTC))

    def _advance_sleep(seconds: float) -> None:
        clock_missing.advance(timedelta(seconds=seconds))

    def _run_missing_boards() -> object:
        nonlocal missing_boards_calls
        missing_boards_calls += 1
        return trigger_ingest(db_pool, boards_path=tmp_path / "missing_boards.yaml", clock=clock_missing)

    worker_missing = Worker(
        db_pool,
        registry=HandlerRegistry(),
        worker_id="missing-boards-worker",
        kinds=(),
        queue_config=QueueConfig(poll_interval_seconds=5.0),
        clock=clock_missing,
        scheduler=DailyScheduler("17 1 * * *", clock=clock_missing),
        ingest_runner=_run_missing_boards,
        sleep_fn=_advance_sleep,
    )
    worker_missing.run(max_cycles=121, install_signals=False)
    assert missing_boards_calls == 1


def test_partial_ingest_does_not_refetch_same_day_after_restart(
    db_pool: ConnectionPool[Connection[TupleRow]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    payload = json.loads((FIXTURES_DIR / "greenhouse.json").read_text(encoding="utf-8"))
    boards = [BoardConfig(kind="greenhouse", slug="examplecorp", name="Examplecorp")]

    with db_pool.connection() as conn, conn.transaction():
        _seed_source_run(conn, started_at=datetime(2026, 12, 15, 1, 17, 0, tzinfo=UTC), status="success")

    from jobmatch.ingest import runs as ingest_runs

    real_normalize_batch = ingest_runs._normalize_batch

    def _partial_normalize_batch(raw_postings: list[RawPosting]) -> tuple[list[NormalizedPosting], list[str]]:
        normalized, errors = real_normalize_batch(raw_postings)
        return normalized, [*errors, "ValueError"]

    monkeypatch.setattr(ingest_runs, "_normalize_batch", _partial_normalize_batch)

    clock = FakeClock(datetime(2026, 12, 16, 1, 17, 0, tzinfo=UTC))
    scheduler = DailyScheduler("17 1 * * *", clock=clock)
    with respx.mock(assert_all_called=True) as mock_router:
        route = mock_router.get("https://boards-api.greenhouse.io/v1/boards/examplecorp/jobs?content=true").mock(
            return_value=httpx.Response(200, json=payload)
        )
        with PoliteHttpClient(sleep=lambda _: None) as client:
            did_run = scheduler.run_if_due(
                db_pool,
                lambda: trigger_ingest(db_pool, boards=boards, client=client, clock=clock),
            )
            assert did_run is True
            assert route.call_count == 1

            # Fresh scheduler instances later on the same UTC day must NOT re-ingest after a partial run.
            for hour in (3, 9, 15):
                clock.now = datetime(2026, 12, 16, hour, 0, 0, tzinfo=UTC)
                restarted = DailyScheduler("17 1 * * *", clock=clock)
                assert (
                    restarted.run_if_due(
                        db_pool,
                        lambda: trigger_ingest(db_pool, boards=boards, client=client, clock=clock),
                    )
                    is False
                )

    with db_pool.connection() as conn:
        dec16_runs = conn.execute(
            "SELECT status FROM source_runs WHERE started_at >= '2026-12-16T00:00:00Z' ORDER BY id"
        ).fetchall()
        assert dec16_runs == [("partial",)]
