"""Tests for jobmatch.worker: handler registry, consumer loop, backoff, and SIGTERM shutdown."""

from __future__ import annotations

import os
import signal
import threading
from datetime import UTC, datetime, timedelta

import psycopg
import pytest
from psycopg import Connection
from psycopg.rows import TupleRow
from psycopg_pool import ConnectionPool

from jobmatch.config import QueueConfig, load_limits
from jobmatch.ingest.adapters.base import BoardConfig
from jobmatch.ingest.runs import ensure_source
from jobmatch.queue import ClaimedJob, DailyScheduler, FailureOutcome, claim_jobs, enqueue_job, fail_job, get_job
from jobmatch.worker import (
    DEFAULT_JOB_KINDS,
    HandlerRegistry,
    UnknownJobKindError,
    Worker,
    create_default_handler_registry,
)


class FakeClock:
    """Mutable UTC clock for deterministic worker tests."""

    def __init__(self, initial: datetime) -> None:
        self.now = initial

    def __call__(self) -> datetime:
        return self.now

    def advance(self, delta: timedelta) -> datetime:
        self.now = self.now + delta
        return self.now


def test_handler_registry_has_default_kinds_and_validates_registrations() -> None:
    registry = create_default_handler_registry()
    assert set(registry.kinds()) == set(DEFAULT_JOB_KINDS) == {"embed", "extract", "dedup"}

    with pytest.raises(ValueError, match="already registered"):
        registry.register("embed", lambda conn, job: None)

    registry.register("embed", lambda conn, job: None, replace=True)
    with pytest.raises(UnknownJobKindError):
        registry.get("nonexistent")


def test_default_registry_builds_no_llm_client_while_every_llm_field_is_off(monkeypatch: pytest.MonkeyPatch) -> None:
    built: list[object] = []
    monkeypatch.setattr("jobmatch.worker.build_llm_client", lambda **kwargs: built.append(kwargs))
    limits = load_limits()
    assert not limits.extraction.llm_fields_enabled.any_enabled()
    create_default_handler_registry()
    assert built == []

    flags = limits.extraction.llm_fields_enabled.model_copy(update={"seniority": True})
    enabled = limits.model_copy(
        update={"extraction": limits.extraction.model_copy(update={"llm_fields_enabled": flags})}
    )
    monkeypatch.setattr("jobmatch.worker.load_limits", lambda: enabled)
    create_default_handler_registry()
    assert len(built) == 1


def test_worker_processes_registered_kinds_and_retries_until_dead_letter(
    db_pool: ConnectionPool[Connection[TupleRow]],
) -> None:
    clock = FakeClock(datetime(2026, 12, 16, 3, 0, 0, tzinfo=UTC))
    handled: list[tuple[str, int]] = []
    registry = HandlerRegistry()

    def _ok_handler(kind: str) -> None:
        del kind

    def _handle_embed(conn: Connection[TupleRow], job: ClaimedJob) -> None:
        del conn
        handled.append(("embed", job.id))

    def _handle_dedup(conn: Connection[TupleRow], job: ClaimedJob) -> None:
        del conn
        handled.append(("dedup", job.id))

    def _always_fail_extract(conn: Connection[TupleRow], job: ClaimedJob) -> None:
        # Also test that partial DB writes inside a failed handler roll back cleanly.
        conn.execute("INSERT INTO lexeme_df (lexeme, ndoc) VALUES ('should_rollback', 1) ON CONFLICT DO NOTHING")
        raise RuntimeError(f"boom on attempt {job.attempts}")

    registry.register("embed", _handle_embed)
    registry.register("dedup", _handle_dedup)
    registry.register("extract", _always_fail_extract)

    with db_pool.connection() as conn, conn.transaction():
        embed_id = enqueue_job(conn, kind="embed", dedupe_key="e-1", run_after=clock())
        dedup_id = enqueue_job(conn, kind="dedup", dedupe_key="d-1", run_after=clock())
        extract_id = enqueue_job(conn, kind="extract", dedupe_key="x-1", run_after=clock())
        assert embed_id is not None and dedup_id is not None and extract_id is not None

    q_cfg = QueueConfig(
        max_attempts=3,
        lock_timeout_seconds=900,
        base_backoff_seconds=10.0,
        max_backoff_seconds=60.0,
        poll_interval_seconds=0.0,
        batch_size=10,
    )
    worker = Worker(
        db_pool,
        registry=registry,
        worker_id="test-worker",
        queue_config=q_cfg,
        max_attempts_by_kind={"extract": 2},
        clock=clock,
    )

    # Cycle 1: embed & dedup succeed; extract fails attempt 1 -> queued with +10s backoff.
    assert worker.run_once() == 3
    assert set(handled) == {("embed", embed_id), ("dedup", dedup_id)}

    with db_pool.connection() as conn:
        embed_rec = get_job(conn, embed_id)
        dedup_rec = get_job(conn, dedup_id)
        assert embed_rec is not None and embed_rec.status == "done"
        assert dedup_rec is not None and dedup_rec.status == "done"
        ex_1 = get_job(conn, extract_id)
        assert ex_1 is not None
        assert ex_1.status == "queued"
        assert ex_1.attempts == 1
        assert ex_1.run_after == clock() + timedelta(seconds=10)
        rollback_check = conn.execute("SELECT count(*) FROM lexeme_df WHERE lexeme = 'should_rollback'").fetchone()
        assert rollback_check == (0,)

    # Before backoff expires: nothing claimed.
    clock.advance(timedelta(seconds=9))
    assert worker.run_once() == 0

    # At +10s: attempt 2 fails -> dead-lettered because max_attempts_by_kind["extract"] == 2.
    clock.advance(timedelta(seconds=1))
    assert worker.run_once() == 1
    with db_pool.connection() as conn:
        ex_2 = get_job(conn, extract_id)
        assert ex_2 is not None
        assert ex_2.status == "dead"
        assert ex_2.attempts == 2
        assert ex_2.locked_at is None
        assert ex_2.locked_by is None


def test_sigterm_graceful_shutdown_leaves_no_claimed_job_locked(
    db_pool: ConnectionPool[Connection[TupleRow]],
) -> None:
    with db_pool.connection() as conn, conn.transaction():
        job_ids = [enqueue_job(conn, kind="embed", dedupe_key=f"sigterm-{i}", payload={"i": i}) for i in range(3)]
    assert all(jid is not None for jid in job_ids)
    j1, j2, j3 = (jid for jid in job_ids if jid is not None)

    started_first = threading.Event()
    proceed_first = threading.Event()
    processed_ids: list[int] = []

    def _slow_embed(conn: Connection[TupleRow], job: ClaimedJob) -> None:
        del conn
        processed_ids.append(job.id)
        if job.id == j1:
            started_first.set()
            assert proceed_first.wait(timeout=5.0)

    registry = HandlerRegistry()
    registry.register("embed", _slow_embed)
    worker = Worker(
        db_pool,
        registry=registry,
        worker_id="sigterm-worker",
        queue_config=QueueConfig(batch_size=3, poll_interval_seconds=0.05),
    )

    def _send_sigterm() -> None:
        assert started_first.wait(timeout=5.0)
        os.kill(os.getpid(), signal.SIGTERM)
        # Allow the active job to complete cleanly after SIGTERM was delivered.
        proceed_first.set()

    killer = threading.Thread(target=_send_sigterm)
    killer.start()
    prev_handler = signal.getsignal(signal.SIGTERM)
    try:
        worker.run(install_signals=True)
    finally:
        killer.join(timeout=5.0)
    # Signal handler must be restored after Worker.run exits.
    assert signal.getsignal(signal.SIGTERM) is prev_handler

    assert worker.stop_requested is True
    assert processed_ids == [j1]

    with db_pool.connection() as conn:
        locked_row = conn.execute(
            "SELECT count(*) FROM jobs WHERE status = 'running' OR locked_at IS NOT NULL OR locked_by IS NOT NULL"
        ).fetchone()
        assert locked_row == (0,)

        rec1 = get_job(conn, j1)
        rec2 = get_job(conn, j2)
        rec3 = get_job(conn, j3)
        assert rec1 is not None and rec1.status == "done"
        assert rec2 is not None and rec2.status == "queued" and rec2.attempts == 0
        assert rec3 is not None and rec3.status == "queued" and rec3.attempts == 0


def test_sigterm_while_idle_wakes_worker_and_base_exception_releases_active_job(
    db_pool: ConnectionPool[Connection[TupleRow]],
) -> None:
    # 1. Idle SIGTERM wakes the sleep wait immediately.
    registry = HandlerRegistry()
    registry.register("embed", lambda conn, job: None)
    idle_worker = Worker(
        db_pool,
        registry=registry,
        worker_id="idle-worker",
        queue_config=QueueConfig(poll_interval_seconds=30.0),
    )
    timer = threading.Timer(0.05, lambda: os.kill(os.getpid(), signal.SIGTERM))
    timer.start()
    try:
        idle_worker.run(install_signals=True)
    finally:
        timer.cancel()
    assert idle_worker.stop_requested is True

    # 2. If a handler exits via BaseException (e.g. KeyboardInterrupt), the active claim is still unlocked.
    with db_pool.connection() as conn, conn.transaction():
        job_id = enqueue_job(conn, kind="embed", dedupe_key="interrupt-1")
        assert job_id is not None

    def _interrupting_handler(conn: Connection[TupleRow], job: ClaimedJob) -> None:
        del conn, job
        raise KeyboardInterrupt("simulated abrupt interrupt")

    reg2 = HandlerRegistry()
    reg2.register("embed", _interrupting_handler)
    interrupt_worker = Worker(db_pool, registry=reg2, worker_id="interrupt-worker")

    with pytest.raises(KeyboardInterrupt):
        interrupt_worker.run(max_cycles=1, install_signals=False)

    with db_pool.connection() as conn:
        locked_row = conn.execute(
            "SELECT count(*) FROM jobs WHERE status = 'running' OR locked_at IS NOT NULL OR locked_by IS NOT NULL"
        ).fetchone()
        assert locked_row == (0,)
        rec = get_job(conn, job_id)
        assert rec is not None and rec.status == "queued" and rec.attempts == 0


def test_worker_runs_due_scheduler_in_loop(db_pool: ConnectionPool[Connection[TupleRow]]) -> None:
    clock = FakeClock(datetime(2026, 12, 16, 1, 17, 0, tzinfo=UTC))
    scheduler = DailyScheduler("17 1 * * *", clock=clock)
    triggered: list[datetime] = []

    def _fake_ingest() -> None:
        triggered.append(clock())
        with db_pool.connection() as conn, conn.transaction():
            source_id = ensure_source(conn, BoardConfig(kind="greenhouse", slug="examplecorp", name="Examplecorp"))
            conn.execute(
                """
                INSERT INTO source_runs (source_id, started_at, finished_at, status, fetched)
                VALUES (%s, %s, %s, 'success', 1)
                """,
                (source_id, clock(), clock()),
            )
            enqueue_job(conn, kind="extract", dedupe_key="sched-job-1", run_after=clock())

    processed: list[int] = []
    registry = HandlerRegistry()
    registry.register("extract", lambda conn, job: processed.append(job.id))

    worker = Worker(
        db_pool,
        registry=registry,
        worker_id="sched-worker",
        queue_config=QueueConfig(poll_interval_seconds=0.0),
        clock=clock,
        scheduler=scheduler,
        ingest_runner=_fake_ingest,
    )
    worker.run(max_cycles=2, install_signals=False)

    # Scheduler fired once on cycle 1 and did NOT fire again on cycle 2; worker consumed the queued job.
    assert triggered == [datetime(2026, 12, 16, 1, 17, 0, tzinfo=UTC)]
    assert len(processed) == 1


def test_lost_lock_rolls_back_handler_writes_and_skips_unowned_batch_jobs(
    migrated_db_url: str,
    db_pool: ConnectionPool[Connection[TupleRow]],
) -> None:
    with db_pool.connection() as conn, conn.transaction():
        stolen_mid_run_id = enqueue_job(conn, kind="embed", dedupe_key="lost-mid-run")
        assert stolen_mid_run_id is not None

    def _handler_loses_lock(conn: Connection[TupleRow], job: ClaimedJob) -> None:
        conn.execute("INSERT INTO lexeme_df (lexeme, ndoc) VALUES ('lost_lock_write', 1)")
        with psycopg.connect(migrated_db_url, autocommit=True) as other_conn:
            other_conn.execute("UPDATE jobs SET locked_by = 'other' WHERE id = %s", (job.id,))

    registry = HandlerRegistry()
    registry.register("embed", _handler_loses_lock)
    worker = Worker(
        db_pool,
        registry=registry,
        worker_id="worker-1",
        queue_config=QueueConfig(batch_size=1, poll_interval_seconds=0.0),
    )
    assert worker.run_once() == 0

    with db_pool.connection() as conn:
        df_row = conn.execute("SELECT count(*) FROM lexeme_df WHERE lexeme = 'lost_lock_write'").fetchone()
        assert df_row == (0,)
        job_row = get_job(conn, stolen_mid_run_id)
        assert job_row is not None
        assert job_row.status == "running"
        assert job_row.locked_by == "other"

    # Also verify a job in a claimed batch whose lock is already stolen before it starts is never executed.
    with db_pool.connection() as conn, conn.transaction():
        conn.execute("DELETE FROM jobs")
        first_id = enqueue_job(conn, kind="embed", dedupe_key="batch-1")
        second_id = enqueue_job(conn, kind="embed", dedupe_key="batch-2")
        assert first_id is not None and second_id is not None

    executed_ids: list[int] = []

    def _batch_handler(conn: Connection[TupleRow], job: ClaimedJob) -> None:
        del conn
        executed_ids.append(job.id)
        if job.id == first_id:
            with psycopg.connect(migrated_db_url, autocommit=True) as other_conn:
                other_conn.execute("UPDATE jobs SET locked_by = 'other' WHERE id = %s", (second_id,))

    reg_batch = HandlerRegistry()
    reg_batch.register("embed", _batch_handler)
    batch_worker = Worker(
        db_pool,
        registry=reg_batch,
        worker_id="worker-1",
        queue_config=QueueConfig(batch_size=2, poll_interval_seconds=0.0),
    )
    assert batch_worker.run_once() == 1
    assert executed_ids == [first_id]

    with db_pool.connection() as conn:
        rec1 = get_job(conn, first_id)
        rec2 = get_job(conn, second_id)
        assert rec1 is not None and rec1.status == "done"
        assert rec2 is not None and rec2.status == "running" and rec2.locked_by == "other"


@pytest.mark.parametrize("bad_text", ["bad model output: \x00", "bad model output: \ud800"])
def test_unstorable_error_text_still_retries_and_dead_letters_without_blocking_kind(
    db_pool: ConnectionPool[Connection[TupleRow]],
    bad_text: str,
) -> None:
    # Regression: a NUL in the handler error made recording the failure raise; the job was released
    # with its attempt refunded, so it crash-looped the worker, never dead-lettered, and blocked its kind.
    clock = FakeClock(datetime(2026, 12, 16, 3, 0, 0, tzinfo=UTC))
    poison_calls: list[int] = []
    healthy_done: list[int] = []

    def _handle_embed(conn: Connection[TupleRow], job: ClaimedJob) -> None:
        del conn
        if job.payload.get("name") == "poison":
            poison_calls.append(job.attempts)
            raise ValueError(bad_text)
        healthy_done.append(job.id)

    registry = HandlerRegistry()
    registry.register("embed", _handle_embed)
    with db_pool.connection() as conn, conn.transaction():
        poison_id = enqueue_job(conn, kind="embed", dedupe_key="poison", payload={"name": "poison"}, run_after=clock())
        healthy_id = enqueue_job(
            conn, kind="embed", dedupe_key="healthy", payload={"name": "healthy"}, run_after=clock()
        )
        assert poison_id is not None and healthy_id is not None

    q_cfg = QueueConfig(
        max_attempts=3,
        lock_timeout_seconds=900,
        base_backoff_seconds=30.0,
        max_backoff_seconds=3600.0,
        poll_interval_seconds=0.0,
        batch_size=10,
    )
    worker = Worker(db_pool, registry=registry, worker_id="w-poison", queue_config=q_cfg, clock=clock)

    worker.run(max_cycles=1, install_signals=False)
    assert healthy_done == [healthy_id]
    with db_pool.connection() as conn:
        rec = get_job(conn, poison_id)
        assert rec is not None
        assert (rec.status, rec.attempts) == ("queued", 1)
        assert rec.run_after == clock() + timedelta(seconds=30)
        assert rec.last_error == "ValueError: bad model output:"

    clock.advance(timedelta(seconds=30))
    worker.run(max_cycles=1, install_signals=False)
    with db_pool.connection() as conn:
        rec = get_job(conn, poison_id)
        assert rec is not None
        assert (rec.status, rec.attempts) == ("queued", 2)
        assert rec.run_after == clock() + timedelta(seconds=60)

    clock.advance(timedelta(seconds=60))
    worker.run(max_cycles=1, install_signals=False)
    with db_pool.connection() as conn:
        rec = get_job(conn, poison_id)
        assert rec is not None
        assert (rec.status, rec.attempts, rec.locked_by) == ("dead", 3, None)

    clock.advance(timedelta(hours=2))
    worker.run(max_cycles=1, install_signals=False)
    assert poison_calls == [1, 2, 3]


def test_failure_that_cannot_be_recorded_is_not_refunded(
    db_pool: ConnectionPool[Connection[TupleRow]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # If even the fallback write fails, the job must stay locked (not released with attempts - 1), so
    # the lock-timeout reclaim counts the attempt and a poison job still reaches max_attempts.
    import jobmatch.worker as worker_module

    clock = FakeClock(datetime(2026, 12, 16, 3, 0, 0, tzinfo=UTC))
    fail_calls: list[str] = []

    def _broken_fail_job(conn: Connection[TupleRow], job_id: int, **kwargs: object) -> None:
        del conn, job_id
        fail_calls.append(str(kwargs["error"]))
        raise psycopg.OperationalError("simulated write failure")

    monkeypatch.setattr(worker_module, "fail_job", _broken_fail_job)

    def _always_fail(conn: Connection[TupleRow], job: ClaimedJob) -> None:
        del conn, job
        raise ValueError("handler failed")

    registry = HandlerRegistry()
    registry.register("embed", _always_fail)
    with db_pool.connection() as conn, conn.transaction():
        job_id = enqueue_job(conn, kind="embed", dedupe_key="unrecordable", run_after=clock())
        assert job_id is not None

    q_cfg = QueueConfig(
        max_attempts=3,
        lock_timeout_seconds=900,
        base_backoff_seconds=30.0,
        max_backoff_seconds=3600.0,
        poll_interval_seconds=0.0,
        batch_size=10,
    )
    worker = Worker(db_pool, registry=registry, worker_id="w-unrec", queue_config=q_cfg, clock=clock)
    worker.run(max_cycles=1, install_signals=False)

    # Tried once with the real error, once with the fixed fallback text; neither raised out of run().
    assert len(fail_calls) == 2
    assert fail_calls[1] == "ValueError: error text could not be stored"
    with db_pool.connection() as conn:
        rec = get_job(conn, job_id)
        assert rec is not None
        assert (rec.status, rec.attempts, rec.locked_by) == ("running", 1, "w-unrec")

    # After the lock timeout another worker reclaims it and the attempt counts.
    clock.advance(timedelta(seconds=901))
    with db_pool.connection() as conn, conn.transaction():
        reclaimed = claim_jobs(conn, kind="embed", worker="w-other", now=clock())
    assert [(j.id, j.attempts) for j in reclaimed] == [(job_id, 2)]


def test_fallback_error_text_is_recorded_when_first_write_fails(
    db_pool: ConnectionPool[Connection[TupleRow]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import jobmatch.worker as worker_module

    real_fail_job = fail_job
    calls: list[int] = []

    def _flaky_fail_job(
        conn: Connection[TupleRow],
        job_id: int,
        *,
        error: BaseException | str,
        worker: str | None = None,
        max_attempts: int = 3,
        base_backoff_seconds: float = 30.0,
        max_backoff_seconds: float = 3600.0,
        now: datetime | None = None,
    ) -> FailureOutcome | None:
        calls.append(job_id)
        if len(calls) == 1:
            raise psycopg.errors.DataError("simulated unstorable text")
        return real_fail_job(
            conn,
            job_id,
            error=error,
            worker=worker,
            max_attempts=max_attempts,
            base_backoff_seconds=base_backoff_seconds,
            max_backoff_seconds=max_backoff_seconds,
            now=now,
        )

    monkeypatch.setattr(worker_module, "fail_job", _flaky_fail_job)

    def _always_fail(conn: Connection[TupleRow], job: ClaimedJob) -> None:
        del conn, job
        raise ValueError("handler failed")

    registry = HandlerRegistry()
    registry.register("embed", _always_fail)
    clock = FakeClock(datetime(2026, 12, 16, 3, 0, 0, tzinfo=UTC))
    with db_pool.connection() as conn, conn.transaction():
        job_id = enqueue_job(conn, kind="embed", dedupe_key="fallback", run_after=clock())
        assert job_id is not None

    worker = Worker(db_pool, registry=registry, worker_id="w-fallback", clock=clock)
    worker.run(max_cycles=1, install_signals=False)
    with db_pool.connection() as conn:
        rec = get_job(conn, job_id)
        assert rec is not None
        assert (rec.status, rec.attempts) == ("queued", 1)
        assert rec.last_error == "ValueError: error text could not be stored"


def test_worker_defaults_kind_order_to_extract_before_embed(
    db_pool: ConnectionPool[Connection[TupleRow]],
) -> None:
    execution_order: list[str] = []
    registry = HandlerRegistry()
    # Register in reverse/alphabetical order to ensure Worker does not rely on sorted registry keys.
    registry.register("dedup", lambda conn, job: execution_order.append("dedup"))
    registry.register("embed", lambda conn, job: execution_order.append("embed"))
    registry.register("extract", lambda conn, job: execution_order.append("extract"))
    registry.register("zeta", lambda conn, job: execution_order.append("zeta"))
    registry.register("alpha", lambda conn, job: execution_order.append("alpha"))

    worker = Worker(db_pool, registry=registry, worker_id="order-worker")
    assert worker.kinds == ("extract", "embed", "dedup", "alpha", "zeta")

    explicit_worker = Worker(db_pool, registry=registry, kinds=["embed", "extract"], worker_id="explicit-worker")
    assert explicit_worker.kinds == ("embed", "extract")

    with db_pool.connection() as conn, conn.transaction():
        enqueue_job(conn, kind="dedup", dedupe_key="ord-dedup")
        enqueue_job(conn, kind="embed", dedupe_key="ord-embed")
        enqueue_job(conn, kind="extract", dedupe_key="ord-extract")

    assert worker.run_once() == 3
    assert execution_order == ["extract", "embed", "dedup"]
