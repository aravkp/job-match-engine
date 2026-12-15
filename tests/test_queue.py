"""Tests for the Postgres-backed work queue: concurrency, reclaim, backoff, and dead-letter."""

from __future__ import annotations

import threading
from datetime import UTC, datetime, timedelta

import psycopg
import pytest
from psycopg import Connection
from psycopg.rows import TupleRow
from psycopg_pool import ConnectionPool

from jobmatch.queue import (
    claim_jobs,
    complete_job,
    compute_backoff_seconds,
    enqueue_job,
    fail_job,
    format_job_error,
    get_job,
    release_job,
    release_worker_jobs,
)


class FakeClock:
    """Mutable UTC clock for deterministic queue tests."""

    def __init__(self, initial: datetime) -> None:
        self.now = initial

    def __call__(self) -> datetime:
        return self.now

    def advance(self, delta: timedelta) -> datetime:
        self.now = self.now + delta
        return self.now


def test_compute_backoff_seconds_grows_and_caps() -> None:
    d1 = compute_backoff_seconds(1, base_seconds=30.0, max_seconds=100.0)
    d2 = compute_backoff_seconds(2, base_seconds=30.0, max_seconds=100.0)
    d3 = compute_backoff_seconds(3, base_seconds=30.0, max_seconds=100.0)
    d4 = compute_backoff_seconds(4, base_seconds=30.0, max_seconds=100.0)

    assert d1 == 30.0
    assert d2 == 60.0
    assert d3 == 100.0
    assert d4 == 100.0
    assert d1 < d2 < d3


def test_enqueue_dedupes_pending_and_allows_requeue_after_done(db_conn: Connection[TupleRow]) -> None:
    job_1 = enqueue_job(db_conn, kind="embed", dedupe_key="posting:1:abc", payload={"posting_id": 1})
    dup_1 = enqueue_job(db_conn, kind="embed", dedupe_key="posting:1:abc", payload={"posting_id": 1})
    other_kind = enqueue_job(db_conn, kind="extract", dedupe_key="posting:1:abc", payload={"posting_id": 1})

    assert job_1 is not None
    assert dup_1 is None
    assert other_kind is not None

    claimed = claim_jobs(db_conn, kind="embed", worker="w-1", limit=1)
    assert len(claimed) == 1
    assert claimed[0].id == job_1
    assert enqueue_job(db_conn, kind="embed", dedupe_key="posting:1:abc") is None

    assert complete_job(db_conn, job_1, worker="w-1") is True
    job_2 = enqueue_job(db_conn, kind="embed", dedupe_key="posting:1:abc", payload={"posting_id": 1})
    assert job_2 is not None
    assert job_2 > job_1


def test_two_workers_on_two_connections_never_claim_same_job(
    migrated_db_url: str,
    db_pool: ConnectionPool[Connection[TupleRow]],
) -> None:
    del db_pool  # Fixture ensures clean DB truncation after test.
    with psycopg.connect(migrated_db_url, autocommit=True) as setup_conn:
        expected_ids: set[int] = set()
        for idx in range(10):
            job_id = enqueue_job(
                setup_conn,
                kind="extract",
                dedupe_key=f"concurrent-{idx}",
                payload={"idx": idx},
            )
            assert job_id is not None
            expected_ids.add(job_id)

    # First verify SKIP LOCKED on a single job while worker A holds an uncommitted claim transaction.
    with psycopg.connect(migrated_db_url, autocommit=True) as single_setup:
        single_id = enqueue_job(single_setup, kind="embed", dedupe_key="single-race", payload={"idx": 99})
        assert single_id is not None

    conn_a = psycopg.connect(migrated_db_url, autocommit=False)
    conn_b = psycopg.connect(migrated_db_url, autocommit=False)
    try:
        claimed_a_single = claim_jobs(conn_a, kind="embed", worker="worker-a", limit=1)
        # Before conn_a commits, SKIP LOCKED ensures conn_b skips the locked row and gets nothing.
        claimed_b_single = claim_jobs(conn_b, kind="embed", worker="worker-b", limit=1)
        conn_a.commit()
        conn_b.commit()
        assert [j.id for j in claimed_a_single] == [single_id]
        assert claimed_b_single == []
    finally:
        conn_a.close()
        conn_b.close()

    # Now race two threads on two independent connections claiming in batches of 1 until drained.
    barrier = threading.Barrier(2)
    claimed_by_worker: dict[str, list[int]] = {"worker-a": [], "worker-b": []}

    def _consume(worker_name: str) -> None:
        with psycopg.connect(migrated_db_url, autocommit=False) as conn:
            barrier.wait(timeout=5.0)
            while True:
                batch = claim_jobs(conn, kind="extract", worker=worker_name, limit=1)
                conn.commit()
                if not batch:
                    break
                claimed_by_worker[worker_name].extend(job.id for job in batch)

    t1 = threading.Thread(target=_consume, args=("worker-a",))
    t2 = threading.Thread(target=_consume, args=("worker-b",))
    t1.start()
    t2.start()
    t1.join(timeout=10.0)
    t2.join(timeout=10.0)

    ids_a = set(claimed_by_worker["worker-a"])
    ids_b = set(claimed_by_worker["worker-b"])
    assert len(ids_a) + len(ids_b) == len(expected_ids)
    assert ids_a.isdisjoint(ids_b)
    assert ids_a | ids_b == expected_ids


def test_job_locked_over_15_minutes_is_reclaimed(db_conn: Connection[TupleRow]) -> None:
    clock = FakeClock(datetime(2026, 12, 16, 1, 0, 0, tzinfo=UTC))
    job_id = enqueue_job(
        db_conn,
        kind="dedup",
        dedupe_key="reclaim-1",
        payload={"posting_id": 42},
        run_after=clock(),
    )
    assert job_id is not None

    first_claim = claim_jobs(db_conn, kind="dedup", worker="dead-worker", limit=1, now=clock())
    assert len(first_claim) == 1
    assert first_claim[0].id == job_id
    assert first_claim[0].attempts == 1

    # At +14m59s and +15m00s, the lock is not strictly older than 15 minutes yet.
    clock.advance(timedelta(minutes=14, seconds=59))
    assert claim_jobs(db_conn, kind="dedup", worker="worker-2", limit=1, now=clock()) == []

    clock.advance(timedelta(seconds=1))
    assert claim_jobs(db_conn, kind="dedup", worker="worker-2", limit=1, now=clock()) == []

    # At +15m01s, worker-2 reclaims the stale job and increments attempts.
    clock.advance(timedelta(seconds=1))
    reclaimed = claim_jobs(db_conn, kind="dedup", worker="worker-2", limit=1, now=clock())
    assert len(reclaimed) == 1
    assert reclaimed[0].id == job_id
    assert reclaimed[0].attempts == 2

    # Stale dead-worker cannot overwrite worker-2's reclaimed job.
    assert complete_job(db_conn, job_id, worker="dead-worker") is False
    assert fail_job(db_conn, job_id, error="late fail", worker="dead-worker", now=clock()) is None

    record = get_job(db_conn, job_id)
    assert record is not None
    assert record.status == "running"
    assert record.locked_by == "worker-2"

    assert complete_job(db_conn, job_id, worker="worker-2") is True
    done_record = get_job(db_conn, job_id)
    assert done_record is not None
    assert done_record.status == "done"
    assert done_record.locked_at is None
    assert done_record.locked_by is None


def test_failures_retry_with_growing_delay_and_dead_letter_after_max_attempts(
    db_conn: Connection[TupleRow],
) -> None:
    clock = FakeClock(datetime(2026, 12, 16, 2, 0, 0, tzinfo=UTC))
    job_id = enqueue_job(
        db_conn,
        kind="extract",
        dedupe_key="retry-1",
        payload={"posting_id": 7},
        run_after=clock(),
    )
    assert job_id is not None

    # Attempt 1 fails -> backoff = 30s.
    claim_1 = claim_jobs(db_conn, kind="extract", worker="w-1", limit=1, now=clock())
    assert [j.attempts for j in claim_1] == [1]
    fail_1 = fail_job(
        db_conn,
        job_id,
        error=RuntimeError("first transient error"),
        worker="w-1",
        max_attempts=3,
        base_backoff_seconds=30.0,
        max_backoff_seconds=3600.0,
        now=clock(),
    )
    assert fail_1 is not None
    assert fail_1.status == "queued"
    assert fail_1.dead_lettered is False
    assert fail_1.delay_seconds == pytest.approx(30.0)
    assert fail_1.run_after == clock() + timedelta(seconds=30)

    rec_1 = get_job(db_conn, job_id)
    assert rec_1 is not None
    assert rec_1.status == "queued"
    assert rec_1.locked_at is None
    assert rec_1.locked_by is None
    assert rec_1.last_error == "RuntimeError: first transient error"

    # Not claimable before run_after.
    clock.advance(timedelta(seconds=29))
    assert claim_jobs(db_conn, kind="extract", worker="w-1", limit=1, now=clock()) == []

    # Attempt 2 fails -> backoff = 60s (strictly greater than 30s).
    clock.advance(timedelta(seconds=1))
    claim_2 = claim_jobs(db_conn, kind="extract", worker="w-1", limit=1, now=clock())
    assert [j.attempts for j in claim_2] == [2]
    fail_2 = fail_job(
        db_conn,
        job_id,
        error=RuntimeError("second transient error"),
        worker="w-1",
        max_attempts=3,
        base_backoff_seconds=30.0,
        max_backoff_seconds=3600.0,
        now=clock(),
    )
    assert fail_2 is not None
    assert fail_2.status == "queued"
    assert fail_2.dead_lettered is False
    assert fail_2.delay_seconds == pytest.approx(60.0)
    assert fail_1.delay_seconds is not None
    assert fail_2.delay_seconds is not None
    assert fail_2.delay_seconds > fail_1.delay_seconds

    clock.advance(timedelta(seconds=59))
    assert claim_jobs(db_conn, kind="extract", worker="w-1", limit=1, now=clock()) == []

    # Attempt 3 fails -> hits max_attempts=3 -> dead-lettered.
    clock.advance(timedelta(seconds=1))
    claim_3 = claim_jobs(db_conn, kind="extract", worker="w-1", limit=1, now=clock())
    assert [j.attempts for j in claim_3] == [3]
    fail_3 = fail_job(
        db_conn,
        job_id,
        error=ValueError("permanent payload failure"),
        worker="w-1",
        max_attempts=3,
        base_backoff_seconds=30.0,
        max_backoff_seconds=3600.0,
        now=clock(),
    )
    assert fail_3 is not None
    assert fail_3.status == "dead"
    assert fail_3.dead_lettered is True
    assert fail_3.delay_seconds is None

    dead_rec = get_job(db_conn, job_id)
    assert dead_rec is not None
    assert dead_rec.status == "dead"
    assert dead_rec.attempts == 3
    assert dead_rec.locked_at is None
    assert dead_rec.locked_by is None
    assert dead_rec.last_error == "ValueError: permanent payload failure"

    clock.advance(timedelta(hours=5))
    assert claim_jobs(db_conn, kind="extract", worker="w-1", limit=10, now=clock()) == []


def test_release_job_and_release_worker_jobs(db_conn: Connection[TupleRow]) -> None:
    j1 = enqueue_job(db_conn, kind="embed", dedupe_key="rel-1")
    j2 = enqueue_job(db_conn, kind="embed", dedupe_key="rel-2")
    assert j1 is not None and j2 is not None

    claimed = claim_jobs(db_conn, kind="embed", worker="w-shut", limit=2)
    assert len(claimed) == 2

    assert release_job(db_conn, j1, worker="w-shut") is True
    rec1 = get_job(db_conn, j1)
    assert rec1 is not None
    assert rec1.status == "queued"
    assert rec1.attempts == 0
    assert rec1.locked_at is None
    assert rec1.locked_by is None

    released = release_worker_jobs(db_conn, worker="w-shut")
    assert released == [j2]
    rec2 = get_job(db_conn, j2)
    assert rec2 is not None
    assert rec2.status == "queued"
    assert rec2.attempts == 0
    assert rec2.locked_at is None
    assert rec2.locked_by is None


def test_poison_job_reclaimed_past_max_attempts_dead_letters(db_conn: Connection[TupleRow]) -> None:
    clock = FakeClock(datetime(2026, 12, 16, 4, 0, 0, tzinfo=UTC))
    job_id = enqueue_job(db_conn, kind="embed", dedupe_key="poison-embed-1", run_after=clock())
    assert job_id is not None

    claimed_attempts: list[int] = []
    for step in range(12):
        batch = claim_jobs(
            db_conn,
            kind="embed",
            worker=f"oom-worker-{step}",
            limit=1,
            now=clock(),
            max_attempts=3,
        )
        claimed_attempts.extend(item.attempts for item in batch)
        clock.advance(timedelta(minutes=16))

    assert claimed_attempts == [1, 2, 3]
    rec = get_job(db_conn, job_id)
    assert rec is not None
    assert rec.status == "dead"
    assert rec.attempts == 3
    assert rec.locked_at is None
    assert rec.locked_by is None
    assert rec.last_error is not None


def test_poison_job_dead_letters_with_db_now_path(db_conn: Connection[TupleRow]) -> None:
    row = db_conn.execute(
        """
        INSERT INTO jobs (kind, dedupe_key, payload, status, attempts, locked_at, locked_by)
        VALUES ('embed', 'poison-db-now', '{}', 'running', 3, now() - interval '20 minutes', 'dead-w')
        RETURNING id
        """
    ).fetchone()
    assert row is not None
    job_id = int(row[0])

    claimed = claim_jobs(db_conn, kind="embed", worker="live-w", limit=5, now=None, max_attempts=3)
    assert claimed == []

    rec = get_job(db_conn, job_id)
    assert rec is not None
    assert rec.status == "dead"
    assert rec.attempts == 3
    assert rec.locked_at is None
    assert rec.locked_by is None


class _UnprintableError(Exception):
    def __str__(self) -> str:
        raise RuntimeError("cannot render")


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (ValueError("bad model output: \x00 end"), "ValueError: bad model output: end"),
        (ValueError("lone surrogate \ud800 here"), "ValueError: lone surrogate here"),
        (ValueError("bell\x07and\x1bescape"), "ValueError: bell and escape"),
        (_UnprintableError(), "_UnprintableError: <unprintable error>"),
        ("\x00\x00", "UnknownError"),
    ],
)
def test_format_job_error_is_always_storable(
    db_conn: Connection[TupleRow], error: BaseException | str, expected: str
) -> None:
    # Regression: a NUL in the error text made fail_job's UPDATE raise, so the failure was never recorded.
    assert format_job_error(error) == expected
    job_id = enqueue_job(db_conn, kind="embed", dedupe_key="storable-error")
    assert job_id is not None
    assert len(claim_jobs(db_conn, kind="embed", worker="w-err")) == 1
    outcome = fail_job(db_conn, job_id, error=error, worker="w-err", max_attempts=3)
    assert outcome is not None and outcome.status == "queued"
    rec = get_job(db_conn, job_id)
    assert rec is not None and rec.last_error == expected


def test_release_worker_jobs_skips_excluded_ids(db_conn: Connection[TupleRow]) -> None:
    j1 = enqueue_job(db_conn, kind="embed", dedupe_key="excl-1")
    j2 = enqueue_job(db_conn, kind="embed", dedupe_key="excl-2")
    assert j1 is not None and j2 is not None
    assert len(claim_jobs(db_conn, kind="embed", worker="w-excl", limit=2)) == 2

    assert release_worker_jobs(db_conn, worker="w-excl", exclude_ids={j1}) == [j2]
    held = get_job(db_conn, j1)
    assert held is not None
    assert (held.status, held.attempts, held.locked_by) == ("running", 1, "w-excl")
