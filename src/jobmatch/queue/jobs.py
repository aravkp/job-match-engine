"""Postgres-backed work queue operations: enqueue, claim, complete, retry, dead-letter, and release."""

from __future__ import annotations

import json
import unicodedata
from collections.abc import Callable, Collection, Mapping
from datetime import UTC, datetime, timedelta
from typing import Literal

from psycopg import Connection
from psycopg.rows import TupleRow
from pydantic import BaseModel, ConfigDict, Field

from jobmatch.db.sql import get_query

Clock = Callable[[], datetime]
JobStatus = Literal["queued", "running", "done", "dead"]

DEFAULT_LOCK_TIMEOUT_SECONDS = 900
DEFAULT_MAX_ATTEMPTS = 3
_MAX_ERROR_LENGTH = 500


def utc_now() -> datetime:
    """Return the current UTC timestamp."""
    return datetime.now(UTC)


def ensure_utc(dt: datetime) -> datetime:
    """Normalize a datetime to UTC (assuming naive datetimes are UTC)."""
    if dt.tzinfo is None or dt.utcoffset() is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


class ClaimedJob(BaseModel):
    """A job claimed from the queue for execution."""

    model_config = ConfigDict(extra="forbid")

    id: int = Field(gt=0)
    kind: str = Field(min_length=1)
    payload: dict[str, object] = Field(default_factory=dict)
    attempts: int = Field(ge=1)


class JobRecord(BaseModel):
    """Full row representation from the jobs table."""

    model_config = ConfigDict(extra="forbid")

    id: int = Field(gt=0)
    kind: str = Field(min_length=1)
    dedupe_key: str = Field(min_length=1)
    payload: dict[str, object] = Field(default_factory=dict)
    status: JobStatus
    attempts: int = Field(ge=0)
    run_after: datetime
    locked_at: datetime | None = None
    locked_by: str | None = None
    last_error: str | None = None
    created_at: datetime


class FailureOutcome(BaseModel):
    """Result of recording a job failure (either scheduled retry or dead-letter)."""

    model_config = ConfigDict(extra="forbid")

    job_id: int = Field(gt=0)
    status: Literal["queued", "dead"]
    attempts: int = Field(ge=1)
    run_after: datetime | None = None
    delay_seconds: float | None = Field(default=None, ge=0.0)
    dead_lettered: bool


def _require_int(value: object, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"Expected int for {field}, got {type(value).__name__}")
    return value


def _require_str(value: object, field: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"Expected str for {field}, got {type(value).__name__}")
    return value


def _optional_str(value: object, field: str) -> str | None:
    if value is None:
        return None
    return _require_str(value, field)


def _require_datetime(value: object, field: str) -> datetime:
    if not isinstance(value, datetime):
        raise TypeError(f"Expected datetime for {field}, got {type(value).__name__}")
    return ensure_utc(value)


def _optional_datetime(value: object, field: str) -> datetime | None:
    if value is None:
        return None
    return _require_datetime(value, field)


def _require_payload_dict(value: object, field: str = "payload") -> dict[str, object]:
    if not isinstance(value, Mapping):
        raise TypeError(f"Expected mapping for {field}, got {type(value).__name__}")
    return {str(k): v for k, v in value.items()}


def _require_job_status(value: object) -> JobStatus:
    if value == "queued":
        return "queued"
    if value == "running":
        return "running"
    if value == "done":
        return "done"
    if value == "dead":
        return "dead"
    raise ValueError(f"Unexpected jobs.status value: {value!r}")


def _storable_text(raw: str) -> str:
    # Postgres text rejects NUL and UTF-8 cannot encode lone surrogates; either one would make
    # recording the failure itself fail, so control and surrogate characters become spaces.
    return "".join(" " if unicodedata.category(ch) in ("Cc", "Cs") else ch for ch in raw)


def format_job_error(error: BaseException | str) -> str:
    """Format an exception or error string into a bounded single-line summary that Postgres can store."""
    if isinstance(error, BaseException):
        try:
            message = str(error)
        except Exception:
            message = "<unprintable error>"
        raw = f"{type(error).__name__}: {message}"
    else:
        raw = error
    collapsed = " ".join(_storable_text(raw).split())
    if not collapsed:
        return "UnknownError"
    if len(collapsed) <= _MAX_ERROR_LENGTH:
        return collapsed
    return collapsed[: _MAX_ERROR_LENGTH - 3] + "..."


def compute_backoff_seconds(
    attempts: int,
    *,
    base_seconds: float = 30.0,
    max_seconds: float = 3600.0,
) -> float:
    """Compute exponential retry delay in seconds for the given 1-based attempt count."""
    if attempts <= 0:
        raise ValueError("attempts must be > 0")
    if base_seconds < 0.0:
        raise ValueError("base_seconds must be >= 0")
    if max_seconds < 0.0:
        raise ValueError("max_seconds must be >= 0")
    if max_seconds < base_seconds:
        raise ValueError("max_seconds must be >= base_seconds")
    delay = base_seconds * (2.0 ** (attempts - 1))
    return float(min(max_seconds, delay))


def enqueue_job(
    conn: Connection[TupleRow],
    *,
    kind: str,
    dedupe_key: str,
    payload: Mapping[str, object] | None = None,
    run_after: datetime | None = None,
) -> int | None:
    """Enqueue a job unless a matching (kind, dedupe_key) is already queued or running."""
    cleaned_kind = kind.strip()
    cleaned_key = dedupe_key.strip()
    if not cleaned_kind:
        raise ValueError("kind must not be empty")
    if not cleaned_key:
        raise ValueError("dedupe_key must not be empty")

    payload_json = json.dumps(dict(payload) if payload is not None else {}, separators=(",", ":"))
    effective_run_after = ensure_utc(run_after) if run_after is not None else None
    row = conn.execute(
        get_query("enqueue_job", "queue.sql"),
        {
            "kind": cleaned_kind,
            "dedupe_key": cleaned_key,
            "payload": payload_json,
            "run_after": effective_run_after,
        },
    ).fetchone()
    if row is None:
        return None
    return _require_int(row[0], "jobs.id")


def claim_jobs(
    conn: Connection[TupleRow],
    *,
    kind: str,
    worker: str,
    limit: int = 1,
    now: datetime | None = None,
    lock_timeout_seconds: int = DEFAULT_LOCK_TIMEOUT_SECONDS,
    max_attempts: int = DEFAULT_MAX_ATTEMPTS,
) -> list[ClaimedJob]:
    """Claim up to `limit` due jobs of `kind`, dead-lettering exhausted stale locks and reclaiming active ones."""
    cleaned_kind = kind.strip()
    cleaned_worker = worker.strip()
    if not cleaned_kind:
        raise ValueError("kind must not be empty")
    if not cleaned_worker:
        raise ValueError("worker must not be empty")
    if limit <= 0:
        raise ValueError("limit must be > 0")
    if lock_timeout_seconds <= 0:
        raise ValueError("lock_timeout_seconds must be > 0")
    if max_attempts <= 0:
        raise ValueError("max_attempts must be > 0")

    if now is None and lock_timeout_seconds == DEFAULT_LOCK_TIMEOUT_SECONDS:
        conn.execute(
            get_query("dead_letter_stale_jobs", "queue.sql"),
            {
                "kind": cleaned_kind,
                "lock_timeout_seconds": lock_timeout_seconds,
                "max_attempts": max_attempts,
            },
        )
        rows = conn.execute(
            get_query("claim_jobs", "key_queries.sql"),
            {"kind": cleaned_kind, "worker": cleaned_worker, "n": limit},
        ).fetchall()
    else:
        effective_now = ensure_utc(now) if now is not None else utc_now()
        conn.execute(
            get_query("dead_letter_stale_jobs_at", "queue.sql"),
            {
                "kind": cleaned_kind,
                "now": effective_now,
                "lock_timeout_seconds": lock_timeout_seconds,
                "max_attempts": max_attempts,
            },
        )
        rows = conn.execute(
            get_query("claim_jobs_at", "queue.sql"),
            {
                "kind": cleaned_kind,
                "worker": cleaned_worker,
                "n": limit,
                "now": effective_now,
                "lock_timeout_seconds": lock_timeout_seconds,
                "max_attempts": max_attempts,
            },
        ).fetchall()

    return [
        ClaimedJob(
            id=_require_int(row[0], "jobs.id"),
            kind=cleaned_kind,
            payload=_require_payload_dict(row[1], "jobs.payload"),
            attempts=_require_int(row[2], "jobs.attempts"),
        )
        for row in rows
    ]


def has_job_lock(
    conn: Connection[TupleRow],
    job_id: int,
    *,
    worker: str,
) -> bool:
    """Return True if `job_id` is currently running and locked by `worker`."""
    if job_id <= 0:
        raise ValueError("job_id must be > 0")
    cleaned_worker = worker.strip()
    if not cleaned_worker:
        raise ValueError("worker must not be empty")
    row = conn.execute(
        get_query("has_job_lock", "queue.sql"),
        {"job_id": job_id, "worker": cleaned_worker},
    ).fetchone()
    return row is not None


def complete_job(
    conn: Connection[TupleRow],
    job_id: int,
    *,
    worker: str | None = None,
) -> bool:
    """Mark a running job as done and release its lock. Returns False if lock was lost."""
    if job_id <= 0:
        raise ValueError("job_id must be > 0")
    cleaned_worker = worker.strip() if worker is not None else None
    if cleaned_worker == "":
        raise ValueError("worker must not be blank when provided")

    row = conn.execute(
        get_query("complete_job", "queue.sql"),
        {"job_id": job_id, "worker": cleaned_worker},
    ).fetchone()
    return row is not None


def fail_job(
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
    """Record a job failure: schedule retry with growing backoff or dead-letter after max_attempts."""
    if job_id <= 0:
        raise ValueError("job_id must be > 0")
    if max_attempts <= 0:
        raise ValueError("max_attempts must be > 0")
    cleaned_worker = worker.strip() if worker is not None else None
    if cleaned_worker == "":
        raise ValueError("worker must not be blank when provided")

    locked_row = conn.execute(
        get_query("lock_running_job_for_failure", "queue.sql"),
        {"job_id": job_id, "worker": cleaned_worker},
    ).fetchone()
    if locked_row is None:
        return None

    attempts = _require_int(locked_row[0], "jobs.attempts")
    db_now = _require_datetime(locked_row[1], "now")
    base_time = ensure_utc(now) if now is not None else db_now
    error_text = format_job_error(error)

    if attempts >= max_attempts:
        row = conn.execute(
            get_query("dead_letter_job", "queue.sql"),
            {"job_id": job_id, "worker": cleaned_worker, "last_error": error_text},
        ).fetchone()
        if row is None:
            return None
        return FailureOutcome(
            job_id=_require_int(row[0], "jobs.id"),
            status="dead",
            attempts=_require_int(row[2], "jobs.attempts"),
            run_after=_optional_datetime(row[3], "jobs.run_after"),
            delay_seconds=None,
            dead_lettered=True,
        )

    delay_seconds = compute_backoff_seconds(
        attempts,
        base_seconds=base_backoff_seconds,
        max_seconds=max_backoff_seconds,
    )
    next_run_after = base_time + timedelta(seconds=delay_seconds)
    row = conn.execute(
        get_query("retry_job", "queue.sql"),
        {
            "job_id": job_id,
            "worker": cleaned_worker,
            "run_after": next_run_after,
            "last_error": error_text,
        },
    ).fetchone()
    if row is None:
        return None
    return FailureOutcome(
        job_id=_require_int(row[0], "jobs.id"),
        status="queued",
        attempts=_require_int(row[2], "jobs.attempts"),
        run_after=_optional_datetime(row[3], "jobs.run_after"),
        delay_seconds=delay_seconds,
        dead_lettered=False,
    )


def defer_job(
    conn: Connection[TupleRow],
    job_id: int,
    *,
    run_after: datetime,
    worker: str | None = None,
    last_error: str | None = None,
) -> bool:
    """Requeue a claimed running job for later execution without burning an attempt (e.g. quota wait)."""
    if job_id <= 0:
        raise ValueError("job_id must be > 0")
    cleaned_worker = worker.strip() if worker is not None else None
    if cleaned_worker == "":
        raise ValueError("worker must not be blank when provided")
    cleaned_error = format_job_error(last_error) if last_error is not None else None

    row = conn.execute(
        get_query("defer_job", "queue.sql"),
        {
            "job_id": job_id,
            "worker": cleaned_worker,
            "run_after": ensure_utc(run_after),
            "last_error": cleaned_error,
        },
    ).fetchone()
    return row is not None


def release_job(
    conn: Connection[TupleRow],
    job_id: int,
    *,
    worker: str | None = None,
) -> bool:
    """Release a claimed running job back to queued without burning an attempt (for graceful shutdown)."""
    if job_id <= 0:
        raise ValueError("job_id must be > 0")
    cleaned_worker = worker.strip() if worker is not None else None
    if cleaned_worker == "":
        raise ValueError("worker must not be blank when provided")

    row = conn.execute(
        get_query("release_job", "queue.sql"),
        {"job_id": job_id, "worker": cleaned_worker},
    ).fetchone()
    return row is not None


def release_worker_jobs(
    conn: Connection[TupleRow],
    *,
    worker: str,
    exclude_ids: Collection[int] = (),
) -> list[int]:
    """Release running jobs locked by `worker` back to queued, except `exclude_ids` (left for lock-timeout reclaim)."""
    cleaned_worker = worker.strip()
    if not cleaned_worker:
        raise ValueError("worker must not be empty")
    rows = conn.execute(
        get_query("release_worker_jobs", "queue.sql"),
        {"worker": cleaned_worker, "exclude_ids": sorted(exclude_ids)},
    ).fetchall()
    return [_require_int(row[0], "jobs.id") for row in rows]


def get_job(conn: Connection[TupleRow], job_id: int) -> JobRecord | None:
    """Fetch a single job row by id, or return None if not found."""
    if job_id <= 0:
        raise ValueError("job_id must be > 0")
    row = conn.execute(get_query("get_job", "queue.sql"), {"job_id": job_id}).fetchone()
    if row is None:
        return None
    return JobRecord(
        id=_require_int(row[0], "jobs.id"),
        kind=_require_str(row[1], "jobs.kind"),
        dedupe_key=_require_str(row[2], "jobs.dedupe_key"),
        payload=_require_payload_dict(row[3], "jobs.payload"),
        status=_require_job_status(row[4]),
        attempts=_require_int(row[5], "jobs.attempts"),
        run_after=_require_datetime(row[6], "jobs.run_after"),
        locked_at=_optional_datetime(row[7], "jobs.locked_at"),
        locked_by=_optional_str(row[8], "jobs.locked_by"),
        last_error=_optional_str(row[9], "jobs.last_error"),
        created_at=_require_datetime(row[10], "jobs.created_at"),
    )
