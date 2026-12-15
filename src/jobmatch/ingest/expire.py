"""Safe posting expiry based on consecutive missing successful runs and fetch volume."""

from __future__ import annotations

import math
from datetime import datetime
from typing import Literal

from psycopg import Connection
from psycopg.rows import TupleRow
from pydantic import BaseModel, ConfigDict, Field

from jobmatch.config import IngestConfig, load_limits
from jobmatch.db.sql import get_query
from jobmatch.logging import log_event

SourceRunStatus = Literal["running", "success", "partial", "failed"]
_KEY_QUERY_MISSING_THRESHOLD = 2


class ExpiryResult(BaseModel):
    """Result of evaluating and optionally applying missing-posting expiry for one run."""

    model_config = ConfigDict(extra="forbid")

    expired_count: int = Field(ge=0)
    expiry_skipped: bool
    reason: str
    previous_fetched: int | None = Field(default=None, ge=0)
    min_required_fetched: int | None = Field(default=None, ge=0)
    expired_ids: list[int] = Field(default_factory=list)


def evaluate_expiry_gate(
    *,
    run_status: SourceRunStatus,
    fetched: int,
    previous_fetched: int | None,
    min_fetch_ratio_for_expiry: float,
) -> tuple[bool, str, int | None]:
    """Decide whether expiry is safe to run and compute the minimum required fetch count."""
    if fetched < 0:
        raise ValueError("fetched must be >= 0")
    if not (0.0 < min_fetch_ratio_for_expiry <= 1.0):
        raise ValueError("min_fetch_ratio_for_expiry must be in (0, 1]")

    if run_status != "success":
        return False, "run_status_not_success", None

    if fetched == 0:
        min_required = (
            math.ceil(float(previous_fetched) * min_fetch_ratio_for_expiry)
            if previous_fetched is not None and previous_fetched > 0
            else None
        )
        reason = "below_min_fetch_ratio" if min_required is not None else "empty_fetch"
        return False, reason, min_required

    if previous_fetched is None:
        return True, "first_successful_run", None

    if previous_fetched < 0:
        raise ValueError("previous_fetched must be >= 0")

    threshold = float(previous_fetched) * min_fetch_ratio_for_expiry
    min_required = math.ceil(threshold)
    if float(fetched) < threshold:
        return False, "below_min_fetch_ratio", min_required

    return True, "applied", min_required


def _get_previous_successful_fetched(
    conn: Connection[TupleRow],
    *,
    source_id: int,
    current_run_id: int,
) -> int | None:
    sql = get_query("get_previous_successful_run", "ingest.sql")
    row = conn.execute(sql, {"source_id": source_id, "current_run_id": current_run_id}).fetchone()
    if row is None:
        return None
    return int(row[1])


def _run_mark_missing(
    conn: Connection[TupleRow],
    *,
    source_id: int,
    run_started_at: datetime,
    expire_after_missing_runs: int,
) -> list[int]:
    if expire_after_missing_runs == _KEY_QUERY_MISSING_THRESHOLD:
        rows = conn.execute(
            get_query("mark_missing"),
            {"source_id": source_id, "run_started_at": run_started_at},
        ).fetchall()
    else:
        rows = conn.execute(
            get_query("mark_missing_with_threshold", "ingest.sql"),
            {
                "source_id": source_id,
                "run_started_at": run_started_at,
                "expire_after_missing_runs": expire_after_missing_runs,
            },
        ).fetchall()
    return [int(row[0]) for row in rows if row[1] == "expired"]


def expire_missing_postings(
    conn: Connection[TupleRow],
    *,
    source_id: int,
    run_id: int,
    run_started_at: datetime,
    run_status: SourceRunStatus,
    fetched: int,
    ingest_config: IngestConfig | None = None,
) -> ExpiryResult:
    """Apply safe missing-posting expiry for one board run, or skip and mark expiry_skipped."""
    if source_id <= 0:
        raise ValueError("source_id must be > 0")
    if run_id <= 0:
        raise ValueError("run_id must be > 0")

    config = load_limits().ingest if ingest_config is None else ingest_config
    previous_fetched = _get_previous_successful_fetched(
        conn,
        source_id=source_id,
        current_run_id=run_id,
    )
    allowed, reason, min_required = evaluate_expiry_gate(
        run_status=run_status,
        fetched=fetched,
        previous_fetched=previous_fetched,
        min_fetch_ratio_for_expiry=config.min_fetch_ratio_for_expiry,
    )

    if not allowed:
        conn.execute(
            get_query("record_run_expiry", "ingest.sql"),
            {"run_id": run_id, "expired": 0, "expiry_skipped": True},
        )
        log_event(
            "ingest.expiry.skipped",
            source_id=source_id,
            run_id=run_id,
            reason=reason,
            fetched=fetched,
            previous_fetched=previous_fetched,
            min_required_fetched=min_required,
        )
        return ExpiryResult(
            expired_count=0,
            expiry_skipped=True,
            reason=reason,
            previous_fetched=previous_fetched,
            min_required_fetched=min_required,
            expired_ids=[],
        )

    expired_ids = _run_mark_missing(
        conn,
        source_id=source_id,
        run_started_at=run_started_at,
        expire_after_missing_runs=config.expire_after_missing_runs,
    )
    expired_count = len(expired_ids)
    conn.execute(
        get_query("record_run_expiry", "ingest.sql"),
        {"run_id": run_id, "expired": expired_count, "expiry_skipped": False},
    )
    log_event(
        "ingest.expiry.applied",
        source_id=source_id,
        run_id=run_id,
        reason=reason,
        fetched=fetched,
        previous_fetched=previous_fetched,
        expired_count=expired_count,
    )
    return ExpiryResult(
        expired_count=expired_count,
        expiry_skipped=False,
        reason=reason,
        previous_fetched=previous_fetched,
        min_required_fetched=min_required,
        expired_ids=expired_ids,
    )
