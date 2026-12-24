"""Source run lifecycle management and fault-isolated per-board ingestion orchestration."""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from datetime import UTC, datetime

from psycopg import Connection
from psycopg.rows import TupleRow
from psycopg_pool import ConnectionPool
from pydantic import BaseModel, ConfigDict, Field

from jobmatch.config import IngestConfig, load_limits
from jobmatch.db.sql import get_query
from jobmatch.ingest.adapters.base import BoardConfig
from jobmatch.ingest.expire import (
    ExpiryResult,
    SourceRunStatus,
    count_active_postings,
    expire_missing_postings,
    is_recent,
    posting_age_cutoff,
)
from jobmatch.ingest.http import PoliteHttpClient
from jobmatch.ingest.normalize import normalize_posting
from jobmatch.ingest.registry import DEFAULT_REGISTRY, AdapterRegistry
from jobmatch.ingest.upsert import upsert_postings
from jobmatch.logging import log_event
from jobmatch.models.posting import NormalizedPosting, RawPosting

_MAX_ERROR_LENGTH = 500


class SourceRunRecord(BaseModel):
    """Database representation of one row in source_runs."""

    model_config = ConfigDict(extra="forbid")

    id: int = Field(gt=0)
    source_id: int = Field(gt=0)
    started_at: datetime
    finished_at: datetime | None = None
    status: SourceRunStatus
    fetched: int = Field(ge=0)
    inserted: int = Field(ge=0)
    changed: int = Field(ge=0)
    expired: int = Field(ge=0)
    expiry_skipped: bool
    error: str | None = None


class BoardRunReport(BaseModel):
    """Summary of one board's complete ingestion run."""

    model_config = ConfigDict(extra="forbid")

    board: BoardConfig
    source_id: int = Field(gt=0)
    run: SourceRunRecord
    jobs_enqueued: int = Field(ge=0)
    # Expired postings seen again; source_runs has no column for this, so it lives only in the report.
    reactivated: int = Field(default=0, ge=0)
    expiry: ExpiryResult | None = None


def _require_int(value: object, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"Expected int for {field}, got {type(value).__name__}")
    return value


def _require_bool(value: object, field: str) -> bool:
    if not isinstance(value, bool):
        raise TypeError(f"Expected bool for {field}, got {type(value).__name__}")
    return value


def _require_datetime(value: object, field: str) -> datetime:
    if not isinstance(value, datetime):
        raise TypeError(f"Expected datetime for {field}, got {type(value).__name__}")
    return value


def _optional_datetime(value: object, field: str) -> datetime | None:
    if value is None:
        return None
    return _require_datetime(value, field)


def _require_status(value: object) -> SourceRunStatus:
    if value == "running":
        return "running"
    if value == "success":
        return "success"
    if value == "partial":
        return "partial"
    if value == "failed":
        return "failed"
    raise ValueError(f"Unexpected source_runs.status value: {value!r}")


def _optional_str(value: object, field: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise TypeError(f"Expected str | None for {field}, got {type(value).__name__}")
    return value


def _row_to_source_run(row: tuple[object, ...]) -> SourceRunRecord:
    return SourceRunRecord(
        id=_require_int(row[0], "id"),
        source_id=_require_int(row[1], "source_id"),
        started_at=_require_datetime(row[2], "started_at"),
        finished_at=_optional_datetime(row[3], "finished_at"),
        status=_require_status(row[4]),
        fetched=_require_int(row[5], "fetched"),
        inserted=_require_int(row[6], "inserted"),
        changed=_require_int(row[7], "changed"),
        expired=_require_int(row[8], "expired"),
        expiry_skipped=_require_bool(row[9], "expiry_skipped"),
        error=_optional_str(row[10], "error"),
    )


def _format_run_error(exc: Exception) -> str:
    raw = f"{type(exc).__name__}: {exc}".strip()
    collapsed = " ".join(raw.split())
    if len(collapsed) <= _MAX_ERROR_LENGTH:
        return collapsed
    return collapsed[: _MAX_ERROR_LENGTH - 3] + "..."


def _normalize_batch(raw_postings: Sequence[RawPosting]) -> tuple[list[NormalizedPosting], list[str]]:
    normalized: list[NormalizedPosting] = []
    error_types: list[str] = []
    for raw in raw_postings:
        try:
            normalized.append(normalize_posting(raw))
        except (ValueError, TypeError) as exc:
            error_types.append(type(exc).__name__)
    return normalized, error_types


def ensure_source(conn: Connection[TupleRow], board: BoardConfig) -> int:
    """Insert or update a board row in sources and return its source_id."""
    row = conn.execute(
        get_query("ensure_source", "ingest.sql"),
        {
            "kind": board.kind,
            "board_token": board.board_token,
            "display_name": board.name,
            "enabled": board.enabled,
        },
    ).fetchone()
    if row is None:
        raise RuntimeError(f"ensure_source returned no id for {board.board_key}")
    return _require_int(row[0], "sources.id")


def open_source_run(
    conn: Connection[TupleRow],
    source_id: int,
    *,
    started_at: datetime | None = None,
) -> SourceRunRecord:
    """Open a new source_runs row in 'running' state for source_id."""
    if source_id <= 0:
        raise ValueError("source_id must be > 0")
    effective_started_at = (
        (started_at.replace(tzinfo=UTC) if started_at.tzinfo is None else started_at.astimezone(UTC))
        if started_at is not None
        else None
    )
    row = conn.execute(
        get_query("open_source_run", "ingest.sql"),
        {"source_id": source_id, "started_at": effective_started_at},
    ).fetchone()
    if row is None:
        raise RuntimeError(f"open_source_run returned no row for source_id={source_id}")
    return _row_to_source_run(row)


def finish_source_run(
    conn: Connection[TupleRow],
    *,
    run_id: int,
    status: SourceRunStatus,
    fetched: int,
    inserted: int,
    changed: int,
    expired: int,
    expiry_skipped: bool,
    error: str | None = None,
    finished_at: datetime | None = None,
) -> SourceRunRecord:
    """Finalize a source_runs row with counts, status, expiry_skipped flag, and optional error."""
    if run_id <= 0:
        raise ValueError("run_id must be > 0")
    if status == "running":
        raise ValueError("Cannot finish a source run with status 'running'")
    effective_finished_at = (
        (finished_at.replace(tzinfo=UTC) if finished_at.tzinfo is None else finished_at.astimezone(UTC))
        if finished_at is not None
        else None
    )
    row = conn.execute(
        get_query("finish_source_run", "ingest.sql"),
        {
            "run_id": run_id,
            "status": status,
            "fetched": fetched,
            "inserted": inserted,
            "changed": changed,
            "expired": expired,
            "expiry_skipped": expiry_skipped,
            "error": error,
            "finished_at": effective_finished_at,
        },
    ).fetchone()
    if row is None:
        raise KeyError(f"source_runs row {run_id} not found")
    return _row_to_source_run(row)


def fail_source_run(
    conn: Connection[TupleRow],
    *,
    run_id: int,
    error: str,
    fetched: int = 0,
    inserted: int = 0,
    changed: int = 0,
    finished_at: datetime | None = None,
) -> SourceRunRecord:
    """Mark a source_runs row as failed with expiry_skipped=True and zero expired rows."""
    return finish_source_run(
        conn,
        run_id=run_id,
        status="failed",
        fetched=fetched,
        inserted=inserted,
        changed=changed,
        expired=0,
        expiry_skipped=True,
        error=error,
        finished_at=finished_at,
    )


def run_board_ingest(
    pool: ConnectionPool[Connection[TupleRow]],
    board: BoardConfig,
    *,
    client: PoliteHttpClient,
    registry: AdapterRegistry | None = None,
    ingest_config: IngestConfig | None = None,
    clock: Callable[[], datetime] | None = None,
) -> BoardRunReport:
    """Run one board's fetch, normalise, upsert, and safe expiry lifecycle without crashing callers."""
    active_registry = DEFAULT_REGISTRY if registry is None else registry
    active_config = load_limits().ingest if ingest_config is None else ingest_config

    source_id: int | None = None
    opened_run: SourceRunRecord | None = None
    db_run_started_at: datetime | None = None

    try:
        with pool.connection() as conn, conn.transaction():
            source_id = ensure_source(conn, board)
            db_now_row = conn.execute("SELECT now()").fetchone()
            db_run_started_at = _require_datetime(db_now_row[0], "now") if db_now_row is not None else None
            opened_run = open_source_run(
                conn,
                source_id,
                started_at=clock() if clock is not None else None,
            )

        raw_postings = active_registry.fetch_board(board, client)
        normalized, norm_error_types = _normalize_batch(raw_postings)
        fetched = len(raw_postings)
        if fetched > 0 and not normalized:
            err_kinds = ", ".join(sorted(set(norm_error_types)))
            raise ValueError(f"All {fetched} postings failed normalization ({err_kinds})")

        run_status: SourceRunStatus = "partial" if norm_error_types else "success"
        run_error = (
            f"{len(norm_error_types)} of {fetched} postings failed normalization "
            f"({', '.join(sorted(set(norm_error_types)))})"
            if norm_error_types
            else None
        )

        # Old postings are not loaded, but they still count as fetched: a complete fetch of a board full of old
        # postings must not look like a short one to the expiry gate.
        cutoff = posting_age_cutoff(active_config, now=clock() if clock is not None else datetime.now(UTC))
        recent = [posting for posting in normalized if is_recent(posting.posted_at, cutoff)]
        distinct_fetched = len({posting.external_id for posting in normalized})

        with pool.connection() as conn, conn.transaction():
            active_before = count_active_postings(conn, source_id=source_id)
            upsert_summary = upsert_postings(conn, source_id, recent)
            # The gate counts distinct postings: duplicate IDs in one fetch must not make it look complete.
            expiry = expire_missing_postings(
                conn,
                source_id=source_id,
                run_id=opened_run.id,
                run_started_at=db_run_started_at if db_run_started_at is not None else opened_run.started_at,
                run_status=run_status,
                fetched=distinct_fetched,
                active_before=active_before,
                ingest_config=active_config,
            )
            finished_run = finish_source_run(
                conn,
                run_id=opened_run.id,
                status=run_status,
                fetched=fetched,
                inserted=upsert_summary.inserted,
                changed=upsert_summary.changed,
                expired=expiry.expired_count,
                expiry_skipped=expiry.expiry_skipped,
                error=run_error,
                finished_at=clock() if clock is not None else None,
            )
    except Exception as exc:
        error_summary = _format_run_error(exc)
        log_event(
            "ingest.board.failed",
            level=logging.ERROR,
            source_kind=board.kind,
            board_token=board.board_token,
            run_id=opened_run.id if opened_run is not None else None,
            error_type=type(exc).__name__,
        )
        if opened_run is None or source_id is None:
            raise
        with pool.connection() as conn, conn.transaction():
            failed_run = fail_source_run(
                conn,
                run_id=opened_run.id,
                error=error_summary,
                finished_at=clock() if clock is not None else None,
            )
        return BoardRunReport(
            board=board,
            source_id=source_id,
            run=failed_run,
            jobs_enqueued=0,
            expiry=None,
        )

    log_event(
        "ingest.board.completed",
        source_kind=board.kind,
        board_token=board.board_token,
        run_id=finished_run.id,
        status=finished_run.status,
        fetched=finished_run.fetched,
        skipped_old=distinct_fetched - upsert_summary.fetched,
        inserted=finished_run.inserted,
        changed=finished_run.changed,
        expired=finished_run.expired,
        expiry_skipped=finished_run.expiry_skipped,
        jobs_enqueued=upsert_summary.jobs_enqueued,
        reactivated=upsert_summary.reactivated,
    )
    return BoardRunReport(
        board=board,
        source_id=source_id,
        run=finished_run,
        jobs_enqueued=upsert_summary.jobs_enqueued,
        reactivated=upsert_summary.reactivated,
        expiry=expiry,
    )


def run_boards_ingest(
    pool: ConnectionPool[Connection[TupleRow]],
    boards: Sequence[BoardConfig],
    *,
    client: PoliteHttpClient,
    registry: AdapterRegistry | None = None,
    ingest_config: IngestConfig | None = None,
    clock: Callable[[], datetime] | None = None,
) -> list[BoardRunReport]:
    """Ingest all enabled boards sequentially; one board failing never stops the others."""
    reports: list[BoardRunReport] = []
    unrecorded_failures = 0
    for board in boards:
        if not board.enabled:
            continue
        try:
            reports.append(
                run_board_ingest(
                    pool,
                    board,
                    client=client,
                    registry=registry,
                    ingest_config=ingest_config,
                    clock=clock,
                )
            )
        except Exception as exc:
            unrecorded_failures += 1
            log_event(
                "ingest.board.unrecorded_failure",
                level=logging.ERROR,
                source_kind=board.kind,
                board_token=board.board_token,
                error_type=type(exc).__name__,
            )
    log_event(
        "ingest.run.completed",
        boards_attempted=len(reports) + unrecorded_failures,
        boards_failed=sum(1 for r in reports if r.run.status == "failed") + unrecorded_failures,
        boards_partial=sum(1 for r in reports if r.run.status == "partial"),
        inserted_total=sum(r.run.inserted for r in reports),
        changed_total=sum(r.run.changed for r in reports),
        expired_total=sum(r.run.expired for r in reports),
    )
    return reports
