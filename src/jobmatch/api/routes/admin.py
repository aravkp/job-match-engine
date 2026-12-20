"""Operator-only admin routes (POST /admin/ingest, GET /admin/runs)."""

from __future__ import annotations

from datetime import datetime
from typing import Annotated

from fastapi import APIRouter, Depends, Query
from psycopg import Connection
from psycopg.rows import TupleRow
from psycopg_pool import ConnectionPool

from jobmatch.api.auth import require_admin_key
from jobmatch.api.errors import ApiError
from jobmatch.api.runtime import AppRuntime, get_pool, get_runtime
from jobmatch.api.schemas import AdminIngestResponse, AdminRunsResponse, AdminSourceRunItem
from jobmatch.db.sql import get_query
from jobmatch.ingest.expire import SourceRunStatus

router = APIRouter(
    prefix="/admin",
    tags=["admin"],
    dependencies=[Depends(require_admin_key)],
)


def _require_run_status(value: object) -> SourceRunStatus:
    if value == "running":
        return "running"
    if value == "success":
        return "success"
    if value == "partial":
        return "partial"
    if value == "failed":
        return "failed"
    raise ValueError(f"Unexpected source_runs.status value: {value!r}")


def _require_dt(value: object, field: str) -> datetime:
    if not isinstance(value, datetime):
        raise TypeError(f"Expected datetime for {field}, got {type(value).__name__}")
    return value


def _opt_dt(value: object, field: str) -> datetime | None:
    if value is None:
        return None
    return _require_dt(value, field)


@router.post("/ingest", response_model=AdminIngestResponse)
def admin_ingest(
    runtime: Annotated[AppRuntime, Depends(get_runtime)],
    pool: Annotated[ConnectionPool[Connection[TupleRow]], Depends(get_pool)],
) -> AdminIngestResponse:
    """Trigger one full enabled-board ingestion run."""
    try:
        result = runtime.ingest_runner(pool)
    except FileNotFoundError as exc:
        raise ApiError(
            status_code=400,
            code="boards_not_configured",
            message=str(exc),
        ) from exc

    return AdminIngestResponse(
        triggered_at=result.triggered_at,
        status=result.status,
        boards_attempted=result.boards_attempted,
        boards_succeeded=result.boards_succeeded,
        boards_partial=result.boards_partial,
        boards_failed=result.boards_failed,
        inserted_total=result.inserted_total,
        changed_total=result.changed_total,
        expired_total=result.expired_total,
        jobs_enqueued_total=result.jobs_enqueued_total,
        dedup_summary=result.dedup_summary,
        lexeme_df_count=result.lexeme_df_count,
        expired_embeddings_deleted=result.expired_embeddings_deleted,
    )


@router.get("/runs", response_model=AdminRunsResponse)
def admin_runs(
    pool: Annotated[ConnectionPool[Connection[TupleRow]], Depends(get_pool)],
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
    source_id: Annotated[int | None, Query(gt=0)] = None,
) -> AdminRunsResponse:
    """Return recent source_runs joined with source metadata."""
    with pool.connection() as conn:
        rows = conn.execute(
            get_query("list_admin_source_runs", "api.sql"),
            {"limit": limit, "source_id": source_id},
        ).fetchall()

    runs: list[AdminSourceRunItem] = []
    for row in rows:
        runs.append(
            AdminSourceRunItem(
                id=int(str(row[0])),
                source_id=int(str(row[1])),
                source_kind=str(row[2]),
                board_token=str(row[3]),
                display_name=str(row[4]),
                started_at=_require_dt(row[5], "started_at"),
                finished_at=_opt_dt(row[6], "finished_at"),
                status=_require_run_status(row[7]),
                fetched=int(str(row[8])),
                inserted=int(str(row[9])),
                changed=int(str(row[10])),
                expired=int(str(row[11])),
                expiry_skipped=bool(row[12]),
                error=str(row[13]) if row[13] is not None else None,
            )
        )
    return AdminRunsResponse(runs=runs)
