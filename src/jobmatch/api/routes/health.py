"""Liveness (/healthz) and dependency readiness (/readyz) endpoints."""

from __future__ import annotations

from datetime import datetime
from typing import Annotated, Literal

import psycopg
from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse
from psycopg_pool import PoolTimeout

from jobmatch.api.errors import resolve_request_id
from jobmatch.api.runtime import AppRuntime, get_runtime
from jobmatch.api.schemas import (
    ComponentStatus,
    HealthResponse,
    IngestReadinessStatus,
    ReadinessResponse,
)
from jobmatch.db.pool import DatabaseUnavailableError
from jobmatch.db.sql import get_query
from jobmatch.embed.fetch import ModelFilesMissingError, ModelIntegrityError
from jobmatch.queue.jobs import ensure_utc

router = APIRouter(tags=["health"])


@router.get("/healthz", response_model=HealthResponse)
def healthz() -> HealthResponse:
    """Return 200 OK when the API process is alive."""
    return HealthResponse(status="ok")


@router.get("/readyz", response_model=ReadinessResponse)
def readyz(request: Request, runtime: Annotated[AppRuntime, Depends(get_runtime)]) -> JSONResponse:
    """Check Postgres connectivity, embedding model availability, and last-ingest age."""
    now = ensure_utc(runtime.clock())
    max_age_hours = runtime.config.limits.api.readyz_max_ingest_age_hours
    max_age_seconds = max_age_hours * 3600.0

    db_ok = False
    db_detail: str | None = None
    last_ingest_at: datetime | None = None
    last_ingest_age_seconds: float | None = None
    ingest_ok = False
    ingest_status: Literal["ok", "never_run", "stale", "unknown"] = "unknown"

    if runtime.pool is None:
        db_detail = "database_not_configured"
    else:
        try:
            with runtime.pool.connection() as conn:
                conn.execute("SELECT 1")
                row = conn.execute(get_query("get_latest_successful_ingest_at", "api.sql")).fetchone()
            db_ok = True
            raw_ts = row[0] if row is not None else None
            if isinstance(raw_ts, datetime):
                last_ingest_at = ensure_utc(raw_ts)
                last_ingest_age_seconds = round(max(0.0, (now - last_ingest_at).total_seconds()), 3)
                if last_ingest_age_seconds > max_age_seconds:
                    ingest_status = "stale"
                    ingest_ok = False
                else:
                    ingest_status = "ok"
                    ingest_ok = True
            else:
                ingest_status = "never_run"
                ingest_ok = True
        except (DatabaseUnavailableError, PoolTimeout, psycopg.Error, OSError):
            db_ok = False
            db_detail = "database_unavailable"
            ingest_status = "unknown"
            ingest_ok = False

    emb_ok = False
    emb_detail: str | None = None
    emb_model = runtime.config.limits.embedding.name
    try:
        encoder = runtime.resolve_encoder()
        emb_ok = True
        emb_model = encoder.config.name
    except (ModelFilesMissingError, ModelIntegrityError, OSError, RuntimeError, ValueError) as exc:
        emb_ok = False
        emb_detail = type(exc).__name__

    overall_ready = db_ok and emb_ok and ingest_ok
    payload = ReadinessResponse(
        ready=overall_ready,
        request_id=resolve_request_id(request),
        database=ComponentStatus(ok=db_ok, detail=db_detail),
        embedder=ComponentStatus(ok=emb_ok, detail=emb_detail, model=emb_model),
        last_ingest_at=last_ingest_at,
        last_ingest_age_seconds=last_ingest_age_seconds,
        ingest=IngestReadinessStatus(
            ok=ingest_ok,
            status=ingest_status,
            last_ingest_at=last_ingest_at,
            last_ingest_age_seconds=last_ingest_age_seconds,
            max_age_hours=max_age_hours,
        ),
    )
    return JSONResponse(
        status_code=200 if overall_ready else 503,
        content=payload.model_dump(mode="json"),
    )
