"""Operator-only views: GET /metrics (Prometheus text) and GET /status (an HTML page). Both need the admin key."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, Request, Response
from fastapi.responses import HTMLResponse
from prometheus_client import CONTENT_TYPE_LATEST

from jobmatch.api.auth import require_admin_key
from jobmatch.api.routes.web import _base_context, templates
from jobmatch.api.runtime import AppRuntime, get_pool, get_runtime
from jobmatch.ops.metrics import OpsSnapshot, collect_snapshot, render_prometheus

router = APIRouter(tags=["ops"], dependencies=[Depends(require_admin_key)])


def _snapshot(runtime: AppRuntime) -> OpsSnapshot:
    pool = get_pool(runtime)
    with pool.connection() as conn:
        return collect_snapshot(
            conn,
            now=runtime.clock(),
            llm_config=runtime.config.limits.llm,
            request_stats=runtime.request_stats,
        )


@router.get("/metrics", include_in_schema=False)
def metrics(runtime: Annotated[AppRuntime, Depends(get_runtime)]) -> Response:
    """Prometheus text format: ingestion, search stage latency, HTTP errors, LLM use. Operator only."""
    return Response(
        content=render_prometheus(_snapshot(runtime)),
        media_type=CONTENT_TYPE_LATEST,
        headers={"Cache-Control": "no-store"},
    )


@router.get("/status", response_class=HTMLResponse, include_in_schema=False)
def status_page(request: Request, runtime: Annotated[AppRuntime, Depends(get_runtime)]) -> HTMLResponse:
    """One page for the operator: ingestion per source, latency per stage, error rate, LLM use today."""
    snapshot = _snapshot(runtime)
    return templates.TemplateResponse(
        request,
        "status.html",
        context={**_base_context(runtime, signed_in=False), "s": snapshot},
        headers={"Cache-Control": "no-store"},
    )
