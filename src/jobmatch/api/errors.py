"""Typed JSON API error models, exception classes, and FastAPI exception handlers."""

from __future__ import annotations

import logging
from collections.abc import Sequence

import psycopg
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from psycopg_pool import PoolTimeout
from pydantic import BaseModel, ConfigDict, ValidationError
from starlette.exceptions import HTTPException as StarletteHTTPException

from jobmatch.db.pool import DatabaseUnavailableError
from jobmatch.logging import get_request_id, log_event

_STATUS_TO_CODE: dict[int, str] = {
    400: "bad_request",
    401: "unauthorized",
    403: "forbidden",
    404: "not_found",
    405: "method_not_allowed",
    409: "conflict",
    422: "validation_error",
    429: "rate_limited",
    503: "service_unavailable",
}


class ErrorDetail(BaseModel):
    """Typed error body returned inside {"error": ...}."""

    model_config = ConfigDict(extra="forbid")

    code: str
    message: str
    request_id: str | None = None


class ErrorResponse(BaseModel):
    """Top-level error envelope for all HTTP API errors."""

    model_config = ConfigDict(extra="forbid")

    error: ErrorDetail


class ApiError(Exception):
    """Application exception rendered as a typed JSON error with request_id."""

    def __init__(
        self,
        *,
        status_code: int,
        code: str,
        message: str,
        headers: dict[str, str] | None = None,
    ) -> None:
        self.status_code = status_code
        self.code = code
        self.message = message
        self.headers = headers
        super().__init__(message)


def resolve_request_id(request: Request) -> str | None:
    """Resolve the active request_id from request state or logging context."""
    state_id = getattr(request.state, "request_id", None)
    if isinstance(state_id, str) and state_id:
        return state_id
    return get_request_id()


def make_error_response(
    *,
    status_code: int,
    code: str,
    message: str,
    request_id: str | None,
    headers: dict[str, str] | None = None,
) -> JSONResponse:
    """Build a JSONResponse matching {"error": {"code", "message", "request_id"}}."""
    merged_headers = dict(headers) if headers else {}
    if request_id and "X-Request-ID" not in merged_headers:
        merged_headers["X-Request-ID"] = request_id
    payload = ErrorResponse(
        error=ErrorDetail(
            code=code,
            message=message,
            request_id=request_id,
        )
    )
    return JSONResponse(
        status_code=status_code,
        content=payload.model_dump(mode="json"),
        headers=merged_headers or None,
    )


def _format_validation_errors(errors: Sequence[object]) -> str:
    # Include only field locations and messages; never echo raw input values (which may contain queries/filters).
    parts: list[str] = []
    for err in errors:
        if not isinstance(err, dict):
            continue
        loc_raw = err.get("loc")
        loc = ".".join(str(item) for item in loc_raw) if isinstance(loc_raw, (list, tuple)) else "request"
        msg = str(err.get("msg", "Invalid value"))
        parts.append(f"{loc}: {msg}")
    return "; ".join(parts) if parts else "Request validation failed."


def register_exception_handlers(app: FastAPI) -> None:
    """Attach typed error handlers for API errors, validation errors, DB unavailability, and 500s."""

    @app.exception_handler(ApiError)
    async def _handle_api_error(request: Request, exc: ApiError) -> JSONResponse:
        return make_error_response(
            status_code=exc.status_code,
            code=exc.code,
            message=exc.message,
            request_id=resolve_request_id(request),
            headers=exc.headers,
        )

    @app.exception_handler(RequestValidationError)
    async def _handle_request_validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
        return make_error_response(
            status_code=422,
            code="validation_error",
            message=_format_validation_errors(exc.errors()),
            request_id=resolve_request_id(request),
        )

    @app.exception_handler(ValidationError)
    async def _handle_pydantic_validation_error(request: Request, exc: ValidationError) -> JSONResponse:
        return make_error_response(
            status_code=422,
            code="validation_error",
            message=_format_validation_errors(exc.errors()),
            request_id=resolve_request_id(request),
        )

    @app.exception_handler(StarletteHTTPException)
    async def _handle_http_exception(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        code = _STATUS_TO_CODE.get(exc.status_code, f"http_{exc.status_code}")
        detail = exc.detail if isinstance(exc.detail, str) and exc.detail else "Request failed."
        headers = {str(k): str(v) for k, v in exc.headers.items()} if exc.headers else None
        return make_error_response(
            status_code=exc.status_code,
            code=code,
            message=detail,
            request_id=resolve_request_id(request),
            headers=headers,
        )

    @app.exception_handler(DatabaseUnavailableError)
    async def _handle_db_unavailable(request: Request, exc: DatabaseUnavailableError) -> JSONResponse:
        log_event("api.database_unavailable", level=logging.ERROR, error_type=type(exc).__name__)
        return make_error_response(
            status_code=503,
            code="database_unavailable",
            message="Database is temporarily unavailable.",
            request_id=resolve_request_id(request),
        )

    @app.exception_handler(PoolTimeout)
    async def _handle_pool_timeout(request: Request, exc: PoolTimeout) -> JSONResponse:
        log_event("api.database_pool_timeout", level=logging.ERROR, error_type=type(exc).__name__)
        return make_error_response(
            status_code=503,
            code="database_unavailable",
            message="Database connection pool timed out.",
            request_id=resolve_request_id(request),
        )

    @app.exception_handler(psycopg.OperationalError)
    async def _handle_pg_operational_error(request: Request, exc: psycopg.OperationalError) -> JSONResponse:
        log_event("api.database_operational_error", level=logging.ERROR, error_type=type(exc).__name__)
        return make_error_response(
            status_code=503,
            code="database_unavailable",
            message="Database is temporarily unavailable.",
            request_id=resolve_request_id(request),
        )

    @app.exception_handler(psycopg.Error)
    async def _handle_pg_error(request: Request, exc: psycopg.Error) -> JSONResponse:
        log_event("api.database_error", level=logging.ERROR, error_type=type(exc).__name__)
        return make_error_response(
            status_code=500,
            code="database_error",
            message="A database error occurred.",
            request_id=resolve_request_id(request),
        )

    @app.exception_handler(Exception)
    async def _handle_unexpected_error(request: Request, exc: Exception) -> JSONResponse:
        log_event("api.unhandled_error", level=logging.ERROR, error_type=type(exc).__name__)
        return make_error_response(
            status_code=500,
            code="internal_error",
            message="An unexpected error occurred.",
            request_id=resolve_request_id(request),
        )
