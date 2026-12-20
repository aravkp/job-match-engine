"""Structured JSON logging with a request_id contextvar and no free-text user input."""

from __future__ import annotations

import json
import logging
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar, Token
from datetime import UTC, datetime
from typing import TextIO
from uuid import uuid4

LogValue = str | int | float | bool | None

_request_id_var: ContextVar[str | None] = ContextVar("request_id", default=None)

_FORBIDDEN_FIELDS = frozenset(
    {
        "query",
        "query_text",
        "chat_text",
        "message",
        "msg",
        "text",
        "free_text",
        "user_text",
        "resume",
        "resume_text",
        "profile",
        "profile_values",
        "prompt",
    }
)
_RESERVED_ENVELOPE_KEYS = frozenset({"ts", "level", "logger", "event", "request_id", "exc_info"})


def get_request_id() -> str | None:
    """Return the active request_id for the current execution context."""
    return _request_id_var.get()


def set_request_id(request_id: str | None) -> Token[str | None]:
    """Set the active request_id and return a reset token."""
    return _request_id_var.set(request_id)


def reset_request_id(token: Token[str | None]) -> None:
    """Restore the request_id to its previous value."""
    _request_id_var.reset(token)


@contextmanager
def request_id_context(request_id: str | None = None) -> Iterator[str]:
    """Bind a request_id for the duration of a block."""
    effective_id = uuid4().hex if request_id is None else request_id
    token = set_request_id(effective_id)
    try:
        yield effective_id
    finally:
        reset_request_id(token)


class JsonFormatter(logging.Formatter):
    """Format log records as single-line JSON objects including request_id."""

    def format(self, record: logging.LogRecord) -> str:
        event_obj = getattr(record, "jm_event", None)
        event_name = event_obj if isinstance(event_obj, str) else record.getMessage()

        payload: dict[str, object] = {
            "ts": datetime.now(UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "event": event_name,
            "request_id": get_request_id(),
        }

        fields_obj = getattr(record, "jm_fields", None)
        if isinstance(fields_obj, dict):
            for key, value in fields_obj.items():
                payload[str(key)] = value

        if record.exc_info:
            payload["exc_info"] = self.formatException(record.exc_info)

        return json.dumps(payload, separators=(",", ":"), default=str)


def configure_logging(level: str = "INFO", stream: TextIO | None = None) -> logging.Logger:
    """Configure the jobmatch logger to emit JSON lines."""
    target_stream = sys.stderr if stream is None else stream
    logger = logging.getLogger("jobmatch")
    logger.setLevel(level.upper())
    logger.propagate = False
    logger.handlers.clear()

    handler = logging.StreamHandler(target_stream)
    handler.setFormatter(JsonFormatter())
    logger.addHandler(handler)
    install_access_log_sanitizer()
    return logger


class _StripQueryStringFilter(logging.Filter):
    """Strip URL query strings from uvicorn.access log records so queries/filters never reach logs."""

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.args, tuple) and len(record.args) == 5:
            client_addr, method, full_path, http_version, status_code = record.args
            if isinstance(full_path, str) and "?" in full_path:
                record.args = (
                    client_addr,
                    method,
                    full_path.split("?", 1)[0],
                    http_version,
                    status_code,
                )
        return True


def install_access_log_sanitizer() -> None:
    """Attach the query-string stripping filter to uvicorn.access idempotently."""
    access_logger = logging.getLogger("uvicorn.access")
    if not any(isinstance(existing, _StripQueryStringFilter) for existing in access_logger.filters):
        access_logger.addFilter(_StripQueryStringFilter())


def log_event(
    event: str,
    *,
    level: int = logging.INFO,
    logger: logging.Logger | None = None,
    **fields: LogValue,
) -> None:
    """Emit a structured event log with scalar fields and no free-text user input."""
    if not event:
        raise ValueError("event must be a non-empty string")
    for key in fields:
        lowered = key.lower()
        if lowered in _FORBIDDEN_FIELDS:
            raise ValueError(f"Disallowed log field '{key}': user free text and profile values must not be logged")
        if lowered in _RESERVED_ENVELOPE_KEYS:
            raise ValueError(f"Reserved log envelope key '{key}' cannot be passed as a field")

    target_logger = logging.getLogger("jobmatch") if logger is None else logger
    target_logger.log(level, event, extra={"jm_event": event, "jm_fields": fields})
