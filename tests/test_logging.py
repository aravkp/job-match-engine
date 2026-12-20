"""Tests for jobmatch.logging."""

from __future__ import annotations

import inspect
import io
import json
import logging
from datetime import datetime

import pytest

from jobmatch.logging import (
    configure_logging,
    get_request_id,
    install_access_log_sanitizer,
    log_event,
    request_id_context,
)


def test_log_event_emits_json_with_request_id() -> None:
    buf = io.StringIO()
    logger = configure_logging(level="INFO", stream=buf)

    assert get_request_id() is None
    with request_id_context("req-42"):
        assert get_request_id() == "req-42"
        log_event("search.completed", logger=logger, k=10, degraded=False)
    assert get_request_id() is None

    lines = [line for line in buf.getvalue().splitlines() if line.strip()]
    assert len(lines) == 1
    record = json.loads(lines[0])

    assert record["request_id"] == "req-42"
    assert record["event"] == "search.completed"
    assert record["level"] == "INFO"
    assert record["k"] == 10
    assert record["degraded"] is False
    datetime.fromisoformat(record["ts"])


def test_log_event_has_no_parameter_for_user_free_text() -> None:
    sig = inspect.signature(log_event)
    disallowed_param_names = {
        "message",
        "msg",
        "text",
        "free_text",
        "user_text",
        "query",
        "query_text",
        "chat_text",
        "resume",
        "resume_text",
        "profile",
        "profile_values",
        "prompt",
    }
    assert set(sig.parameters.keys()).isdisjoint(disallowed_param_names)

    buf = io.StringIO()
    logger = configure_logging(level="INFO", stream=buf)
    with pytest.raises(ValueError, match="Disallowed log field"):
        log_event("bad.log", logger=logger, query="sensitive")
    with pytest.raises(ValueError, match="Disallowed log field"):
        log_event("bad.log", logger=logger, chat_text="sensitive")
    with pytest.raises(ValueError, match="Disallowed log field"):
        log_event("bad.log", logger=logger, resume_text="sensitive")
    with pytest.raises(ValueError, match="Disallowed log field"):
        log_event("bad.log", logger=logger, profile="sensitive")
    with pytest.raises(ValueError, match="Disallowed log field"):
        log_event("bad.log", logger=logger, message="sensitive")


def test_install_access_log_sanitizer_strips_query_string() -> None:
    install_access_log_sanitizer()
    access_logger = logging.getLogger("uvicorn.access")
    buf = io.StringIO()
    handler = logging.StreamHandler(buf)
    old_handlers = list(access_logger.handlers)
    old_level = access_logger.level
    old_propagate = access_logger.propagate
    access_logger.handlers = [handler]
    access_logger.setLevel(logging.INFO)
    access_logger.propagate = False
    try:
        access_logger.info(
            '%s - "%s %s HTTP/%s" %d',
            "127.0.0.1:54321",
            "GET",
            "/?query=privatemarker&cities=Pune&min_salary_inr=1234567",
            "1.1",
            200,
        )
    finally:
        access_logger.handlers = old_handlers
        access_logger.setLevel(old_level)
        access_logger.propagate = old_propagate

    output = buf.getvalue()
    assert '127.0.0.1:54321 - "GET / HTTP/1.1" 200' in output
    assert "privatemarker" not in output
    assert "Pune" not in output
    assert "1234567" not in output
    assert "?" not in output
