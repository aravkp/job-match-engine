"""Tests for jobmatch.logging."""

from __future__ import annotations

import inspect
import io
import json
from datetime import datetime

import pytest

from jobmatch.logging import configure_logging, get_request_id, log_event, request_id_context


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
