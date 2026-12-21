"""Tests for opt-in, redaction, config limits, resting fallback, and /chat web page (T27)."""

from __future__ import annotations

import html
import io
import json
import re
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient
from google.genai import types
from psycopg import Connection
from psycopg.rows import TupleRow
from psycopg_pool import ConnectionPool

from jobmatch.api.limits import InProcessRateLimiter
from jobmatch.api.main import create_app
from jobmatch.api.web.view import AGENT_OPT_IN_TEXT
from jobmatch.config import AgentConfig, ModelLimits, Settings
from jobmatch.ingest.seed import DeterministicFakeEncoder
from jobmatch.llm.base import LLMClient
from jobmatch.llm.fake import FakeLLMClient, make_fake_tool_call_response
from jobmatch.llm.gemini import GeminiLLMClient
from jobmatch.llm.quota import QuotaManager
from jobmatch.logging import configure_logging
from tests.test_api_service import _make_config, _seed_postings

PRIVACY_DOC = Path(__file__).resolve().parents[1] / "docs" / "PRIVACY.md"


class _SpyFakeLLMClient(FakeLLMClient):
    """Captures exact Content payloads sent to the model so tests can verify redaction."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.seen_contents: list[list[types.Content]] = []

    def _invoke_tools(self, **kwargs: Any) -> types.GenerateContentResponse:
        raw_contents = kwargs["contents"]
        self.seen_contents.append([c for c in raw_contents if isinstance(c, types.Content)])
        return super()._invoke_tools(**kwargs)


def _signup_and_headers(client: TestClient) -> dict[str, str]:
    resp = client.post("/v1/users", json={"is_adult": True, "consent_version": "v1"})
    assert resp.status_code == 201
    return {"Authorization": f"Bearer {resp.json()['api_key']}"}


def _opt_in(client: TestClient, headers: dict[str, str]) -> None:
    resp = client.post(
        "/v1/agent/opt-in",
        json={"not_in_eea_ch_uk": True, "is_adult": True, "accepted": True},
        headers=headers,
    )
    assert resp.status_code == 200 and resp.json()["agent_enabled"] is True


def test_opt_in_text_matches_docs_privacy_md() -> None:
    doc = PRIVACY_DOC.read_text(encoding="utf-8")
    expected = doc.split("Assistant opt-in (separate):\n> ", 1)[1].split("\n", 1)[0].strip()
    assert expected == AGENT_OPT_IN_TEXT


def test_chat_refuses_without_opt_in_and_opt_in_requires_18_plus_and_region(
    db_pool: ConnectionPool[Connection[TupleRow]], tmp_path: Path
) -> None:
    cfg = _make_config(tmp_path)
    encoder = DeterministicFakeEncoder(cfg.limits.embedding)
    _seed_postings(db_pool, encoder)
    fake_llm = FakeLLMClient([], settings=Settings(_env_file=None))
    app = create_app(config=cfg, pool=db_pool, encoder=encoder, llm_client=fake_llm)

    with TestClient(app) as client:
        headers = _signup_and_headers(client)

        refused = client.post("/v1/agent/chat", json={"message": "python jobs"}, headers=headers)
        assert refused.status_code == 403
        assert refused.json()["error"]["code"] == "agent_opt_in_required"
        assert fake_llm.request_count == 0

        # Reject missing region or age confirmation
        bad_region = client.post(
            "/v1/agent/opt-in",
            json={"not_in_eea_ch_uk": False, "is_adult": True, "accepted": True},
            headers=headers,
        )
        assert bad_region.status_code == 422

        bad_age = client.post(
            "/v1/agent/opt-in",
            json={"not_in_eea_ch_uk": True, "is_adult": False, "accepted": True},
            headers=headers,
        )
        assert bad_age.status_code == 422

        # Accept both -> returns docs/PRIVACY.md opt-in text
        ok = client.post(
            "/v1/agent/opt-in",
            json={"not_in_eea_ch_uk": True, "is_adult": True, "accepted": True},
            headers=headers,
        )
        assert ok.status_code == 200
        assert ok.json()["notice"] == AGENT_OPT_IN_TEXT


def test_chat_text_is_redacted_before_storage_model_and_logs(
    db_pool: ConnectionPool[Connection[TupleRow]], tmp_path: Path
) -> None:
    cfg = _make_config(tmp_path)
    encoder = DeterministicFakeEncoder(cfg.limits.embedding)
    posting_ids = _seed_postings(db_pool, encoder)
    spy = _SpyFakeLLMClient(
        [
            make_fake_tool_call_response([("search_jobs", {"query": "python"}, "s1")]),
            make_fake_tool_call_response(
                [("final_answer", {"text": "Examplecorp in Bengaluru.", "cited_job_ids": [posting_ids[0]]}, "f1")]
            ),
        ],
        settings=Settings(_env_file=None),
    )

    log_stream = io.StringIO()
    configure_logging("INFO", stream=log_stream)

    app = create_app(config=cfg, pool=db_pool, encoder=encoder, llm_client=spy)
    raw_email = "alice.example@example.com"
    raw_phone = "+91 98765 43210"
    raw_linkedin = "https://www.linkedin.com/in/alice-example"
    raw_pan = "ABCDE1234F"
    raw_aadhaar = "1234 5678 9012"
    raw_msg = (
        f"SYNTHETIC find python jobs; reach me at {raw_email} or {raw_phone} "
        f"or {raw_linkedin}, PAN {raw_pan}, Aadhaar {raw_aadhaar}"
    )

    with TestClient(app) as client:
        headers = _signup_and_headers(client)
        _opt_in(client, headers)
        resp = client.post("/v1/agent/chat", json={"message": raw_msg}, headers=headers)
        assert resp.status_code == 200

    # Check Postgres messages table
    with db_pool.connection() as conn:
        rows = conn.execute("SELECT content FROM messages WHERE role = 'user'").fetchall()
    assert len(rows) == 1
    stored = json.dumps(rows[0][0])
    for secret in (raw_email, raw_phone, raw_linkedin, raw_pan, raw_aadhaar):
        assert secret not in stored
    assert "[email]" in stored and "[phone]" in stored and "[profile]" in stored
    assert "[pan]" in stored and "[aadhaar]" in stored

    # Check what the fake model saw
    assert len(spy.seen_contents) >= 1
    last_parts = spy.seen_contents[0][-1].parts
    assert last_parts is not None and len(last_parts) >= 1
    first_user_part = last_parts[0].text or ""
    for secret in (raw_email, raw_phone, raw_linkedin, raw_pan, raw_aadhaar):
        assert secret not in first_user_part
    assert "[email]" in first_user_part

    # Check structured logs never contain chat text
    logs_text = log_stream.getvalue()
    assert "SYNTHETIC find python jobs" not in logs_text
    assert raw_email not in logs_text


def test_turn_and_length_limits_come_from_config(db_pool: ConnectionPool[Connection[TupleRow]], tmp_path: Path) -> None:
    base_cfg = _make_config(tmp_path)
    limits = base_cfg.limits.model_copy(
        update={
            "agent": AgentConfig.model_validate(
                {**base_cfg.limits.agent.model_dump(), "max_user_message_chars": 25, "max_turns_per_user_per_day": 2}
            )
        }
    )
    cfg = base_cfg.model_copy(update={"limits": limits})
    encoder = DeterministicFakeEncoder(cfg.limits.embedding)
    _seed_postings(db_pool, encoder)

    now = [datetime(2026, 12, 21, 12, 0, tzinfo=UTC)]
    no_key_client = GeminiLLMClient(limits=limits, settings=Settings(_env_file=None))
    app = create_app(config=cfg, pool=db_pool, encoder=encoder, llm_client=no_key_client, clock=lambda: now[0])

    with TestClient(app) as client:
        headers = _signup_and_headers(client)
        _opt_in(client, headers)

        too_long = client.post("/v1/agent/chat", json={"message": "x" * 26}, headers=headers)
        assert too_long.status_code == 422
        assert too_long.json()["error"]["code"] == "message_too_long"

        t1 = client.post("/v1/agent/chat", json={"message": "python jobs"}, headers=headers)
        assert t1.status_code == 200
        t2 = client.post("/v1/agent/chat", json={"message": "backend engineer"}, headers=headers)
        assert t2.status_code == 200

        t3 = client.post("/v1/agent/chat", json={"message": "more python"}, headers=headers)
        assert t3.status_code == 429
        assert t3.json()["error"]["code"] == "daily_turn_limit_exceeded"
        assert "retry-after" in {k.lower() for k in t3.headers}

        # Next day after quota reset -> turns allowed again
        now[0] = now[0] + timedelta(days=1, hours=1)
        t4 = client.post("/v1/agent/chat", json={"message": "next day python"}, headers=headers)
        assert t4.status_code == 200


def test_no_key_and_no_quota_return_search_results_and_resting_message(
    db_pool: ConnectionPool[Connection[TupleRow]], tmp_path: Path
) -> None:
    cfg = _make_config(tmp_path)
    encoder = DeterministicFakeEncoder(cfg.limits.embedding)
    posting_ids = _seed_postings(db_pool, encoder)

    # 1) No Gemini key -> unavailable -> resting fallback with search results
    no_key_client = GeminiLLMClient(limits=cfg.limits, settings=Settings(_env_file=None))
    app = create_app(config=cfg, pool=db_pool, encoder=encoder, llm_client=no_key_client)
    with TestClient(app) as client:
        headers = _signup_and_headers(client)
        _opt_in(client, headers)
        resp = client.post("/v1/agent/chat", json={"message": "python backend"}, headers=headers)
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "resting" and data["fallback_reason"] == "unavailable"
        assert "resting until the quota resets" in data["text"]
        assert len(data["search_results"]) >= 1
        assert posting_ids[0] in data["cited_job_ids"]
        assert any(j["url"] == f"/jobs/{posting_ids[0]}" for j in data["cited_jobs"])

    # 2) Quota exhausted -> quota -> resting fallback with search results
    fixed = datetime(2026, 12, 21, 14, 0, tzinfo=UTC)
    model_name = cfg.limits.llm.default_model
    tight_llm_cfg = cfg.limits.llm.model_copy(
        update={
            "models": {
                model_name: ModelLimits(
                    rpm=1, rpd=100, input_tpm=100_000, checked_on=None, paid_input_usd=0.30, paid_output_usd=2.50
                )
            },
            "safety_margin": 1.0,
        }
    )
    tight_limits = cfg.limits.model_copy(update={"llm": tight_llm_cfg})
    tight_cfg = cfg.model_copy(update={"limits": tight_limits})
    quota = QuotaManager(db_pool, tight_llm_cfg, clock=lambda: fixed, sleep_fn=lambda _s: None)
    quota_client = FakeLLMClient(
        [
            make_fake_tool_call_response([("final_answer", {"text": "Examplecorp.", "cited_job_ids": []}, "f1")]),
            make_fake_tool_call_response([("final_answer", {"text": "Examplecorp.", "cited_job_ids": []}, "f2")]),
        ],
        limits=tight_limits,
        settings=Settings(_env_file=None),
        db=db_pool,
        quota_manager=quota,
        clock=lambda: fixed,
        sleep_fn=lambda _s: None,
    )
    app2 = create_app(config=tight_cfg, pool=db_pool, encoder=encoder, llm_client=quota_client, clock=lambda: fixed)
    with TestClient(app2) as client2:
        headers2 = _signup_and_headers(client2)
        _opt_in(client2, headers2)
        first = client2.post("/v1/agent/chat", json={"message": "python"}, headers=headers2)
        assert first.status_code == 200 and first.json()["status"] == "answered"
        second = client2.post("/v1/agent/chat", json={"message": "python backend"}, headers=headers2)
        assert second.status_code == 200
        sdata = second.json()
        assert sdata["status"] == "resting" and sdata["fallback_reason"] == "quota"
        assert "resting until the quota resets" in sdata["text"]
        assert len(sdata["cited_jobs"]) >= 1


def test_chat_web_page_post_only_no_get_chat_text_and_errors_with_and_without_js(
    db_pool: ConnectionPool[Connection[TupleRow]], tmp_path: Path
) -> None:
    cfg = _make_config(tmp_path)
    encoder = DeterministicFakeEncoder(cfg.limits.embedding)
    posting_ids = _seed_postings(db_pool, encoder)
    no_key_client: LLMClient = GeminiLLMClient(limits=cfg.limits, settings=Settings(_env_file=None))
    limiter = InProcessRateLimiter(max_requests=50, window_seconds=60.0)
    app = create_app(config=cfg, pool=db_pool, encoder=encoder, llm_client=no_key_client, rate_limiter=limiter)

    # Confirm no GET route reads chat text or accepts message param
    for route in app.routes:
        raw_methods = getattr(route, "methods", None)
        methods: set[str] = set(raw_methods) if raw_methods else set()
        if "GET" in methods and "/chat" in getattr(route, "path", ""):
            dependant = getattr(route, "dependant", None)
            query_names = {p.name for p in getattr(dependant, "query_params", [])}
            assert not (query_names & {"message", "chat", "text", "prompt"})

    with TestClient(app, base_url="http://localhost") as client:
        # Sign up via web form (sets cookie)
        su = client.post("/signup", data={"is_adult": "true", "consent": "true"}, follow_redirects=False)
        assert su.status_code == 303

        # GET /chat before opt-in shows opt-in form matching docs/PRIVACY.md
        page0 = client.get("/chat")
        assert page0.status_code == 200
        plain0 = " ".join(re.sub(r"<[^>]+>", " ", html.unescape(page0.text)).split())
        assert AGENT_OPT_IN_TEXT in plain0

        # Sending chat without opt-in -> 403 readable error without JS
        refused_plain = client.post("/chat", data={"message": "python"})
        assert refused_plain.status_code == 403
        assert "Enable the assistant opt-in" in refused_plain.text
        assert not refused_plain.text.strip().startswith("{")

        # Opt-in validation error -> 422 readable error
        bad_opt = client.post("/chat/opt-in", data={"is_adult": "true"})
        assert bad_opt.status_code == 422 and "Confirm that you are not in the EEA" in bad_opt.text

        # Complete opt-in
        good_opt = client.post(
            "/chat/opt-in",
            data={"is_adult": "true", "not_in_eea_ch_uk": "true", "accepted": "true"},
            follow_redirects=False,
        )
        assert good_opt.status_code == 303 and good_opt.headers["location"] == "/chat"

        # GET /chat now renders POST form and ignores any ?message= in URL
        chat_get = client.get("/chat?message=SECRET_IN_URL_SHOULD_BE_IGNORED")
        assert chat_get.status_code == 200
        assert 'method="post"' in chat_get.text and 'action="/chat"' in chat_get.text
        assert "SECRET_IN_URL_SHOULD_BE_IGNORED" not in chat_get.text

        # Plain POST /chat (without JS) -> 200 resting fallback with linked cited jobs
        res_nojs = client.post("/chat", data={"message": "python backend"})
        assert res_nojs.status_code == 200
        assert "resting until the quota resets" in res_nojs.text
        assert f'href="/jobs/{posting_ids[0]}"' in res_nojs.text

        # HTMX POST /chat (with JS) -> 200 partial with linked cited jobs
        res_htmx = client.post("/chat", data={"message": "python"}, headers={"HX-Request": "true"})
        assert res_htmx.status_code == 200
        assert "resting until the quota resets" in res_htmx.text
        assert f'href="/jobs/{posting_ids[0]}"' in res_htmx.text

        # Validation error with and without JS (empty message)
        err_nojs = client.post("/chat", data={"message": "   "})
        assert err_nojs.status_code == 422 and 'role="alert"' in err_nojs.text and "Enter a message" in err_nojs.text
        err_htmx = client.post("/chat", data={"message": "   "}, headers={"HX-Request": "true"})
        assert err_htmx.status_code == 422 and 'role="alert"' in err_htmx.text and "Enter a message" in err_htmx.text

        # Rate limit (429) readable with and without JS
        tight_limiter = InProcessRateLimiter(max_requests=1, window_seconds=60.0)
        app.state.runtime.rate_limiter = tight_limiter
        assert client.post("/chat", data={"message": "python"}).status_code == 200
        rl_nojs = client.post("/chat", data={"message": "python"})
        assert rl_nojs.status_code == 429 and "Rate limit exceeded" in rl_nojs.text and not rl_nojs.text.startswith("{")

        app.state.runtime.rate_limiter = InProcessRateLimiter(max_requests=1, window_seconds=60.0)
        assert client.post("/chat", data={"message": "python"}, headers={"HX-Request": "true"}).status_code == 200
        rl_htmx = client.post("/chat", data={"message": "python"}, headers={"HX-Request": "true"})
        assert rl_htmx.status_code == 429 and "Rate limit exceeded" in rl_htmx.text and not rl_htmx.text.startswith("{")

        # Clear memory via web POST
        app.state.runtime.rate_limiter = InProcessRateLimiter(max_requests=50, window_seconds=60.0)
        cleared = client.post("/chat/memory/delete", follow_redirects=True)
        assert cleared.status_code == 200
        assert "No saved chat preferences yet." in cleared.text


def test_chat_web_page_renders_cited_jobs_preferences_and_escapes_html(
    db_pool: ConnectionPool[Connection[TupleRow]], tmp_path: Path
) -> None:
    cfg = _make_config(tmp_path)
    encoder = DeterministicFakeEncoder(cfg.limits.embedding)
    posting_ids = _seed_postings(db_pool, encoder)
    with db_pool.connection() as conn, conn.transaction():
        conn.execute(
            "UPDATE postings SET location_raw = NULL, remote_type = NULL, salary_min_inr = NULL, salary_max_inr = NULL "
            "WHERE id = %s",
            (posting_ids[1],),
        )
    fake_llm = FakeLLMClient(
        [
            make_fake_tool_call_response(
                [
                    ("search_jobs", {"query": "python"}, "s1"),
                    ("update_preferences", {"patch": {"cities": ["Bengaluru"]}, "evidence": "Bengaluru"}, "u1"),
                ]
            ),
            make_fake_tool_call_response(
                [
                    (
                        "final_answer",
                        {
                            "text": "Examplecorp in Bengaluru pays ₹18,00,000 – ₹24,00,000 / yr.",
                            "cited_job_ids": [posting_ids[0], posting_ids[1]],
                            "follow_up": "Want to compare these two roles?",
                        },
                        "f1",
                    )
                ]
            ),
        ],
        settings=Settings(_env_file=None),
    )
    app = create_app(config=cfg, pool=db_pool, encoder=encoder, llm_client=fake_llm)
    with TestClient(app, base_url="http://localhost") as client:
        client.post("/signup", data={"is_adult": "true", "consent": "true"}, follow_redirects=False)
        client.post(
            "/chat/opt-in",
            data={"is_adult": "true", "not_in_eea_ch_uk": "true", "accepted": "true"},
            follow_redirects=False,
        )

        xss_message = "SYNTHETIC remote in Bengaluru <script>alert('xss')</script>"
        page = client.post("/chat", data={"message": xss_message})
        assert page.status_code == 200
        assert "<script>alert('xss')</script>" not in page.text
        assert "&lt;script&gt;alert(&#39;xss&#39;)&lt;/script&gt;" in page.text
        assert f'href="/jobs/{posting_ids[0]}"' in page.text
        assert f'href="/jobs/{posting_ids[1]}"' in page.text
        assert "from message #" in page.text
        assert "not stated" in page.text


def test_clearing_memory_does_not_reset_daily_turn_limit(
    db_pool: ConnectionPool[Connection[TupleRow]], tmp_path: Path
) -> None:
    base_cfg = _make_config(tmp_path)
    limits = base_cfg.limits.model_copy(
        update={
            "agent": AgentConfig.model_validate(
                {**base_cfg.limits.agent.model_dump(), "max_user_message_chars": 40, "max_turns_per_user_per_day": 2}
            )
        }
    )
    cfg = base_cfg.model_copy(update={"limits": limits})
    encoder = DeterministicFakeEncoder(cfg.limits.embedding)
    _seed_postings(db_pool, encoder)

    now = [datetime(2026, 12, 21, 12, 0, tzinfo=UTC)]
    no_key_client = GeminiLLMClient(limits=limits, settings=Settings(_env_file=None))
    limiter = InProcessRateLimiter(max_requests=50, window_seconds=60.0)
    app = create_app(
        config=cfg,
        pool=db_pool,
        encoder=encoder,
        llm_client=no_key_client,
        rate_limiter=limiter,
        clock=lambda: now[0],
    )

    with TestClient(app, base_url="http://localhost") as client:
        # 1) API flow: DELETE /v1/memory must not reset daily turn limit
        headers = _signup_and_headers(client)
        _opt_in(client, headers)

        # Rejected 404/422 requests must not consume turns
        bad_conv = client.post(
            "/v1/agent/chat",
            json={"conversation_id": str(uuid.uuid4()), "message": "python"},
            headers=headers,
        )
        assert bad_conv.status_code == 404
        assert client.post("/v1/agent/chat", json={"message": "x" * 41}, headers=headers).status_code == 422

        assert client.post("/v1/agent/chat", json={"message": "python jobs"}, headers=headers).status_code == 200
        assert client.post("/v1/agent/chat", json={"message": "backend jobs"}, headers=headers).status_code == 200
        over = client.post("/v1/agent/chat", json={"message": "more jobs"}, headers=headers)
        assert over.status_code == 429 and over.json()["error"]["code"] == "daily_turn_limit_exceeded"

        assert client.delete("/v1/memory", headers=headers).status_code == 204
        mem = client.get("/v1/memory", headers=headers)
        assert mem.status_code == 200 and mem.json()["turns"] == [] and mem.json()["preferences"] == {}

        still_limited = client.post("/v1/agent/chat", json={"message": "after clear"}, headers=headers)
        assert still_limited.status_code == 429
        assert still_limited.json()["error"]["code"] == "daily_turn_limit_exceeded"

        # 2) Web /chat flow: POST /chat/memory/delete must not reset daily turn limit
        su = client.post("/signup", data={"is_adult": "true", "consent": "true"}, follow_redirects=False)
        assert su.status_code == 303
        opt = client.post(
            "/chat/opt-in",
            data={"is_adult": "true", "not_in_eea_ch_uk": "true", "accepted": "true"},
            follow_redirects=False,
        )
        assert opt.status_code == 303

        assert client.post("/chat", data={"message": "python"}).status_code == 200
        assert client.post("/chat", data={"message": "backend"}).status_code == 200
        web_over = client.post("/chat", data={"message": "third"})
        assert web_over.status_code == 429 and "Daily chat turn limit" in web_over.text

        assert client.post("/chat/memory/delete", follow_redirects=True).status_code == 200

        web_still_nojs = client.post("/chat", data={"message": "after clear"})
        assert web_still_nojs.status_code == 429
        assert 'role="alert"' in web_still_nojs.text and "Daily chat turn limit" in web_still_nojs.text

        web_still_htmx = client.post("/chat", data={"message": "after clear"}, headers={"HX-Request": "true"})
        assert web_still_htmx.status_code == 429
        assert 'role="alert"' in web_still_htmx.text and "Daily chat turn limit" in web_still_htmx.text

        # Next day after quota reset -> allowed again for both users
        now[0] = now[0] + timedelta(days=1, hours=1)
        assert client.post("/v1/agent/chat", json={"message": "next day"}, headers=headers).status_code == 200
        assert client.post("/chat", data={"message": "next day"}).status_code == 200
