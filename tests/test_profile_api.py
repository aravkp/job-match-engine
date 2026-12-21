"""API and web tests for profiles and resume drafts, including the Phase 6 resume sentinel check."""

from __future__ import annotations

import io
import json
import logging
import re
import socket
import tempfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from uuid import UUID

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from psycopg import Connection, sql
from psycopg.rows import TupleRow
from psycopg_pool import ConnectionPool

from jobmatch.api.main import create_app
from jobmatch.ingest.seed import DeterministicFakeEncoder
from jobmatch.logging import configure_logging
from jobmatch.models.profile import MAX_SALARY_INR, Profile
from jobmatch.profile.to_query import profile_to_query
from tests._pdf import make_pdf
from tests.test_api_service import _make_config, _seed_postings

SENTINEL = "ResumeSentinelQX7731"
RESUME_LINES = [
    f"SYNTHETIC {SENTINEL} Kumar",
    f"{SENTINEL.lower()}@example.invalid | Bengaluru, India | +91 90000 00000",
    "Open to remote roles.",
    "Skills",
    f"Python, FastAPI, PostgreSQL, {SENTINEL}",
    "Experience",
    f"Backend Engineer at {SENTINEL} Labs   2023 - Present",
    "Education",
    "B.Tech   2019 - 2023",
]
RESUME_TEXT = "\n".join(RESUME_LINES)


@pytest.fixture()
def client(db_pool: ConnectionPool[Connection[TupleRow]], tmp_path: Path) -> Iterator[TestClient]:
    cfg = _make_config(tmp_path)
    encoder = DeterministicFakeEncoder(cfg.limits.embedding)
    _seed_postings(db_pool, encoder)
    app = create_app(config=cfg, pool=db_pool, encoder=encoder)
    with TestClient(app) as test_client:
        yield test_client


def _signup(client: TestClient) -> tuple[dict[str, str], UUID]:
    resp = client.post("/v1/users", json={"is_adult": True, "consent_version": "2026-12"})
    assert resp.status_code == 201
    return {"Authorization": f"Bearer {resp.json()['api_key']}"}, UUID(resp.json()["user_id"])


def _row_counts(pool: ConnectionPool[Connection[TupleRow]]) -> dict[str, int]:
    with pool.connection() as conn:
        tables = [
            r[0]
            for r in conn.execute(
                "SELECT tablename FROM pg_tables WHERE schemaname = 'public' AND tablename <> 'alembic_version'"
            ).fetchall()
        ]
        counts: dict[str, int] = {}
        for table in tables:
            row = conn.execute(sql.SQL("SELECT count(*) FROM {}").format(sql.Identifier(table))).fetchone()
            counts[table] = int(row[0]) if row is not None else 0
        return counts


def _tables_containing(pool: ConnectionPool[Connection[TupleRow]], needle: str) -> list[str]:
    """Every public table whose rows, as text, contain `needle` as text or as hex bytes (bytea columns)."""
    hex_needle = needle.encode().hex()
    hits: list[str] = []
    with pool.connection() as conn:
        tables = [r[0] for r in conn.execute("SELECT tablename FROM pg_tables WHERE schemaname = 'public'").fetchall()]
        for table in tables:
            row = conn.execute(
                sql.SQL("SELECT count(*) FROM {} t WHERE t::text ILIKE %s OR t::text ILIKE %s").format(
                    sql.Identifier(table)
                ),
                (f"%{needle}%", f"%{hex_needle}%"),
            ).fetchone()
            if row is not None and row[0]:
                hits.append(table)
    return hits


# ---------- GET/PUT /v1/profile ----------


def test_get_and_put_profile_round_trip_and_feed_the_pinned_query_template(client: TestClient) -> None:
    headers, _ = _signup(client)
    assert client.get("/v1/profile").status_code == 401 or "Authorization" not in client.headers
    empty = client.get("/v1/profile", headers=headers)
    assert empty.status_code == 200 and empty.json() == {"profile": None, "updated_at": None}

    body = {
        "skills": ["Python", "PostgreSQL"],
        "years_experience": 7,
        "seniority": ["senior"],
        "locations": {"countries": ["IN"], "cities": ["Pune"], "remote_ok": True},
        "min_salary_inr": 1_234_567,
        "target_role": "backend engineer",
    }
    put = client.put("/v1/profile", json=body, headers=headers)
    assert put.status_code == 200
    saved = Profile.model_validate(put.json()["profile"])
    got = client.get("/v1/profile", headers=headers).json()
    assert Profile.model_validate(got["profile"]) == saved and got["updated_at"] is not None
    assert saved.years_experience == 7 and saved.min_salary_inr == 1_234_567
    assert profile_to_query(saved) == "Senior backend engineer. Skills: Python, PostgreSQL. Pune, IN or remote."

    search = client.post("/v1/search", json={"use_profile": True, "k": 3}, headers=headers)
    assert search.status_code == 200


def test_put_profile_rejects_unknown_fields_and_needs_a_key(client: TestClient) -> None:
    headers, _ = _signup(client)
    bad = client.put("/v1/profile", json={"skills": ["python"], "name": "SYNTHETIC"}, headers=headers)
    assert bad.status_code == 422 and bad.json()["error"]["code"] == "validation_error"
    anonymous = TestClient(client.app)
    assert anonymous.put("/v1/profile", json={"skills": ["python"]}).status_code == 401
    assert anonymous.get("/v1/profile").status_code == 401


def test_saving_a_profile_clears_any_stored_embedding(
    client: TestClient, db_pool: ConnectionPool[Connection[TupleRow]]
) -> None:
    headers, user_id = _signup(client)
    client.put("/v1/profile", json={"skills": ["python"]}, headers=headers)
    with db_pool.connection() as conn:
        conn.execute("UPDATE profiles SET base_embedding = '[1,0]'::halfvec WHERE user_id = %s", (user_id,))
    client.put("/v1/profile", json={"skills": ["go"]}, headers=headers)
    with db_pool.connection() as conn:
        row = conn.execute("SELECT base_embedding, data FROM profiles WHERE user_id = %s", (user_id,)).fetchone()
    assert row is not None and row[0] is None and row[1]["skills"] == ["go"]


# ---------- POST /v1/profile/resume ----------


def test_resume_pdf_and_pasted_text_return_a_draft_and_store_nothing(
    client: TestClient, db_pool: ConnectionPool[Connection[TupleRow]]
) -> None:
    headers, _ = _signup(client)
    before = _row_counts(db_pool)

    from_pdf = client.post(
        "/v1/profile/resume", files={"file": ("cv.pdf", make_pdf(RESUME_LINES), "application/pdf")}, headers=headers
    )
    from_text = client.post("/v1/profile/resume", data={"text": RESUME_TEXT}, headers=headers)
    urlencoded = client.post(
        "/v1/profile/resume",
        content=httpx.QueryParams({"text": RESUME_TEXT}).__str__(),
        headers={**headers, "Content-Type": "application/x-www-form-urlencoded"},
    )

    for resp in (from_pdf, from_text, urlencoded):
        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert body["stored"] is False
        assert body["draft"]["skills"] == ["fastapi", "postgresql", "python"]
        assert body["draft"]["locations"] == {"countries": ["IN"], "cities": ["Bengaluru"], "remote_ok": True}
        assert SENTINEL.lower() not in resp.text.lower()
    assert from_pdf.json()["pages_read"] == 1
    assert _row_counts(db_pool) == before


@pytest.mark.parametrize(
    ("kwargs", "status", "code"),
    [
        (
            {"files": {"file": ("cv.pdf", make_pdf(RESUME_LINES, pad_bytes=2_200_000), "application/pdf")}},
            413,
            "resume_too_large",
        ),
        ({"files": {"file": ("cv.pdf", b"%PDF-1.7\n" + SENTINEL.encode() * 40, "application/pdf")}}, 422, None),
        ({"files": {"file": ("cv.pdf", make_pdf(RESUME_LINES)[:-150], "application/pdf")}}, 422, None),
        ({"files": {"file": ("cv.txt", f"{SENTINEL} plain".encode(), "text/plain")}}, 422, "resume_not_pdf"),
        (
            {"files": {"file": ("cv.pdf", make_pdf(RESUME_LINES, pages=11), "application/pdf")}},
            422,
            "resume_too_many_pages",
        ),
        ({"data": {"text": SENTINEL * 3000}}, 422, "resume_too_long"),
        ({"data": {"text": "   "}}, 422, "resume_empty"),
        ({"json": {"text": SENTINEL}}, 400, "resume_bad_request"),
    ],
)
def test_bad_resumes_get_typed_errors_that_do_not_echo_content(
    client: TestClient, kwargs: dict[str, Any], status: int, code: str | None
) -> None:
    headers, _ = _signup(client)
    resp = client.post("/v1/profile/resume", headers=headers, **kwargs)
    assert resp.status_code == status
    error = resp.json()["error"]
    assert error["code"] == code if code else error["code"] in {"resume_unreadable", "resume_no_text"}
    assert error["request_id"]
    assert SENTINEL.lower() not in resp.text.lower()


def test_a_large_upload_is_held_in_memory_and_never_rolls_over_to_a_temp_file(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Starlette spools uploads over 1 MB to disk by default; a 1.5 MB resume must stay in memory."""
    rollovers: list[int] = []
    original = tempfile.SpooledTemporaryFile.rollover

    def recording_rollover(self: Any) -> None:
        rollovers.append(1)
        original(self)

    monkeypatch.setattr(tempfile.SpooledTemporaryFile, "rollover", recording_rollover)
    headers, _ = _signup(client)
    pdf = make_pdf(RESUME_LINES, pad_bytes=1_500_000)
    assert 1_400_000 < len(pdf) < 2_000_000
    resp = client.post("/v1/profile/resume", files={"file": ("cv.pdf", pdf, "application/pdf")}, headers=headers)
    assert resp.status_code == 200
    assert rollovers == []


# ---------- the Phase 6 exit check ----------


def test_resume_sentinel_reaches_no_table_no_log_line_and_no_outbound_request(
    client: TestClient, db_pool: ConnectionPool[Connection[TupleRow]], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Plant a unique string in a resume, then upload, save the profile, search, and use the web pages.

    Recommendations (GET /v1/recommendations) arrive in T25, which must extend this test to cover them.
    """
    outbound: list[str] = []

    def record_httpx(self: Any, request: httpx.Request, *args: Any, **kwargs: Any) -> Any:
        outbound.append(f"httpx {request.method} {request.url} {request.content!r}")
        raise AssertionError("outbound HTTP request during the resume flow")

    original_connect = socket.socket.connect

    def record_connect(self: socket.socket, address: Any) -> None:
        if self.family != socket.AF_UNIX and not (
            isinstance(address, tuple) and address[0] in {"127.0.0.1", "::1", "localhost"}
        ):
            outbound.append(f"socket {address!r}")
        original_connect(self, address)

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", record_httpx)
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", record_httpx)
    monkeypatch.setattr(socket.socket, "connect", record_connect)

    log_stream = io.StringIO()
    jm_logger = configure_logging(level="DEBUG", stream=log_stream)
    root = logging.getLogger()
    capture = logging.StreamHandler(log_stream)
    previous_level = root.level
    root.setLevel(logging.DEBUG)
    root.addHandler(capture)
    try:
        headers, _ = _signup(client)
        pdf = make_pdf(RESUME_LINES)
        drafts = [
            client.post("/v1/profile/resume", files={"file": ("cv.pdf", pdf, "application/pdf")}, headers=headers),
            client.post("/v1/profile/resume", data={"text": RESUME_TEXT}, headers=headers),
        ]
        failures = [
            client.post(
                "/v1/profile/resume",
                files={"file": ("cv.pdf", b"%PDF-1.7\n" + SENTINEL.encode() * 40, "application/pdf")},
                headers=headers,
            ),
            client.post("/v1/profile/resume", data={"text": SENTINEL * 3000}, headers=headers),
        ]
        saved = client.put("/v1/profile", json=drafts[0].json()["draft"], headers=headers)
        searched = client.post("/v1/search", json={"use_profile": True, "k": 5}, headers=headers)
        searched_with_query = client.post(
            "/v1/search", json={"query": "python backend", "use_profile": True, "k": 5}, headers=headers
        )
        recommended_before = client.get("/v1/recommendations", params={"k": 5}, headers=headers)
        rec_results = recommended_before.json()["results"]
        feedback_resp = client.post(
            "/v1/feedback",
            json={
                "posting_id": rec_results[0]["posting_id"],
                "kind": "save",
                "search_id": recommended_before.json()["search_id"],
                "rank": 1,
            },
            headers=headers,
        )
        recommended_after = client.get("/v1/recommendations", params={"k": 5}, headers=headers)
        cookie = {"jm_api_key": headers["Authorization"].removeprefix("Bearer ")}
        client.cookies.update(cookie)
        web_draft = client.post("/profile/resume", files={"file": ("cv.pdf", pdf, "application/pdf")})
        web_text = client.post("/profile/resume", data={"text": RESUME_TEXT})
        web_save = client.post(
            "/profile", data={"skills": "python, fastapi", "years_experience": "3", "cities": "Bengaluru"}
        )
        page = client.get("/profile")
        rec_page = client.get("/recommendations")
    finally:
        root.removeHandler(capture)
        root.setLevel(previous_level)
        jm_logger.handlers.clear()

    assert [r.status_code for r in drafts] == [200, 200]
    assert all(r.status_code >= 400 for r in failures)
    assert saved.status_code == 200 and searched.status_code == 200 and searched_with_query.status_code == 200
    assert (
        recommended_before.status_code == 200
        and feedback_resp.status_code == 201
        and recommended_after.status_code == 200
    )
    assert web_draft.status_code == 200 and web_text.status_code == 200 and web_save.status_code == 200
    assert page.status_code == 200 and rec_page.status_code == 200
    for resp in (
        *drafts,
        *failures,
        saved,
        searched,
        searched_with_query,
        recommended_before,
        feedback_resp,
        recommended_after,
        web_draft,
        web_text,
        web_save,
        page,
        rec_page,
    ):
        assert SENTINEL.lower() not in resp.text.lower()

    assert "profiles" in _tables_containing(db_pool, "fastapi")  # the scan does find saved profile values
    assert _tables_containing(db_pool, SENTINEL) == []
    assert _tables_containing(db_pool, SENTINEL.lower()) == []

    captured = log_stream.getvalue()
    assert captured.strip(), "no log lines were captured, so the log check would prove nothing"
    assert "profile.resume.drafted" in captured
    assert SENTINEL.lower() not in captured.lower()

    assert outbound == []


# ---------- web forms ----------


def test_profile_and_resume_forms_post_their_values_and_no_get_route_reads_them(
    client: TestClient, db_pool: ConnectionPool[Connection[TupleRow]]
) -> None:
    headers, user_id = _signup(client)
    cookie = {"jm_api_key": headers["Authorization"].removeprefix("Bearer ")}
    client.cookies.update(cookie)
    page = client.get("/profile")
    assert page.status_code == 200 and page.headers["cache-control"] == "no-store"
    forms = re.findall(r"<form[^>]*>", page.text)
    actions = {re.search(r'action="([^"]+)"', f).group(1): f for f in forms}  # type: ignore[union-attr]
    for action in ("/profile", "/profile/resume", "/account/export", "/account/delete"):
        assert 'method="post"' in actions[action]
    assert 'enctype="multipart/form-data"' in actions["/profile/resume"]

    probe = "GetProbeSkillQZ"
    for path in ("/profile", "/privacy"):
        resp = client.get(path, params={"skills": probe, "years_experience": "9", "text": probe})
        assert resp.status_code == 200 and probe not in resp.text
    with db_pool.connection() as conn:
        assert conn.execute("SELECT count(*) FROM profiles WHERE user_id = %s", (user_id,)).fetchone() == (0,)

    for path in ("/profile/resume", "/account/export", "/account/delete"):
        assert client.get(path, params={"text": probe, "confirm": "delete"}).status_code == 405
    assert client.get("/v1/profile/resume", params={"text": probe}, headers=headers).status_code == 405


def test_years_and_salary_accept_any_non_negative_whole_number(
    client: TestClient, db_pool: ConnectionPool[Connection[TupleRow]]
) -> None:
    headers, user_id = _signup(client)
    cookie = {"jm_api_key": headers["Authorization"].removeprefix("Bearer ")}
    client.cookies.update(cookie)
    page = client.get("/profile").text
    for name in ("years_experience", "min_salary_inr"):
        tag = re.search(rf'<input[^>]*name="{name}"[^>]*>', page)
        assert tag is not None and 'type="number"' in tag.group(0)
        assert 'min="0"' in tag.group(0) and 'step="1"' in tag.group(0)

    for years, salary in (("7", "1234567"), ("0", "0"), ("13", "999,999")):
        resp = client.post("/profile", data={"skills": "python", "years_experience": years, "min_salary_inr": salary})
        assert resp.status_code == 200 and "Profile saved." in resp.text
        with db_pool.connection() as conn:
            row = conn.execute("SELECT data FROM profiles WHERE user_id = %s", (user_id,)).fetchone()
        assert row is not None
        assert row[0]["years_experience"] == int(years)
        assert row[0]["min_salary_inr"] == int(salary.replace(",", ""))

    for years, salary in (
        ("-1", ""),
        ("2.5", ""),
        ("", "12.5"),
        ("", "abc"),
        ("\u00b2", ""),
        ("", "\u00b2"),
        ("\u0663", ""),
    ):
        resp = client.post("/profile", data={"years_experience": years, "min_salary_inr": salary})
        assert resp.status_code == 422 and "whole number of 0 or more" in resp.text

    # Verifier finding (T24): 5000 digits made int() raise and returned a raw 500.
    huge = client.post("/profile", data={"min_salary_inr": "9" * 5000})
    assert huge.status_code == 422 and "Minimum annual salary is too large." in huge.text
    edge = client.post("/profile", data={"min_salary_inr": str(MAX_SALARY_INR)})
    assert edge.status_code == 200 and "Profile saved." in edge.text
    over = client.post("/profile", data={"min_salary_inr": str(MAX_SALARY_INR + 1)})
    assert over.status_code == 422 and "Minimum annual salary" in over.text


def test_salary_floor_is_bounded_in_the_api_too(client: TestClient) -> None:
    headers, _ = _signup(client)
    assert client.put("/v1/profile", json={"min_salary_inr": 10**23}, headers=headers).status_code == 422
    assert client.put("/v1/profile", json={"min_salary_inr": MAX_SALARY_INR}, headers=headers).status_code == 200
    search = client.post("/v1/search", json={"query": "python", "filters": {"min_salary_inr": 10**23}}, headers=headers)
    assert search.status_code == 422


def test_an_unhandled_error_never_reaches_the_server_log_with_its_message(
    client: TestClient, caplog: pytest.LogCaptureFixture
) -> None:
    """Starlette re-raises after its 500 handler so servers print the traceback; the message could hold input."""
    planted = "FormValueSecretQZ5512"

    app = client.app
    assert isinstance(app, FastAPI)

    @app.get("/_test/boom")
    def _boom() -> dict[str, str]:
        raise ValueError(f"invalid literal for int() with base 10: '{planted}'")

    caplog.set_level(logging.DEBUG)
    resp = client.get("/_test/boom")  # the client re-raises any exception that escapes the app
    assert resp.status_code == 500 and resp.json()["error"]["code"] == "internal_error"
    assert resp.json()["error"]["request_id"] == resp.headers["X-Request-ID"]
    assert "api.unhandled_error" in caplog.text
    assert planted not in caplog.text and planted not in resp.text


def test_web_resume_draft_prefills_the_form_and_saves_nothing(
    client: TestClient, db_pool: ConnectionPool[Connection[TupleRow]]
) -> None:
    headers, user_id = _signup(client)
    cookie = {"jm_api_key": headers["Authorization"].removeprefix("Bearer ")}
    client.cookies.update(cookie)
    resp = client.post("/profile/resume", files={"file": ("cv.pdf", make_pdf(RESUME_LINES), "application/pdf")})
    assert resp.status_code == 200
    assert "Nothing is saved yet" in resp.text
    assert 'value="fastapi, postgresql, python"' in resp.text
    with db_pool.connection() as conn:
        assert conn.execute("SELECT count(*) FROM profiles WHERE user_id = %s", (user_id,)).fetchone() == (0,)

    bad = client.post(
        "/profile/resume", files={"file": ("cv.pdf", b"%PDF-1.7 " + SENTINEL.encode(), "application/pdf")}
    )
    assert bad.status_code == 422 and "Paste the text instead" in bad.text and SENTINEL not in bad.text


def test_profile_pages_send_signed_out_visitors_to_sign_in(client: TestClient) -> None:
    for method, path in (
        ("get", "/profile"),
        ("post", "/profile"),
        ("post", "/account/export"),
        ("post", "/account/delete"),
    ):
        resp = getattr(client, method)(path, follow_redirects=False)
        assert resp.status_code == 303 and resp.headers["location"] == "/signin"
    resp = client.post("/profile/resume", data={"text": RESUME_TEXT}, follow_redirects=False)
    assert resp.status_code == 303


def test_export_json_is_valid_for_a_profile(client: TestClient) -> None:
    headers, _ = _signup(client)
    client.put("/v1/profile", json={"skills": ["python"]}, headers=headers)
    exported = client.get("/v1/me/export", headers=headers)
    assert exported.status_code == 200
    assert exported.headers["content-disposition"].startswith("attachment")
    assert json.loads(exported.text)["profile"]["data"]["skills"] == ["python"]
