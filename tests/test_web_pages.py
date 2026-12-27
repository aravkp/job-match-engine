"""Unit and Postgres integration tests for server-rendered Jinja + HTMX web pages (T14)."""

from __future__ import annotations

import asyncio
import hashlib
import io
import logging
from collections.abc import Sequence
from datetime import UTC, datetime
from html.parser import HTMLParser
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from psycopg import Connection, sql
from psycopg.rows import TupleRow
from psycopg_pool import ConnectionPool

from jobmatch.api.limits import InProcessRateLimiter
from jobmatch.api.main import create_app
from jobmatch.api.routes import web as web_routes
from jobmatch.api.routes.search import warm_up_models
from jobmatch.api.web.view import (
    SIGNUP_PRIVACY_TEXT,
    format_eligible_countries,
    format_inr_digits,
    format_salary_range,
    parse_search_form,
    reasons_for_card,
    sanitize_external_url,
)
from jobmatch.config import DEFAULT_LIMITS_PATH, AppConfig, Settings, load_limits
from jobmatch.embed.handler import format_halfvec_literal
from jobmatch.ingest.maintenance import refresh_lexeme_df
from jobmatch.ingest.seed import DeterministicFakeEncoder
from jobmatch.logging import configure_logging
from jobmatch.search.rerank import RerankCandidate, RerankOutput


def _make_app_config() -> AppConfig:
    return AppConfig(
        settings=Settings(database_url=None),
        limits=load_limits(DEFAULT_LIMITS_PATH),
    )


def _insert_test_postings(
    pool: ConnectionPool[Connection[TupleRow]],
    encoder: DeterministicFakeEncoder,
    *,
    include_synthetic_source: bool = False,
) -> dict[str, int]:
    """Insert deterministic postings covering known fields, NULL fields, and XSS payloads."""
    emb_cfg = encoder.config
    specs: list[tuple[str, dict[str, object]]] = [
        (
            "known",
            {
                "ext_id": "web-known-1",
                "title": "Python Backend Engineer",
                "company": "Examplecorp",
                "location": "Bengaluru, India",
                "url": "https://example.invalid/jobs/known",
                "apply_url": "https://example.invalid/apply/known",
                "description": "Build Python FastAPI services and PostgreSQL APIs.",
                "remote_type": "remote",
                "countries": ["IN"],
                "cities": ["Bengaluru"],
                "eligible": ["IN"],
                "seniority": "entry",
                "min_years": 1,
                "salary_min": 1_800_000,
                "salary_max": 2_400_000,
                "skills": ["python", "fastapi", "postgresql"],
            },
        ),
        (
            "unknown",
            {
                "ext_id": "web-unknown-2",
                "title": "Python Platform Engineer",
                "company": "Acme Labs",
                "location": None,
                "url": "https://example.invalid/jobs/unknown",
                "apply_url": None,
                "description": "Work on Python distributed systems and search indexing.",
                "remote_type": None,
                "countries": None,
                "cities": None,
                "eligible": None,
                "seniority": None,
                "min_years": None,
                "salary_min": None,
                "salary_max": None,
                "skills": ["python"],
            },
        ),
        (
            "xss",
            {
                "ext_id": "web-xss-3",
                "title": "Python Engineer <script>alert('xss')</script> <img src=x onerror=alert(1)>",
                "company": "Northwind <script>bad()</script>",
                "location": "Hyderabad <img src=x onerror=alert(2)>",
                "url": "https://example.invalid/jobs/xss",
                "apply_url": "javascript:alert('bad')",
                "description": (
                    "Join our Python team.\n<script>alert('xss-desc')</script>\n<img src=x onerror=alert('img-desc')>"
                ),
                "remote_type": "hybrid",
                "countries": ["IN"],
                "cities": ["Hyderabad"],
                "eligible": ["IN"],
                "seniority": "mid",
                "min_years": 2,
                "salary_min": None,
                "salary_max": None,
                "skills": ["python"],
            },
        ),
        (
            "anywhere",
            {
                "ext_id": "web-anywhere-4",
                "title": "Global Python Developer",
                "company": "Examplecorp",
                "location": "Remote - Worldwide",
                "url": "https://example.invalid/jobs/anywhere",
                "apply_url": "https://example.invalid/apply/anywhere",
                "description": "Fully remote global Python role.",
                "remote_type": "remote",
                "countries": None,
                "cities": None,
                "eligible": ["*"],
                "seniority": "senior",
                "min_years": 4,
                "salary_min": 3_000_000,
                "salary_max": 4_000_000,
                "skills": ["python"],
            },
        ),
    ]

    ids: dict[str, int] = {}
    with pool.connection() as conn, conn.transaction():
        src_kind = "synthetic" if include_synthetic_source else "greenhouse"
        src_slug = "dev-seed" if include_synthetic_source else "web-test-board"
        src_name = "SYNTHETIC dev seed" if include_synthetic_source else "Examplecorp Board"
        src_row = conn.execute(
            """
            INSERT INTO sources (kind, board_token, display_name, enabled)
            VALUES (%s, %s, %s, true)
            RETURNING id
            """,
            (src_kind, src_slug, src_name),
        ).fetchone()
        assert src_row is not None
        source_id = int(src_row[0])

        conn.execute(
            """
            INSERT INTO embedding_models (id, name, dims, file_sha256, doc_template)
            VALUES (%s, %s, %s, %s, %s)
            ON CONFLICT (id) DO NOTHING
            """,
            (
                emb_cfg.model_id,
                emb_cfg.name,
                emb_cfg.dims,
                emb_cfg.files.model.sha256,
                emb_cfg.doc_template,
            ),
        )

        now = datetime(2026, 12, 20, 10, 0, 0, tzinfo=UTC)
        for key, item in specs:
            content_hash = hashlib.sha256(str(item["ext_id"]).encode("utf-8")).digest()
            row = conn.execute(
                """
                INSERT INTO postings (
                    source_id, external_id, url, apply_url, title, company, company_norm,
                    location_raw, description, content_hash, status, posted_at,
                    first_seen_at, last_seen_at, remote_type, countries, cities,
                    eligible_countries, seniority, min_years, salary_min_inr, salary_max_inr, skills
                )
                VALUES (
                    %s, %s, %s, %s, %s, %s, %s,
                    %s, %s, %s, 'active', %s,
                    %s, %s, %s, %s, %s,
                    %s, %s, %s, %s, %s, %s
                )
                RETURNING id
                """,
                (
                    source_id,
                    item["ext_id"],
                    item["url"],
                    item["apply_url"],
                    item["title"],
                    item["company"],
                    "company",
                    item["location"],
                    item["description"],
                    content_hash,
                    now,
                    now,
                    now,
                    item["remote_type"],
                    item["countries"],
                    item["cities"],
                    item["eligible"],
                    item["seniority"],
                    item["min_years"],
                    item["salary_min"],
                    item["salary_max"],
                    item["skills"],
                ),
            ).fetchone()
            assert row is not None
            posting_id = int(row[0])
            ids[key] = posting_id

            doc_text = f"{item['title']} | {item['company']} | {item['description']}"
            vec = encoder.encode_document(doc_text)
            conn.execute(
                """
                INSERT INTO posting_embeddings (posting_id, model_id, content_hash, embedding)
                VALUES (%s, %s, %s, %s::halfvec)
                """,
                (posting_id, emb_cfg.model_id, content_hash, format_halfvec_literal(vec)),
            )

        refresh_lexeme_df(conn)

    return ids


def test_view_formatting_and_url_sanitization() -> None:
    assert sanitize_external_url("https://example.com/jobs/1") == "https://example.com/jobs/1"
    assert sanitize_external_url("http://example.com/apply") == "http://example.com/apply"
    assert sanitize_external_url("javascript:alert(1)") is None
    assert sanitize_external_url("data:text/html,<script>alert(1)</script>") is None
    assert sanitize_external_url("") is None
    assert sanitize_external_url(None) is None

    assert format_inr_digits(1800000) == "₹18,00,000"
    assert format_salary_range(None, None) == "not stated"
    assert format_salary_range(1200000, 1800000) == "₹12,00,000 – ₹18,00,000 / yr"
    assert format_salary_range(1500000, None) == "From ₹15,00,000 / yr"

    assert format_eligible_countries(["*"]) == "Anywhere"
    assert format_eligible_countries(["IN", "US"]) == "IN, US"
    assert format_eligible_countries(None) == "not stated"
    assert format_eligible_countries([]) == "not stated"


def test_parse_search_form_defaults_and_exclusions() -> None:
    state_default, req_default, err_default = parse_search_form(query="python", remote_types=["remote"])
    assert err_default is None
    assert req_default is not None
    assert state_default.exclude_unknown is False
    assert req_default.filters.include_unknown is True
    assert req_default.filters.remote_types == ["remote"]

    state_excl, req_excl, err_excl = parse_search_form(
        query="python",
        remote_types=["remote"],
        exclude_unknown_raw="true",
    )
    assert err_excl is None
    assert req_excl is not None
    assert state_excl.exclude_unknown is True
    assert req_excl.filters.include_unknown is False

    _, req_bad, err_bad = parse_search_form(query="python", countries_text="India")
    assert req_bad is None
    assert err_bad is not None and "countries" in err_bad

    nul_state, nul_req, nul_err = parse_search_form(query="python\x00", cities_text="Pune\x00")
    assert nul_req is None
    assert nul_err is not None and "NUL" in nul_err
    assert "\x00" not in nul_state.query
    assert "\x00" not in nul_state.cities_text


def test_static_assets_and_signup_page_without_db() -> None:
    cfg = _make_app_config()
    app = create_app(config=cfg, encoder=DeterministicFakeEncoder(cfg.limits.embedding))
    client = TestClient(app, base_url="http://localhost")

    css_resp = client.get("/static/style.css")
    assert css_resp.status_code == 200
    assert "system-ui" in css_resp.text
    for asset in ("source-serif-4-latin.woff2", "sieve.svg"):
        assert f'url("/static/{asset}")' in css_resp.text
        assert client.get(f"/static/{asset}").status_code == 200
    assert "http" not in css_resp.text  # nothing loads from another host

    htmx_resp = client.get("/static/htmx-2.0.4.min.js")
    assert htmx_resp.status_code == 200
    assert "2.0.4" in htmx_resp.text

    signup_resp = client.get("/signup")
    assert signup_resp.status_code == 200
    assert SIGNUP_PRIVACY_TEXT in signup_resp.text
    assert "I am 18 or older" in signup_resp.text
    assert "Job Sieve" in signup_resp.text
    assert "cannot be recovered" in signup_resp.text
    assert "github.com" not in signup_resp.text
    assert "/static/htmx-2.0.4.min.js" in signup_resp.text
    assert "unpkg.com" not in signup_resp.text
    assert "cdn.jsdelivr.net" not in signup_resp.text


def test_signup_shows_key_once_sets_httponly_samesite_lax_cookie_and_signin_works(
    db_pool: ConnectionPool[Connection[TupleRow]],
) -> None:
    cfg = _make_app_config()
    encoder = DeterministicFakeEncoder(cfg.limits.embedding)
    app = create_app(config=cfg, pool=db_pool, encoder=encoder)

    # Validation: missing checkboxes returns 422 and creates no user
    client = TestClient(app, base_url="http://localhost")
    bad_signup = client.post("/signup", data={"is_adult": "true"})
    assert bad_signup.status_code == 422
    with db_pool.connection() as conn:
        count_row = conn.execute("SELECT count(*) FROM users").fetchone()
    assert count_row is not None and int(count_row[0]) == 0

    # Successful signup sets HttpOnly + SameSite=Lax cookie and redirects to /signup/key
    redirect_resp = client.post(
        "/signup",
        data={"is_adult": "true", "consent": "true"},
        follow_redirects=False,
    )
    assert redirect_resp.status_code == 303
    assert redirect_resp.headers["location"] == "/signup/key"

    set_cookies = [v for k, v in redirect_resp.headers.multi_items() if k.lower() == "set-cookie"]
    auth_cookie_header = next(header for header in set_cookies if "jm_api_key=" in header.lower())
    assert "httponly" in auth_cookie_header.lower()
    assert "samesite=lax" in auth_cookie_header.lower()

    # First GET /signup/key displays the key once
    key_page_1 = client.get("/signup/key")
    assert key_page_1.status_code == 200
    assert "jm_" in key_page_1.text
    assert "shown once" in key_page_1.text.lower()
    assert "no-store" in key_page_1.headers.get("cache-control", "").lower()

    # Extract the displayed key from the <code> block
    start = key_page_1.text.index("jm_")
    end = start
    while end < len(key_page_1.text) and not key_page_1.text[end].isspace() and key_page_1.text[end] != "<":
        end += 1
    issued_key = key_page_1.text[start:end]
    assert issued_key.startswith("jm_")

    # Reloading /signup/key does NOT show the key again
    key_page_2 = client.get("/signup/key")
    assert key_page_2.status_code == 200
    assert issued_key not in key_page_2.text
    assert "already shown once" in key_page_2.text.lower()

    # Cookie already authenticates the user on /
    home_resp = client.get("/")
    assert home_resp.status_code == 200
    assert "Sign out" in home_resp.text

    # Fresh browser can sign in with /signin using the saved key
    fresh_client = TestClient(app, base_url="http://localhost")
    bad_signin = fresh_client.post("/signin", data={"api_key": "jm_invalid_key_000"})
    assert bad_signin.status_code == 401
    assert "jm_invalid_key_000" not in bad_signin.text

    good_signin = fresh_client.post("/signin", data={"api_key": issued_key}, follow_redirects=False)
    assert good_signin.status_code == 303
    assert good_signin.headers["location"] == "/"
    signin_cookies = [v for k, v in good_signin.headers.multi_items() if k.lower() == "set-cookie"]
    signin_auth = next(header for header in signin_cookies if "jm_api_key=" in header.lower())
    assert "httponly" in signin_auth.lower()
    assert "samesite=lax" in signin_auth.lower()

    assert "Sign out" in fresh_client.get("/").text

    # Over HTTPS, Secure attribute is also set on the cookie
    https_client = TestClient(app, base_url="https://example.org")
    https_signup = https_client.post(
        "/signup",
        data={"is_adult": "true", "consent": "true"},
        follow_redirects=False,
    )
    https_cookies = [v for k, v in https_signup.headers.multi_items() if k.lower() == "set-cookie"]
    https_auth = next(header for header in https_cookies if "jm_api_key=" in header.lower())
    assert "httponly" in https_auth.lower()
    assert "samesite=lax" in https_auth.lower()
    assert "secure" in https_auth.lower()


def test_search_js_off_htmx_unknown_filtering_xss_escaping_and_synthetic_banner(
    db_pool: ConnectionPool[Connection[TupleRow]],
) -> None:
    cfg = _make_app_config()
    encoder = DeterministicFakeEncoder(cfg.limits.embedding)
    ids = _insert_test_postings(db_pool, encoder, include_synthetic_source=True)
    app = create_app(config=cfg, pool=db_pool, encoder=encoder)

    client = TestClient(app, base_url="http://localhost")
    signup_resp = client.post("/signup", data={"is_adult": "true", "consent": "true"})
    assert signup_resp.status_code == 200
    assert "Made-up data notice:" in signup_resp.text

    # Plain POST / (no JS / no HTMX header): returns full HTML page with results + XSS escaped
    plain_search = client.post("/", data={"query": "python"})
    assert plain_search.status_code == 200
    assert "<!DOCTYPE html>" in plain_search.text
    assert "Made-up data notice:" in plain_search.text
    assert "github.com" not in plain_search.text
    assert "Python Backend Engineer" in plain_search.text
    assert "Python Platform Engineer" in plain_search.text
    assert "not stated" in plain_search.text

    # XSS payloads must be rendered as escaped text, never raw executable HTML/attributes
    assert "<script>alert" not in plain_search.text
    assert "<script>bad()" not in plain_search.text
    assert "<img src=x onerror=" not in plain_search.text
    assert 'href="javascript:' not in plain_search.text
    assert "&lt;script&gt;alert(&#39;xss&#39;)&lt;/script&gt;" in plain_search.text
    assert "&lt;img src=x onerror=alert(1)&gt;" in plain_search.text

    # HTMX POST / returns partial HTML fragment only
    htmx_search = client.post(
        "/",
        data={"query": "python"},
        headers={"HX-Request": "true"},
    )
    assert htmx_search.status_code == 200
    assert "<!DOCTYPE html>" not in htmx_search.text
    assert '<article class="job-card"' in htmx_search.text

    # Unknown values stay visible by default when filtering remote_types=remote
    with_unknown = client.post(
        "/",
        data={"query": "python", "remote_types": ["remote"]},
    )
    assert with_unknown.status_code == 200
    assert "Python Backend Engineer" in with_unknown.text
    assert "Python Platform Engineer" in with_unknown.text

    # Excluding unknown values hides the posting with remote_type=NULL
    without_unknown = client.post(
        "/",
        data={"query": "python", "remote_types": ["remote"], "exclude_unknown": "true"},
    )
    assert without_unknown.status_code == 200
    assert "Python Backend Engineer" in without_unknown.text
    assert "Python Platform Engineer" not in without_unknown.text

    # Job detail page escapes XSS in title/description and hides unsafe javascript: apply_url
    xss_job_page = client.get(f"/jobs/{ids['xss']}")
    assert xss_job_page.status_code == 200
    assert "Made-up data notice:" in xss_job_page.text
    assert "<script>alert" not in xss_job_page.text
    assert "<img src=x onerror=" not in xss_job_page.text
    assert 'href="javascript:' not in xss_job_page.text
    assert "&lt;script&gt;alert(&#39;xss-desc&#39;)&lt;/script&gt;" in xss_job_page.text
    assert "&lt;img src=x onerror=alert(&#39;img-desc&#39;)&gt;" in xss_job_page.text

    # Unknown fields on job detail page render "not stated"
    unknown_job_page = client.get(f"/jobs/{ids['unknown']}")
    assert unknown_job_page.status_code == 200
    assert "not stated" in unknown_job_page.text
    assert "Python Platform Engineer" in unknown_job_page.text

    # Wildcard eligible_countries=['*'] renders 'Anywhere' rather than '*'
    anywhere_job_page = client.get(f"/jobs/{ids['anywhere']}")
    assert anywhere_job_page.status_code == 200
    assert "Anywhere" in anywhere_job_page.text
    assert '<dd class="">*</dd>' not in anywhere_job_page.text

    # Missing or invalid job IDs return 404 HTML
    missing_job = client.get("/jobs/999999")
    assert missing_job.status_code == 404
    assert "Job not found" in missing_job.text

    invalid_job_alpha = client.get("/jobs/abc")
    assert invalid_job_alpha.status_code == 404
    assert "text/html" in invalid_job_alpha.headers.get("content-type", "")
    assert "Job not found" in invalid_job_alpha.text

    invalid_job_zero = client.get("/jobs/0")
    assert invalid_job_zero.status_code == 404
    assert "text/html" in invalid_job_zero.headers.get("content-type", "")
    assert "Job not found" in invalid_job_zero.text

    invalid_job_overflow = client.get("/jobs/99999999999999999999999999")
    assert invalid_job_overflow.status_code == 404
    assert "text/html" in invalid_job_overflow.headers.get("content-type", "")
    assert "Job not found" in invalid_job_overflow.text


def test_web_search_and_feedback_never_block_the_event_loop(
    db_pool: ConnectionPool[Connection[TupleRow]], monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _make_app_config()
    encoder = DeterministicFakeEncoder(cfg.limits.embedding)
    ids = _insert_test_postings(db_pool, encoder)
    ran_on_loop: dict[str, bool] = {}

    def _spy(name: str) -> None:
        real = getattr(web_routes, name)

        def _wrapped(*args: object, **kwargs: object) -> object:
            try:
                asyncio.get_running_loop()
                ran_on_loop[name] = True
            except RuntimeError:
                ran_on_loop[name] = False
            return real(*args, **kwargs)

        monkeypatch.setattr(web_routes, name, _wrapped)

    client = TestClient(create_app(config=cfg, pool=db_pool, encoder=encoder), base_url="http://localhost")
    assert client.post("/signup", data={"is_adult": "true", "consent": "true"}).status_code == 200
    for name in ("try_authenticated_user", "execute_user_search", "execute_user_feedback"):
        _spy(name)

    assert client.post("/", data={"query": "python"}).status_code == 200
    feedback = client.post(
        "/feedback", data={"posting_id": str(ids["known"]), "kind": "save"}, headers={"HX-Request": "true"}
    )
    assert feedback.status_code == 200
    assert ran_on_loop == {
        "try_authenticated_user": False,
        "execute_user_search": False,
        "execute_user_feedback": False,
    }


def _count(pool: ConnectionPool[Connection[TupleRow]], table: str) -> int:
    with pool.connection() as conn:
        row = conn.execute(sql.SQL("SELECT count(*) FROM {}").format(sql.Identifier(table))).fetchone()
    assert row is not None
    return int(row[0])


def test_search_and_job_pages_work_without_an_account_and_store_nothing(
    db_pool: ConnectionPool[Connection[TupleRow]],
) -> None:
    cfg = _make_app_config()
    encoder = DeterministicFakeEncoder(cfg.limits.embedding)
    ids = _insert_test_postings(db_pool, encoder, include_synthetic_source=False)
    anon = TestClient(create_app(config=cfg, pool=db_pool, encoder=encoder), base_url="http://localhost")

    home = anon.get("/")
    assert home.status_code == 200
    assert 'id="query"' in home.text
    assert "No account needed" in home.text
    assert "Made-up data notice:" not in home.text

    plain = anon.post("/", data={"query": "python"})
    assert plain.status_code == 200
    assert "<!DOCTYPE html>" in plain.text
    partial = anon.post("/", data={"query": "python"}, headers={"HX-Request": "true"})
    assert partial.status_code == 200
    assert "<!DOCTYPE html>" not in partial.text
    job = anon.get(f"/jobs/{ids['known']}")
    assert job.status_code == 200
    assert "Build Python FastAPI services" in job.text
    for page in (plain, partial):
        assert "Python Backend Engineer" in page.text
        assert "<script>alert" not in page.text
    for page in (home, plain, partial, job):
        assert 'action="/feedback"' not in page.text  # saving needs an account
        assert "github.com" not in page.text
        assert "set-cookie" not in page.headers

    # A stale or mistyped key searches as a visitor instead of failing.
    stale = anon.post("/", data={"query": "python"}, headers={"Cookie": "jm_api_key=jm_gone"})
    assert stale.status_code == 200
    assert "Python Backend Engineer" in stale.text

    assert _count(db_pool, "search_logs") == 0
    assert _count(db_pool, "users") == 0


def test_everything_except_web_search_still_needs_an_account(
    db_pool: ConnectionPool[Connection[TupleRow]],
) -> None:
    cfg = _make_app_config()
    encoder = DeterministicFakeEncoder(cfg.limits.embedding)
    ids = _insert_test_postings(db_pool, encoder)
    anon = TestClient(create_app(config=cfg, pool=db_pool, encoder=encoder), base_url="http://localhost")

    assert anon.get("/recommendations").status_code == 401
    assert anon.post("/feedback", data={"posting_id": str(ids["known"]), "kind": "save"}).status_code == 401
    assert anon.post("/v1/search", json={"query": "python"}).status_code == 401
    assert anon.get(f"/v1/jobs/{ids['known']}").status_code == 401
    assert _count(db_pool, "feedback_events") == 0


def test_visitors_are_rate_limited_by_the_address_our_proxy_reports(
    db_pool: ConnectionPool[Connection[TupleRow]],
) -> None:
    cfg = _make_app_config()
    cfg.limits.api.anonymous_rate_limit_requests = 2
    encoder = DeterministicFakeEncoder(cfg.limits.embedding)
    ids = _insert_test_postings(db_pool, encoder)
    app = create_app(config=cfg, pool=db_pool, encoder=encoder)
    client = TestClient(app, base_url="http://localhost")

    def search(forwarded: str) -> int:
        return client.post("/", data={"query": "python"}, headers={"X-Forwarded-For": forwarded}).status_code

    assert search("203.0.113.7") == 200
    assert client.get(f"/jobs/{ids['known']}", headers={"X-Forwarded-For": "203.0.113.7"}).status_code == 200
    limited = client.post("/", data={"query": "python"}, headers={"X-Forwarded-For": "203.0.113.7"})
    assert limited.status_code == 429
    assert "Too many requests from your network" in limited.text
    assert "Sign out" not in limited.text
    assert int(limited.headers["Retry-After"]) >= 1
    assert client.get(f"/jobs/{ids['known']}", headers={"X-Forwarded-For": "203.0.113.7"}).status_code == 429

    # A made-up earlier entry does not buy a new allowance; another visitor has their own.
    assert search("198.51.100.1, 203.0.113.7") == 429
    assert search("203.0.113.8") == 200
    # One IPv6 /64 is one visitor.
    assert [search(f"2001:db8:1:2::{n}") for n in (1, 2, 3)] == [200, 200, 429]
    assert search("2001:db8:1:3::1") == 200

    # Signing in moves a limited visitor to their own account's allowance.
    assert client.post("/signup", data={"is_adult": "true", "consent": "true"}).status_code == 200
    assert search("203.0.113.7") == 200

    runtime = app.state.runtime
    assert not any("203.0.113" in key for key in runtime.anonymous_rate_limiter._buckets)


class _MetaFinder(HTMLParser):
    """Collect <meta> name/property -> content, as a link-preview bot reads them."""

    def __init__(self, page: str) -> None:
        super().__init__()
        self.found: dict[str, str] = {}
        self.feed(page)

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = dict(attrs)
        key = attr_map.get("property") or attr_map.get("name")
        if tag == "meta" and key:
            self.found[key] = attr_map.get("content") or ""


def test_shared_links_carry_a_preview_with_an_absolute_image_and_escaped_posting_text(
    db_pool: ConnectionPool[Connection[TupleRow]],
) -> None:
    cfg = _make_app_config()
    cfg.settings.public_base_url = "https://jobs.example.invalid/"
    encoder = DeterministicFakeEncoder(cfg.limits.embedding)
    ids = _insert_test_postings(db_pool, encoder)
    client = TestClient(create_app(config=cfg, pool=db_pool, encoder=encoder), base_url="http://localhost")

    home = _MetaFinder(client.get("/").text).found
    assert home["og:title"] == "Job Sieve: search jobs straight from company careers pages"
    assert home["og:description"] == home["description"] != ""
    assert home["og:image"] == "https://jobs.example.invalid/static/link-preview.png"
    assert home["twitter:card"] == "summary_large_image"

    job = _MetaFinder(client.get(f"/jobs/{ids['known']}").text).found
    assert job["og:title"] == "Python Backend Engineer at Examplecorp"
    assert "Bengaluru, India" in job["og:description"]

    hostile = client.get(f"/jobs/{ids['xss']}").text
    assert "<script>alert" not in hostile and "<img src=x" not in hostile
    assert "<script>alert('xss')</script>" in _MetaFinder(hostile).found["og:title"]  # text, not markup

    for asset, kind in (
        ("link-preview.png", "image/png"),
        ("icon.svg", "image/svg"),
        ("apple-touch-icon.png", "image/png"),
    ):
        resp = client.get(f"/static/{asset}")
        assert resp.status_code == 200 and resp.headers["content-type"].startswith(kind)


def test_a_degraded_search_says_so_in_a_quiet_line_not_an_alert(
    db_pool: ConnectionPool[Connection[TupleRow]],
) -> None:
    class _TimedOut:
        def rerank(
            self, query: str, candidates: Sequence[RerankCandidate], *, timeout_ms: int
        ) -> tuple[list[RerankOutput], list[str]]:
            del query, timeout_ms
            return [RerankOutput(posting_id=c.posting_id) for c in candidates], ["rerank_timeout"]

    cfg = _make_app_config()
    encoder = DeterministicFakeEncoder(cfg.limits.embedding)
    _insert_test_postings(db_pool, encoder)
    client = TestClient(create_app(config=cfg, pool=db_pool, encoder=encoder, reranker=_TimedOut()))
    page = client.post("/", data={"query": "python"}, headers={"HX-Request": "true"}).text
    assert "rougher than usual" in page
    assert 'class="results-note"' in page
    assert "alert-warn" not in page


def test_warm_up_runs_both_models_and_survives_a_failure() -> None:
    seen: list[int] = []

    class _Counting:
        def rerank(
            self, query: str, candidates: Sequence[RerankCandidate], *, timeout_ms: int
        ) -> tuple[list[RerankOutput], list[str]]:
            del query, timeout_ms
            seen.append(len(candidates))
            raise RuntimeError("boom")

    cfg = _make_app_config()
    app = create_app(config=cfg, encoder=DeterministicFakeEncoder(cfg.limits.embedding), reranker=_Counting())
    warm_up_models(app.state.runtime)
    assert seen == [cfg.limits.retrieval.rerank_depth]


def test_search_without_a_database_is_a_503_page_not_a_crash() -> None:
    cfg = _make_app_config()
    client = TestClient(
        create_app(config=cfg, encoder=DeterministicFakeEncoder(cfg.limits.embedding)), base_url="http://localhost"
    )
    resp = client.post("/", data={"query": "python"})
    assert resp.status_code == 503
    assert "Database is temporarily unavailable" in resp.text


def test_no_safe_filter_in_api_code_or_templates() -> None:
    api_dir = Path(__file__).resolve().parents[1] / "src" / "jobmatch" / "api"
    for path in api_dir.rglob("*"):
        if path.is_file() and path.suffix in {".py", ".html"}:
            assert "|safe" not in path.read_text(encoding="utf-8"), f"Found |safe in {path}"


def test_get_root_ignores_query_params_and_logs_no_query_or_filter_values(
    db_pool: ConnectionPool[Connection[TupleRow]],
) -> None:
    cfg = _make_app_config()
    encoder = DeterministicFakeEncoder(cfg.limits.embedding)
    _insert_test_postings(db_pool, encoder, include_synthetic_source=True)
    app = create_app(config=cfg, pool=db_pool, encoder=encoder)

    log_buf = io.StringIO()
    jm_logger = configure_logging(level="INFO", stream=log_buf)
    try:
        client = TestClient(app, base_url="http://localhost")
        assert client.post("/signup", data={"is_adult": "true", "consent": "true"}).status_code == 200

        resp = client.get("/?query=privatemarker&cities=Pune&min_salary_inr=1234567")
        assert resp.status_code == 200
        assert "Enter a search query and press Search" in resp.text
        assert "privatemarker" not in resp.text
        assert "Pune" not in resp.text
        assert "1234567" not in resp.text

        with db_pool.connection() as conn:
            row = conn.execute("SELECT count(*) FROM search_logs").fetchone()
        assert row is not None and int(row[0]) == 0

        logs_text = log_buf.getvalue()
        assert "privatemarker" not in logs_text
        assert "Pune" not in logs_text
        assert "1234567" not in logs_text
    finally:
        jm_logger.handlers.clear()
        logging.getLogger("jobmatch").setLevel(logging.NOTSET)


def test_web_nul_byte_and_rate_limit_return_html_errors(
    db_pool: ConnectionPool[Connection[TupleRow]],
) -> None:
    cfg = _make_app_config()
    encoder = DeterministicFakeEncoder(cfg.limits.embedding)
    ids = _insert_test_postings(db_pool, encoder, include_synthetic_source=True)
    limiter = InProcessRateLimiter(max_requests=2, window_seconds=60.0)
    app = create_app(config=cfg, pool=db_pool, encoder=encoder, rate_limiter=limiter)

    client = TestClient(app, base_url="http://localhost")
    assert client.post("/signup", data={"is_adult": "true", "consent": "true"}).status_code == 200

    # NUL byte returns 422 HTML/HTMX rather than 500 JSON database_error
    nul_resp = client.post(
        "/",
        data={"query": "python\x00", "cities": "Pune\x00"},
        headers={"HX-Request": "true"},
    )
    assert nul_resp.status_code == 422
    assert "text/html" in nul_resp.headers.get("content-type", "")
    assert "NUL" in nul_resp.text

    # Second search consumes the remaining rate-limit token
    first_search = client.post("/", data={"query": "python"}, headers={"HX-Request": "true"})
    assert first_search.status_code == 200

    # Third request hits 429 and returns HTML/HTMX alert instead of raw JSON
    limited_htmx = client.post("/", data={"query": "python"}, headers={"HX-Request": "true"})
    assert limited_htmx.status_code == 429
    assert "text/html" in limited_htmx.headers.get("content-type", "")
    assert "Rate limit exceeded" in limited_htmx.text
    assert "Retry-After" in limited_htmx.headers

    limited_plain = client.post("/", data={"query": "python"})
    assert limited_plain.status_code == 429
    assert "text/html" in limited_plain.headers.get("content-type", "")
    assert "<!DOCTYPE html>" in limited_plain.text
    assert "Rate limit exceeded" in limited_plain.text

    limited_job = client.get(f"/jobs/{ids['known']}")
    assert limited_job.status_code == 429
    assert "text/html" in limited_job.headers.get("content-type", "")
    assert "Rate limit exceeded" in limited_job.text


class _InputAttrFinder(HTMLParser):
    """Collect attributes for a specific input element id from rendered HTML."""

    def __init__(self, target_id: str) -> None:
        super().__init__()
        self._target_id = target_id
        self.attrs: dict[str, str | None] | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "input":
            attr_map = dict(attrs)
            if attr_map.get("id") == self._target_id:
                self.attrs = attr_map


def test_min_salary_inr_input_accepts_any_non_negative_whole_rupee(
    db_pool: ConnectionPool[Connection[TupleRow]],
) -> None:
    cfg = _make_app_config()
    encoder = DeterministicFakeEncoder(cfg.limits.embedding)
    _insert_test_postings(db_pool, encoder, include_synthetic_source=True)
    app = create_app(config=cfg, pool=db_pool, encoder=encoder)

    client = TestClient(app, base_url="http://localhost")
    assert client.post("/signup", data={"is_adult": "true", "consent": "true"}).status_code == 200

    home_resp = client.get("/")
    assert home_resp.status_code == 200
    finder = _InputAttrFinder("min_salary_inr")
    finder.feed(home_resp.text)
    assert finder.attrs is not None
    assert finder.attrs.get("type") == "number"
    assert finder.attrs.get("min") == "0"
    assert finder.attrs.get("step") in (None, "1")

    for salary_str in ("1220000", "1234567"):
        search_resp = client.post(
            "/",
            data={"query": "python engineer", "min_salary_inr": salary_str, "exclude_unknown": "true"},
        )
        assert search_resp.status_code == 200
        assert "Python Backend Engineer" in search_resp.text
        assert salary_str in search_resp.text


def test_india_only_requires_a_stated_country_but_keeps_other_unknowns() -> None:
    state, req, error = parse_search_form(query="python", countries_text="US", india_only_raw="true")
    assert error is None and req is not None and req.filters is not None
    assert state.india_only and state.countries_text == "US"
    assert req.filters.countries == ["IN"]
    assert req.filters.allows_unknown("countries") is False
    assert req.filters.allows_unknown("salary") is True

    state, req, error = parse_search_form(query="python", countries_text="US")
    assert error is None and req is not None and req.filters is not None
    assert not state.india_only
    assert req.filters.countries == ["US"]
    assert req.filters.allows_unknown("countries") is True


def test_more_filters_section_opens_only_when_one_of_its_filters_is_set() -> None:
    assert not parse_search_form(query="python", remote_types=["remote"], india_only_raw="true")[0].has_more_filters
    assert parse_search_form(query="python", seniority=["senior"])[0].has_more_filters
    assert parse_search_form(query="python", k_raw="20")[0].has_more_filters


def test_card_reasons_drop_only_what_the_card_already_shows() -> None:
    assert reasons_for_card(
        [
            "matches Python, SQL",
            "asks for 3 years, you have 5",
            "asks for 3 years",
            "workplace: remote",
            "seniority: mid",
            "salary: not stated",
            "salary below minimum",
        ]
    ) == ["Matches Python, SQL", "Asks for 3 years, you have 5", "Salary below minimum"]
