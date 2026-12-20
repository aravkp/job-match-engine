"""Unit and Postgres integration tests for server-rendered Jinja + HTMX web pages (T14)."""

from __future__ import annotations

import hashlib
from datetime import UTC, datetime
from pathlib import Path

from fastapi.testclient import TestClient
from psycopg import Connection
from psycopg.rows import TupleRow
from psycopg_pool import ConnectionPool

from jobmatch.api.main import create_app
from jobmatch.api.web.view import (
    SIGNUP_PRIVACY_TEXT,
    format_inr_digits,
    format_salary_range,
    parse_search_form,
    sanitize_external_url,
)
from jobmatch.config import DEFAULT_LIMITS_PATH, AppConfig, Settings, load_limits
from jobmatch.embed.handler import format_halfvec_literal
from jobmatch.ingest.maintenance import refresh_lexeme_df
from jobmatch.ingest.seed import DeterministicFakeEncoder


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


def test_static_assets_and_signup_page_without_db() -> None:
    cfg = _make_app_config()
    app = create_app(config=cfg, encoder=DeterministicFakeEncoder(cfg.limits.embedding))
    client = TestClient(app, base_url="http://localhost")

    css_resp = client.get("/static/style.css")
    assert css_resp.status_code == 200
    assert "system-ui" in css_resp.text

    htmx_resp = client.get("/static/htmx-2.0.4.min.js")
    assert htmx_resp.status_code == 200
    assert "2.0.4" in htmx_resp.text

    signup_resp = client.get("/signup")
    assert signup_resp.status_code == 200
    assert SIGNUP_PRIVACY_TEXT in signup_resp.text
    assert "I am 18 or older" in signup_resp.text
    assert "cannot be recovered" in signup_resp.text
    assert "https://github.com/aravkp/job-match-engine" in signup_resp.text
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
    assert "https://github.com/aravkp/job-match-engine" in plain_search.text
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

    # Missing job returns 404 HTML
    missing_job = client.get("/jobs/999999")
    assert missing_job.status_code == 404
    assert "Job not found" in missing_job.text


def test_no_synthetic_banner_without_synthetic_source_and_unauth_search_blocked(
    db_pool: ConnectionPool[Connection[TupleRow]],
) -> None:
    cfg = _make_app_config()
    encoder = DeterministicFakeEncoder(cfg.limits.embedding)
    ids = _insert_test_postings(db_pool, encoder, include_synthetic_source=False)
    app = create_app(config=cfg, pool=db_pool, encoder=encoder)

    anon = TestClient(app, base_url="http://localhost")
    home_anon = anon.get("/")
    assert home_anon.status_code == 200
    assert "Sign in or create an account to search" in home_anon.text
    assert "Made-up data notice:" not in home_anon.text

    unauth_post = anon.post("/", data={"query": "python"})
    assert unauth_post.status_code == 401
    assert "Sign in required" in unauth_post.text

    unauth_htmx = anon.post("/", data={"query": "python"}, headers={"HX-Request": "true"})
    assert unauth_htmx.status_code == 401
    assert unauth_htmx.headers.get("hx-redirect") == "/signin"

    unauth_job = anon.get(f"/jobs/{ids['known']}")
    assert unauth_job.status_code == 401
    assert "Sign in required" in unauth_job.text


def test_no_safe_filter_in_api_code_or_templates() -> None:
    api_dir = Path(__file__).resolve().parents[1] / "src" / "jobmatch" / "api"
    for path in api_dir.rglob("*"):
        if path.is_file() and path.suffix in {".py", ".html"}:
            assert "|safe" not in path.read_text(encoding="utf-8"), f"Found |safe in {path}"
