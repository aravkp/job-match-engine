"""Unit and Postgres integration tests for the FastAPI HTTP service (T13)."""

from __future__ import annotations

import hashlib
import io
import json
import logging
from datetime import UTC, datetime, timedelta
from pathlib import Path
from uuid import UUID

import pytest
import yaml
from fastapi.testclient import TestClient
from psycopg import Connection
from psycopg.rows import TupleRow
from psycopg_pool import ConnectionPool
from pydantic import SecretStr

from jobmatch.api.main import create_app
from jobmatch.config import DEFAULT_LIMITS_PATH, AppConfig, Settings, load_limits
from jobmatch.embed.fetch import ModelFilesMissingError
from jobmatch.embed.handler import format_halfvec_literal
from jobmatch.embed.onnx_encoder import OnnxEncoder
from jobmatch.ingest.fixtures import open_fixture_http_client, resolve_boards_for_ingest
from jobmatch.ingest.maintenance import refresh_lexeme_df
from jobmatch.ingest.seed import DeterministicFakeEncoder
from jobmatch.logging import configure_logging
from jobmatch.models.profile import Profile, ProfileLocations
from jobmatch.queue.schedule import IngestTriggerResult, trigger_ingest
from jobmatch.search.rerank import NoopReranker

FIXTURES_INGEST_DIR = Path(__file__).resolve().parent / "fixtures" / "ingest_smoke"


def _make_config(
    tmp_path: Path,
    *,
    admin_api_key: str | None = None,
    rate_limit_requests: int | None = None,
    rate_limit_window_seconds: float | None = None,
    readyz_max_ingest_age_hours: float | None = None,
    missing_model_dir: bool = False,
) -> AppConfig:
    raw = yaml.safe_load(DEFAULT_LIMITS_PATH.read_text(encoding="utf-8"))
    assert isinstance(raw, dict)
    if (
        rate_limit_requests is not None
        or rate_limit_window_seconds is not None
        or readyz_max_ingest_age_hours is not None
    ):
        api_sec = raw.setdefault("api", {})
        assert isinstance(api_sec, dict)
        if rate_limit_requests is not None:
            api_sec["rate_limit_requests"] = rate_limit_requests
        if rate_limit_window_seconds is not None:
            api_sec["rate_limit_window_seconds"] = rate_limit_window_seconds
        if readyz_max_ingest_age_hours is not None:
            api_sec["readyz_max_ingest_age_hours"] = readyz_max_ingest_age_hours
    if missing_model_dir:
        emb_sec = raw["embedding"]
        assert isinstance(emb_sec, dict)
        empty_dir = tmp_path / "missing_models"
        empty_dir.mkdir(exist_ok=True)
        emb_sec["local_dir"] = str(empty_dir)

    limits_path = tmp_path / "limits.yaml"
    limits_path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    limits = load_limits(limits_path)
    settings = Settings(
        admin_api_key=SecretStr(admin_api_key) if admin_api_key is not None else None,
        database_url=None,
    )
    return AppConfig(settings=settings, limits=limits)


def _seed_postings(pool: ConnectionPool[Connection[TupleRow]], encoder: DeterministicFakeEncoder) -> list[int]:
    emb_cfg = encoder.config
    postings_spec = [
        (
            "api-job-1",
            "Backend Python Engineer",
            "Examplecorp",
            "Bengaluru, India",
            "Build Python FastAPI and PostgreSQL search APIs in Bengaluru.",
            "onsite",
            ["IN"],
            ["Bengaluru"],
            ["IN"],
            "entry",
            1,
            1_800_000,
            2_400_000,
            ["python", "fastapi", "postgresql"],
        ),
        (
            "api-job-2",
            "Systems C++ Engineer",
            "Acme Labs",
            "Remote - India",
            "Build low-latency C++ and Linux distributed storage engines.",
            "remote",
            ["IN"],
            [],
            ["IN"],
            "mid",
            3,
            2_800_000,
            3_600_000,
            ["c++", "linux"],
        ),
        (
            "api-job-3",
            "ML Search Engineer",
            "Northwind Systems",
            "Hyderabad, India",
            "Rank search candidates with Python, PyTorch, and ONNX Runtime.",
            "hybrid",
            ["IN"],
            ["Hyderabad"],
            ["IN"],
            "senior",
            5,
            3_500_000,
            4_500_000,
            ["python", "pytorch", "onnx"],
        ),
    ]
    ids: list[int] = []
    with pool.connection() as conn, conn.transaction():
        conn.execute(
            """
            INSERT INTO embedding_models (id, name, dims, file_sha256, doc_template)
            VALUES (%s, %s, %s, %s, %s)
            ON CONFLICT (id) DO NOTHING
            """,
            (emb_cfg.model_id, emb_cfg.name, emb_cfg.dims, emb_cfg.files.model.sha256, emb_cfg.doc_template),
        )
        src_row = conn.execute(
            "INSERT INTO sources (kind, board_token, display_name) VALUES (%s, %s, %s) RETURNING id",
            ("synthetic", "api-test-board", "SYNTHETIC API Test Board"),
        ).fetchone()
        assert src_row is not None
        source_id = int(src_row[0])

        for (
            ext_id,
            title,
            company,
            loc,
            desc,
            remote_type,
            countries,
            cities,
            eligible,
            seniority,
            min_years,
            sal_min,
            sal_max,
            skills,
        ) in postings_spec:
            digest = hashlib.sha256(f"{ext_id}:{title}:{desc}".encode()).digest()
            row = conn.execute(
                """
                INSERT INTO postings (
                    source_id, external_id, url, apply_url, title, company, company_norm,
                    location_raw, description, content_hash, status, canonical_id,
                    remote_type, countries, cities, eligible_countries,
                    seniority, min_years, salary_min_inr, salary_max_inr, skills
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, 'active', NULL,
                        %s, %s, %s, %s, %s, %s, %s, %s, %s)
                RETURNING id
                """,
                (
                    source_id,
                    ext_id,
                    f"https://example.invalid/jobs/{ext_id}",
                    f"https://example.invalid/jobs/{ext_id}/apply",
                    title,
                    company,
                    company.lower(),
                    loc,
                    desc,
                    digest,
                    remote_type,
                    countries,
                    cities,
                    eligible,
                    seniority,
                    min_years,
                    sal_min,
                    sal_max,
                    skills,
                ),
            ).fetchone()
            assert row is not None
            posting_id = int(row[0])
            ids.append(posting_id)

            vec = encoder.encode_document(f"{title} | {company} | {', '.join(skills)} | {desc}")
            conn.execute(
                """
                INSERT INTO posting_embeddings (posting_id, model_id, content_hash, embedding)
                VALUES (%s, %s, %s, %s::halfvec)
                """,
                (posting_id, emb_cfg.model_id, digest, format_halfvec_literal(vec)),
            )

        refresh_lexeme_df(conn)
    return ids


def test_signup_stores_only_hash_refuses_underage_and_checks_cookie_and_401(
    db_pool: ConnectionPool[Connection[TupleRow]],
    tmp_path: Path,
) -> None:
    cfg = _make_config(tmp_path)
    encoder = DeterministicFakeEncoder(cfg.limits.embedding)
    app = create_app(config=cfg, pool=db_pool, encoder=encoder)

    with TestClient(app, base_url="https://jobs.example.invalid") as https_client:
        underage = https_client.post(
            "/v1/users",
            json={"is_adult": False, "consent_version": "2026-12"},
            headers={"X-Request-ID": "req-underage-1"},
        )
        assert underage.status_code == 422
        assert underage.headers["X-Request-ID"] == "req-underage-1"
        err_body = underage.json()
        assert err_body["error"]["code"] == "age_requirement_not_met"
        assert err_body["error"]["request_id"] == "req-underage-1"
        assert "set-cookie" not in {k.lower() for k in underage.headers}

        created = https_client.post(
            "/v1/users",
            json={"is_adult": True, "consent_version": "2026-12"},
        )
        assert created.status_code == 201
        payload = created.json()
        api_key = payload["api_key"]
        user_id = UUID(payload["user_id"])
        assert api_key.startswith("jm_")
        assert payload["is_adult"] is True
        assert payload["agent_enabled"] is False
        assert payload["consent_version"] == "2026-12"

        set_cookie_header = created.headers.get("set-cookie", "")
        lower_cookie = set_cookie_header.lower()
        assert "jm_api_key=" in lower_cookie
        assert "httponly" in lower_cookie
        assert "samesite=lax" in lower_cookie
        assert "secure" in lower_cookie

        with db_pool.connection() as conn:
            rows = conn.execute("SELECT id, key_hash, consent_version, is_adult FROM users").fetchall()
        assert len(rows) == 1
        db_user_id, db_key_hash, db_consent_version, db_is_adult = rows[0]
        assert UUID(str(db_user_id)) == user_id
        expected_hash = hashlib.sha256(api_key.encode("utf-8")).digest()
        assert bytes(db_key_hash) == expected_hash
        assert api_key.encode("utf-8") not in bytes(db_key_hash)
        assert db_consent_version == "2026-12"
        assert db_is_adult is True

        # Wrong Bearer key gets a typed 401 with request_id
        wrong_key_resp = https_client.post(
            "/v1/search",
            json={"query": "python"},
            headers={"Authorization": "Bearer wrong-key-value", "X-Request-ID": "req-bad-key"},
        )
        assert wrong_key_resp.status_code == 401
        assert wrong_key_resp.headers["X-Request-ID"] == "req-bad-key"
        wrong_body = wrong_key_resp.json()
        assert wrong_body["error"]["code"] == "invalid_api_key"
        assert wrong_body["error"]["request_id"] == "req-bad-key"

        # Missing auth gets typed 401 with generated request_id
        anon_client = TestClient(app, base_url="https://jobs.example.invalid")
        no_auth = anon_client.post("/v1/search", json={"query": "python"})
        assert no_auth.status_code == 401
        assert no_auth.json()["error"]["code"] == "unauthorized"
        assert no_auth.json()["error"]["request_id"]

    # On localhost HTTP, Secure must be omitted so browser/client keeps the cookie over HTTP.
    with TestClient(app, base_url="http://localhost:8010") as local_client:
        local_signup = local_client.post(
            "/v1/users",
            json={"is_adult": True, "consent_version": "2026-12"},
        )
        assert local_signup.status_code == 201
        local_cookie = local_signup.headers.get("set-cookie", "").lower()
        assert "httponly" in local_cookie
        assert "samesite=lax" in local_cookie
        assert "secure" not in local_cookie

        # Cookie auth works automatically on subsequent requests to localhost.
        cookie_search = local_client.post("/v1/search", json={"query": "python"})
        assert cookie_search.status_code == 200


def test_search_logs_and_validation_and_job_detail_and_compare(
    db_pool: ConnectionPool[Connection[TupleRow]],
    tmp_path: Path,
) -> None:
    cfg = _make_config(tmp_path)
    encoder = DeterministicFakeEncoder(cfg.limits.embedding)
    posting_ids = _seed_postings(db_pool, encoder)
    app = create_app(
        config=cfg, pool=db_pool, encoder=encoder, reranker=NoopReranker()
    )  # plain hybrid; no model files in CI

    with TestClient(app) as client:
        signup = client.post("/v1/users", json={"is_adult": True, "consent_version": "2026-12"})
        assert signup.status_code == 201
        api_key = signup.json()["api_key"]
        user_id = UUID(signup.json()["user_id"])
        auth_headers = {"Authorization": f"Bearer {api_key}"}

        # Standard hybrid search
        res = client.post(
            "/v1/search",
            json={
                "query": "python fastapi",
                "use_profile": False,
                "filters": {"countries": ["IN"]},
                "k": 2,
                "debug": True,
            },
            headers=auth_headers,
        )
        assert res.status_code == 200
        body = res.json()
        assert UUID(body["search_id"])
        assert body["degraded"] == []
        assert len(body["results"]) == 2
        assert body["results"][0]["posting_id"] == posting_ids[0]
        assert body["results"][0]["stage_scores"] is not None

        with db_pool.connection() as conn:
            log_row = conn.execute(
                """
                SELECT user_id, surface, query_text, filters, result_ids, degraded
                FROM search_logs
                WHERE id = %s
                """,
                (UUID(body["search_id"]),),
            ).fetchone()
        assert log_row is not None
        assert UUID(str(log_row[0])) == user_id
        assert log_row[1] == "search"
        assert log_row[2] == "python fastapi"
        assert log_row[3]["countries"] == ["IN"]
        assert list(log_row[4]) == [r["posting_id"] for r in body["results"]]
        assert list(log_row[5]) == []

        # Profile-driven search (use_profile=True with query=None)
        profile = Profile(
            skills=["c++", "linux"],
            years_experience=3,
            locations=ProfileLocations(countries=["IN"], remote_ok=True),
        )
        with db_pool.connection() as conn, conn.transaction():
            conn.execute(
                "INSERT INTO profiles (user_id, data) VALUES (%s, %s::jsonb)",
                (user_id, json.dumps(profile.model_dump(mode="json"))),
            )
        prof_res = client.post(
            "/v1/search",
            json={"use_profile": True, "k": 3, "debug": False},
            headers=auth_headers,
        )
        assert prof_res.status_code == 200
        prof_body = prof_res.json()
        assert len(prof_body["results"]) >= 1
        assert prof_body["results"][0]["stage_scores"] is None

        # k > 50 returns typed 422
        too_many = client.post(
            "/v1/search",
            json={"query": "python", "k": 51},
            headers=auth_headers,
        )
        assert too_many.status_code == 422
        too_many_err = too_many.json()["error"]
        assert too_many_err["code"] == "validation_error"
        assert too_many_err["request_id"]

        # GET /v1/jobs/{id}
        detail = client.get(f"/v1/jobs/{posting_ids[0]}", headers=auth_headers)
        assert detail.status_code == 200
        detail_body = detail.json()
        assert detail_body["posting_id"] == posting_ids[0]
        assert detail_body["title"] == "Backend Python Engineer"
        assert "FastAPI" in detail_body["description"]

        missing_job = client.get("/v1/jobs/999999", headers=auth_headers)
        assert missing_job.status_code == 404
        assert missing_job.json()["error"]["code"] == "job_not_found"
        assert missing_job.json()["error"]["request_id"]

        # POST /v1/jobs/compare with 2-4 ids succeeds and preserves order
        cmp_ok = client.post(
            "/v1/jobs/compare",
            json={"ids": [posting_ids[2], posting_ids[0]]},
            headers=auth_headers,
        )
        assert cmp_ok.status_code == 200
        cmp_jobs = cmp_ok.json()["jobs"]
        assert [j["posting_id"] for j in cmp_jobs] == [posting_ids[2], posting_ids[0]]

        # Compare refuses 1 id, 5 ids, and duplicate ids with typed 422
        for bad_ids in ([posting_ids[0]], [1, 2, 3, 4, 5], [posting_ids[0], posting_ids[0]]):
            bad_cmp = client.post("/v1/jobs/compare", json={"ids": bad_ids}, headers=auth_headers)
            assert bad_cmp.status_code == 422
            assert bad_cmp.json()["error"]["code"] == "validation_error"
            assert bad_cmp.json()["error"]["request_id"]


def test_search_logs_never_emit_query_or_filter_values(
    db_pool: ConnectionPool[Connection[TupleRow]],
    tmp_path: Path,
) -> None:
    cfg = _make_config(tmp_path)
    encoder = DeterministicFakeEncoder(cfg.limits.embedding)
    _seed_postings(db_pool, encoder)
    app = create_app(config=cfg, pool=db_pool, encoder=encoder)

    log_stream = io.StringIO()
    jm_logger = configure_logging(level="DEBUG", stream=log_stream)
    root_logger = logging.getLogger()
    capture_handler = logging.StreamHandler(log_stream)
    root_logger.addHandler(capture_handler)

    try:
        with TestClient(app) as client:
            signup = client.post("/v1/users", json={"is_adult": True, "consent_version": "2026-12"})
            api_key = signup.json()["api_key"]
            auth_headers = {"Authorization": f"Bearer {api_key}"}

            sentinel_query = "SentinelUniqueSearchTokenXYZ991"
            sentinel_city = "SentinelCityTokenQWE882"
            sentinel_country = "ZZ"
            sentinel_salary = 7654321

            ok_resp = client.post(
                "/v1/search",
                json={
                    "query": sentinel_query,
                    "filters": {
                        "cities": [sentinel_city],
                        "countries": [sentinel_country],
                        "remote_types": ["hybrid"],
                        "min_salary_inr": sentinel_salary,
                    },
                    "k": 5,
                },
                headers=auth_headers,
            )
            assert ok_resp.status_code == 200

            # Also verify a validation error does not echo user query/filter values into logs.
            bad_resp = client.post(
                "/v1/search",
                json={
                    "query": sentinel_query,
                    "filters": {"cities": [sentinel_city]},
                    "k": 999,
                },
                headers=auth_headers,
            )
            assert bad_resp.status_code == 422
    finally:
        root_logger.removeHandler(capture_handler)
        jm_logger.handlers.clear()

    captured = log_stream.getvalue()
    lines = [line for line in captured.splitlines() if line.strip()]
    assert len(lines) >= 2
    for line in lines:
        parsed = json.loads(line)
        assert parsed["request_id"]
    assert sentinel_query not in captured
    assert sentinel_city not in captured
    assert f'"{sentinel_country}"' not in captured
    assert str(sentinel_salary) not in captured


def test_search_logs_never_emit_profile_values_and_empty_query_returns_422(
    db_pool: ConnectionPool[Connection[TupleRow]],
    tmp_path: Path,
) -> None:
    cfg = _make_config(tmp_path)
    encoder = DeterministicFakeEncoder(cfg.limits.embedding)
    _seed_postings(db_pool, encoder)
    app = create_app(config=cfg, pool=db_pool, encoder=encoder)

    log_stream = io.StringIO()
    jm_logger = configure_logging(level="DEBUG", stream=log_stream)
    root_logger = logging.getLogger()
    capture_handler = logging.StreamHandler(log_stream)
    root_logger.addHandler(capture_handler)

    sentinel_role = "SentinelProfileRoleABC773"
    sentinel_skill = "sentinel-skill-jkl664"
    sentinel_city = "SentinelProfileCityMNO555"

    try:
        with TestClient(app) as client:
            signup = client.post("/v1/users", json={"is_adult": True, "consent_version": "2026-12"})
            api_key = signup.json()["api_key"]
            user_id = UUID(signup.json()["user_id"])
            auth_headers = {"Authorization": f"Bearer {api_key}"}

            # Empty query with use_profile=False returns typed 422
            empty_res = client.post("/v1/search", json={"use_profile": False}, headers=auth_headers)
            assert empty_res.status_code == 422
            assert empty_res.json()["error"]["code"] == "empty_query"
            assert empty_res.json()["error"]["request_id"]

            profile = Profile(
                skills=[sentinel_skill],
                years_experience=4,
                target_role=sentinel_role,
                locations=ProfileLocations(cities=[sentinel_city], countries=["IN"]),
            )
            with db_pool.connection() as conn, conn.transaction():
                conn.execute(
                    "INSERT INTO profiles (user_id, data) VALUES (%s, %s::jsonb)",
                    (user_id, json.dumps(profile.model_dump(mode="json"))),
                )

            ok_resp = client.post(
                "/v1/search",
                json={"use_profile": True, "k": 5},
                headers=auth_headers,
            )
            assert ok_resp.status_code == 200
    finally:
        root_logger.removeHandler(capture_handler)
        jm_logger.handlers.clear()

    captured = log_stream.getvalue()
    assert sentinel_role not in captured
    assert sentinel_skill not in captured
    assert sentinel_city not in captured


def test_per_key_rate_limit_uses_config_and_returns_typed_429(
    db_pool: ConnectionPool[Connection[TupleRow]],
    tmp_path: Path,
) -> None:
    now_monotonic = [1000.0]

    def fake_clock() -> float:
        return now_monotonic[0]

    cfg = _make_config(tmp_path, rate_limit_requests=3, rate_limit_window_seconds=60.0)
    encoder = DeterministicFakeEncoder(cfg.limits.embedding)
    _seed_postings(db_pool, encoder)
    app = create_app(config=cfg, pool=db_pool, encoder=encoder, rate_limit_clock=fake_clock)

    with TestClient(app) as client:
        key_a = client.post("/v1/users", json={"is_adult": True, "consent_version": "2026-12"}).json()["api_key"]
        key_b = client.post("/v1/users", json={"is_adult": True, "consent_version": "2026-12"}).json()["api_key"]

        for _ in range(3):
            ok = client.post("/v1/search", json={"query": "python"}, headers={"Authorization": f"Bearer {key_a}"})
            assert ok.status_code == 200

        blocked = client.post(
            "/v1/search",
            json={"query": "python"},
            headers={"Authorization": f"Bearer {key_a}", "X-Request-ID": "req-rate-429"},
        )
        assert blocked.status_code == 429
        assert int(blocked.headers["Retry-After"]) >= 1
        err = blocked.json()["error"]
        assert err["code"] == "rate_limited"
        assert err["request_id"] == "req-rate-429"

        # Another key has its own independent bucket.
        other_user = client.post("/v1/search", json={"query": "python"}, headers={"Authorization": f"Bearer {key_b}"})
        assert other_user.status_code == 200

        # Advancing clock past the configured window resets user A's allowance.
        now_monotonic[0] += 61.0
        recovered = client.post("/v1/search", json={"query": "python"}, headers={"Authorization": f"Bearer {key_a}"})
        assert recovered.status_code == 200


def test_readyz_ingest_age_and_embedder_failure_degrades_search_to_fulltext(
    db_pool: ConnectionPool[Connection[TupleRow]],
    tmp_path: Path,
) -> None:
    fixed_now = datetime(2026, 12, 20, 12, 0, 0, tzinfo=UTC)
    cfg = _make_config(tmp_path, readyz_max_ingest_age_hours=24.0, missing_model_dir=True)
    seed_encoder = DeterministicFakeEncoder(cfg.limits.embedding)
    posting_ids = _seed_postings(db_pool, seed_encoder)

    # Record a successful source run 2 hours before fixed_now.
    with db_pool.connection() as conn, conn.transaction():
        src_row = conn.execute("SELECT id FROM sources WHERE board_token = 'api-test-board'").fetchone()
        assert src_row is not None
        conn.execute(
            """
            INSERT INTO source_runs (source_id, started_at, finished_at, status, fetched)
            VALUES (%s, %s, %s, 'success', 3)
            """,
            (int(src_row[0]), fixed_now - timedelta(hours=2, minutes=5), fixed_now - timedelta(hours=2)),
        )

    # 1. With working encoder, /readyz returns 200 and reports last_ingest_age_seconds.
    healthy_app = create_app(config=cfg, pool=db_pool, encoder=seed_encoder, clock=lambda: fixed_now)
    with TestClient(healthy_app) as client:
        assert client.get("/healthz").json() == {"status": "ok"}
        ready_ok = client.get("/readyz")
        assert ready_ok.status_code == 200
        ready_body = ready_ok.json()
        assert ready_body["ready"] is True
        assert ready_body["database"]["ok"] is True
        assert ready_body["embedder"]["ok"] is True
        assert ready_body["last_ingest_age_seconds"] == pytest.approx(7200.0, abs=1.0)
        assert ready_body["ingest"]["status"] == "ok"

    # 2. When embedder cannot load, /readyz fails (503) while still showing last_ingest_age_seconds,
    #    and /v1/search falls back to full-text only with degraded=["embedding_unavailable"].
    def failing_factory() -> OnnxEncoder:
        return OnnxEncoder(cfg.limits.embedding)  # local_dir is empty -> raises ModelFilesMissingError

    degraded_app = create_app(
        config=cfg,
        pool=db_pool,
        encoder_factory=failing_factory,
        reranker=NoopReranker(),  # only the embedder fails here; CI has no reranker files either
        clock=lambda: fixed_now,
    )
    with TestClient(degraded_app) as client:
        ready_fail = client.get("/readyz", headers={"X-Request-ID": "req-ready-fail"})
        assert ready_fail.status_code == 503
        fail_body = ready_fail.json()
        assert fail_body["ready"] is False
        assert fail_body["request_id"] == "req-ready-fail"
        assert fail_body["database"]["ok"] is True
        assert fail_body["embedder"]["ok"] is False
        assert fail_body["embedder"]["detail"] == "ModelFilesMissingError"
        assert fail_body["last_ingest_age_seconds"] == pytest.approx(7200.0, abs=1.0)

        api_key = client.post("/v1/users", json={"is_adult": True, "consent_version": "2026-12"}).json()["api_key"]
        search_res = client.post(
            "/v1/search",
            json={"query": "Backend Python FastAPI", "k": 5, "debug": True},
            headers={"Authorization": f"Bearer {api_key}"},
        )
        assert search_res.status_code == 200
        s_body = search_res.json()
        assert s_body["degraded"] == ["embedding_unavailable"]
        assert len(s_body["results"]) >= 1
        assert s_body["results"][0]["posting_id"] == posting_ids[0]
        assert s_body["results"][0]["stage_scores"]["vector_score"] is None
        assert s_body["results"][0]["stage_scores"]["fulltext_score"] is not None

    # 3. Stale ingest (> max_age_hours) also fails /readyz.
    stale_now = fixed_now + timedelta(hours=30)
    stale_app = create_app(config=cfg, pool=db_pool, encoder=seed_encoder, clock=lambda: stale_now)
    with TestClient(stale_app) as client:
        stale_res = client.get("/readyz")
        assert stale_res.status_code == 503
        assert stale_res.json()["ingest"]["status"] == "stale"
        assert stale_res.json()["ingest"]["ok"] is False


def test_admin_routes_require_admin_api_key_and_run_ingest_and_list_runs(
    db_pool: ConnectionPool[Connection[TupleRow]],
    tmp_path: Path,
) -> None:
    # 1. Without ADMIN_API_KEY configured on server, all admin calls are refused (401).
    unconfigured_cfg = _make_config(tmp_path, admin_api_key=None)
    app_no_admin = create_app(config=unconfigured_cfg, pool=db_pool)
    with TestClient(app_no_admin) as client:
        for method, path in (("POST", "/admin/ingest"), ("GET", "/admin/runs")):
            res = client.request(method, path, headers={"X-Admin-Key": "anything"})
            assert res.status_code == 401
            assert res.json()["error"]["code"] == "admin_unauthorized"
            assert res.json()["error"]["request_id"]

    # 2. With ADMIN_API_KEY configured, wrong/missing keys fail and valid key runs fixture ingest + lists runs.
    cfg = _make_config(tmp_path, admin_api_key="super-secret-admin-key")
    boards = resolve_boards_for_ingest(fixtures_dir=FIXTURES_INGEST_DIR)

    def fixture_ingest_runner(pool: ConnectionPool[Connection[TupleRow]]) -> IngestTriggerResult:
        with open_fixture_http_client(FIXTURES_INGEST_DIR, ingest_config=cfg.limits.ingest) as http_client:
            return trigger_ingest(
                pool,
                boards=boards,
                client=http_client,
                ingest_config=cfg.limits.ingest,
            )

    app = create_app(
        config=cfg,
        pool=db_pool,
        ingest_runner=fixture_ingest_runner,
    )
    with TestClient(app) as client:
        # Missing header
        assert client.get("/admin/runs").status_code == 401
        assert client.post("/admin/ingest").status_code == 401
        # Wrong key
        assert client.get("/admin/runs", headers={"X-Admin-Key": "wrong"}).status_code == 401
        # Normal user key cannot access admin routes
        user_key = client.post("/v1/users", json={"is_adult": True, "consent_version": "2026-12"}).json()["api_key"]
        assert client.get("/admin/runs", headers={"Authorization": f"Bearer {user_key}"}).status_code == 401

        # Valid admin key triggers ingest and lists runs
        ingest_res = client.post("/admin/ingest", headers={"X-Admin-Key": "super-secret-admin-key"})
        assert ingest_res.status_code == 200
        ingest_body = ingest_res.json()
        assert ingest_body["status"] == "completed"
        assert ingest_body["boards_attempted"] >= 1
        assert ingest_body["inserted_total"] >= 1

        runs_res = client.get("/admin/runs", headers={"Authorization": "Bearer super-secret-admin-key"})
        assert runs_res.status_code == 200
        runs_body = runs_res.json()
        assert len(runs_body["runs"]) == ingest_body["boards_attempted"]
        assert all(r["status"] == "success" for r in runs_body["runs"])


def test_database_unavailable_returns_503_with_request_id(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path, missing_model_dir=True)
    app = create_app(config=cfg, pool=None)
    with TestClient(app) as client:
        assert client.get("/healthz").status_code == 200

        ready = client.get("/readyz", headers={"X-Request-ID": "req-no-db"})
        assert ready.status_code == 503
        assert ready.json()["database"]["ok"] is False
        assert ready.json()["request_id"] == "req-no-db"

        signup = client.post(
            "/v1/users",
            json={"is_adult": True, "consent_version": "2026-12"},
            headers={"X-Request-ID": "req-signup-503"},
        )
        assert signup.status_code == 503
        assert signup.json()["error"]["code"] == "database_unavailable"
        assert signup.json()["error"]["request_id"] == "req-signup-503"


def test_unhandled_exception_returns_typed_500_with_request_id(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    app = create_app(config=cfg, pool=None)

    @app.get("/_test/boom")
    def _boom() -> dict[str, str]:
        raise RuntimeError("boom")

    with TestClient(app, raise_server_exceptions=False) as client:
        res = client.get("/_test/boom", headers={"X-Request-ID": "req-boom-500"})
        assert res.status_code == 500
        assert res.headers["X-Request-ID"] == "req-boom-500"
        err = res.json()["error"]
        assert err["code"] == "internal_error"
        assert err["request_id"] == "req-boom-500"


def test_encoder_failure_raises_expected_exception(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path, missing_model_dir=True)
    with pytest.raises(ModelFilesMissingError):
        OnnxEncoder(cfg.limits.embedding)


def test_lifespan_pool_and_readyz_never_run_and_cookie_secure_rules(
    migrated_db_url: str,
    tmp_path: Path,
) -> None:
    raw_cfg = _make_config(tmp_path)
    cfg = AppConfig(
        settings=Settings(database_url=migrated_db_url),
        limits=raw_cfg.limits,
    )
    encoder = DeterministicFakeEncoder(cfg.limits.embedding)
    app = create_app(config=cfg, pool=None, encoder=encoder)

    with TestClient(app, base_url="http://127.0.0.1:8000") as client:
        ready = client.get("/readyz")
        assert ready.status_code == 200
        ready_body = ready.json()
        assert ready_body["ready"] is True
        assert ready_body["ingest"]["status"] == "never_run"
        assert ready_body["last_ingest_age_seconds"] is None

        # Loopback HTTP omits Secure; X-Forwarded-Proto: https forces Secure even on localhost.
        res_http = client.post("/v1/users", json={"is_adult": True, "consent_version": "2026-12"})
        assert res_http.status_code == 201
        assert "secure" not in res_http.headers["set-cookie"].lower()

        res_https_proxy = client.post(
            "/v1/users",
            json={"is_adult": True, "consent_version": "2026-12"},
            headers={"X-Forwarded-Proto": "https"},
        )
        assert res_https_proxy.status_code == 201
        assert "secure" in res_https_proxy.headers["set-cookie"].lower()
