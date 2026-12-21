"""Tests for feedback recording, feedback shift math, GET /v1/recommendations, and web card Save/Dismiss."""

from __future__ import annotations

import hashlib
import math
import re
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path
from uuid import UUID

import numpy as np
import pytest
from fastapi.testclient import TestClient
from numpy.typing import NDArray
from psycopg import Connection
from psycopg.rows import TupleRow
from psycopg_pool import ConnectionPool

from jobmatch.api.limits import InProcessRateLimiter
from jobmatch.api.main import create_app
from jobmatch.config import DEFAULT_LIMITS_PATH, AppConfig, Settings, load_limits
from jobmatch.embed.handler import format_halfvec_literal
from jobmatch.ingest.maintenance import refresh_lexeme_df
from jobmatch.ingest.seed import DeterministicFakeEncoder
from jobmatch.models.profile import Profile, ProfileLocations
from jobmatch.profile.feedback import (
    compute_adjusted_embedding,
    resolve_feedback_sets,
)
from jobmatch.search.rerank import NoopReranker
from jobmatch.search.service import SearchService
from tests.test_api_service import _make_config, _seed_postings


def _signup(client: TestClient) -> tuple[dict[str, str], UUID]:
    resp = client.post("/v1/users", json={"is_adult": True, "consent_version": "2026-12"})
    assert resp.status_code == 201
    return {"Authorization": f"Bearer {resp.json()['api_key']}"}, UUID(resp.json()["user_id"])


def test_feedback_shift_matches_hand_computed_example_with_config_weights() -> None:
    limits = load_limits()
    assert limits.feedback.positive_weight == pytest.approx(0.75)
    assert limits.feedback.negative_weight == pytest.approx(0.15)

    # Hand-computed 3-D example:
    # base = [1, 0, 0]
    # saved + applied = [[0, 1, 0], [0, 0, 1]] -> mean = [0, 0.5, 0.5]
    # dismissed = [[0, 1, 0]] -> mean = [0, 1.0, 0]
    # raw = [1.0, 0.75 * 0.5 - 0.15 * 1.0, 0.75 * 0.5] = [1.0, 0.225, 0.375]
    # norm = sqrt(1.0^2 + 0.225^2 + 0.375^2) = sqrt(1.19125)
    base = [1.0, 0.0, 0.0]
    pos = [[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    neg = [[0.0, 1.0, 0.0]]

    shifted = compute_adjusted_embedding(base, positive_embeddings=pos, negative_embeddings=neg)
    expected_raw = np.array([1.0, 0.225, 0.375], dtype=np.float64)
    expected = (expected_raw / math.sqrt(1.19125)).astype(np.float32)

    assert shifted == pytest.approx(expected, abs=1e-6)
    assert float(np.linalg.norm(shifted)) == pytest.approx(1.0, abs=1e-6)

    # Changing configured weights changes the shift proportionally.
    custom = compute_adjusted_embedding(
        base,
        positive_embeddings=pos,
        negative_embeddings=neg,
        positive_weight=0.5,
        negative_weight=0.25,
    )
    custom_raw = np.array([1.0, 0.5 * 0.5 - 0.25 * 1.0, 0.5 * 0.5], dtype=np.float64)
    custom_exp = (custom_raw / float(np.linalg.norm(custom_raw))).astype(np.float32)
    assert custom == pytest.approx(custom_exp, abs=1e-6)


def test_resolve_feedback_sets_handles_unsave_dismiss_apply_and_click() -> None:
    sets = resolve_feedback_sets(
        [
            (10, "click"),
            (11, "save"),
            (11, "unsave"),
            (12, "save"),
            (12, "apply"),  # same posting saved + applied counts once
            (13, "dismiss"),
            (14, "save"),
            (14, "dismiss"),  # dismiss supersedes prior save
        ]
    )
    assert sets.positive_ids == [12]
    assert sets.negative_ids == [13, 14]
    assert sets.state_by_posting == {12: "applied", 13: "dismissed", 14: "dismissed"}


@pytest.fixture()
def api_setup(
    db_pool: ConnectionPool[Connection[TupleRow]], tmp_path: Path
) -> Iterator[tuple[TestClient, ConnectionPool[Connection[TupleRow]], list[int], DeterministicFakeEncoder]]:
    cfg = _make_config(tmp_path)
    encoder = DeterministicFakeEncoder(cfg.limits.embedding)
    posting_ids = _seed_postings(db_pool, encoder)
    app = create_app(config=cfg, pool=db_pool, encoder=encoder, reranker=NoopReranker())
    with TestClient(app) as client:
        yield client, db_pool, posting_ids, encoder


def test_feedback_records_kind_search_id_and_rank_shown_and_updates_profile_shift(
    api_setup: tuple[TestClient, ConnectionPool[Connection[TupleRow]], list[int], DeterministicFakeEncoder],
) -> None:
    client, db_pool, posting_ids, encoder = api_setup
    headers, user_id = _signup(client)
    other_headers, _ = _signup(client)

    profile = Profile(
        skills=["python", "fastapi", "postgresql"],
        years_experience=1,
        seniority=["entry"],
        locations=ProfileLocations(countries=["IN"], cities=["Bengaluru"], remote_ok=True),
        target_role="backend engineer",
    )
    assert client.put("/v1/profile", json=profile.model_dump(mode="json"), headers=headers).status_code == 200

    search_resp = client.post("/v1/search", json={"query": "python backend", "k": 5}, headers=headers)
    assert search_resp.status_code == 200
    search_id = search_resp.json()["search_id"]
    results = search_resp.json()["results"]
    assert len(results) >= 3

    p_click = results[0]["posting_id"]
    p_save = results[1]["posting_id"]
    p_dismiss = results[2]["posting_id"]
    p_apply = posting_ids[0] if posting_ids[0] != p_save else posting_ids[1]

    events_to_post = [
        {"posting_id": p_click, "kind": "click", "search_id": search_id, "rank": 1},
        {"posting_id": p_save, "kind": "save", "search_id": search_id, "rank": 2},
        {"posting_id": p_dismiss, "kind": "dismiss", "search_id": search_id, "rank": 3},
        {"posting_id": p_apply, "kind": "apply", "search_id": search_id, "rank": 4},
    ]
    for payload in events_to_post:
        resp = client.post("/v1/feedback", json=payload, headers=headers)
        assert resp.status_code == 201, resp.text
        body = resp.json()
        assert body["posting_id"] == payload["posting_id"]
        assert body["kind"] == payload["kind"]
        assert body["search_id"] == search_id
        assert body["rank"] == payload["rank"]
        assert body["embedding_updated"] is True

    with db_pool.connection() as conn:
        db_rows = conn.execute(
            """
            SELECT posting_id, kind, search_id::text, rank
            FROM feedback_events
            WHERE user_id = %s
            ORDER BY id ASC
            """,
            (user_id,),
        ).fetchall()
        assert db_rows == [
            (p_click, "click", search_id, 1),
            (p_save, "save", search_id, 2),
            (p_dismiss, "dismiss", search_id, 3),
            (p_apply, "apply", search_id, 4),
        ]

        prof_row = conn.execute(
            "SELECT base_embedding::real[], adjusted_embedding::real[] FROM profiles WHERE user_id = %s",
            (user_id,),
        ).fetchone()
        assert prof_row is not None and prof_row[0] is not None and prof_row[1] is not None
        emb_rows = conn.execute(
            "SELECT posting_id, embedding::real[] FROM posting_embeddings WHERE model_id = %s AND posting_id = ANY(%s)",
            (encoder.config.model_id, [p_save, p_apply, p_dismiss]),
        ).fetchall()

    emb_map = {int(r[0]): np.asarray(r[1], dtype=np.float32) for r in emb_rows}
    pos_ids = sorted({p_save, p_apply})
    expected_adjusted = compute_adjusted_embedding(
        np.asarray(prof_row[0], dtype=np.float32),
        positive_embeddings=[emb_map[pid] for pid in pos_ids],
        negative_embeddings=[emb_map[p_dismiss]],
    )
    # Postgres halfvec stores float16 (~1e-3 precision).
    assert np.asarray(prof_row[1], dtype=np.float32) == pytest.approx(expected_adjusted, abs=2e-3)

    # Validation checks: missing job -> 404, another user's search_id -> 422, unauthenticated -> 401.
    assert client.post("/v1/feedback", json={"posting_id": 999999, "kind": "save"}, headers=headers).status_code == 404
    bad_search = client.post(
        "/v1/feedback",
        json={"posting_id": p_save, "kind": "save", "search_id": search_id, "rank": 1},
        headers=other_headers,
    )
    assert bad_search.status_code == 422
    assert bad_search.json()["error"]["code"] == "invalid_search_id"
    assert TestClient(client.app).post("/v1/feedback", json={"posting_id": p_save, "kind": "save"}).status_code == 401


def test_recommendations_rank_through_search_service_with_no_llm_and_reflect_feedback(
    db_pool: ConnectionPool[Connection[TupleRow]],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    llm_prefixes = ("jobmatch.llm", "jobmatch.agent", "google.genai")
    before_llm = {m for m in sys.modules if m.startswith(llm_prefixes)}

    cfg = _make_config(tmp_path)
    emb_cfg = cfg.limits.embedding

    # Create a controlled deterministic encoder with orthogonal unit vectors so feedback shift re-orders cleanly.
    class _OrthogonalEncoder(DeterministicFakeEncoder):
        def _vec_for(self, text: str) -> NDArray[np.float32]:
            vec = np.zeros(emb_cfg.dims, dtype=np.float32)
            lowered = text.lower()
            if "alpha" in lowered:
                vec[0] = 1.0
            elif "beta" in lowered:
                vec[1] = 1.0
            elif "gamma" in lowered:
                vec[0] = 0.2
                vec[1] = 0.98
            elif "delta" in lowered:
                vec[0] = 0.2
                vec[1] = 0.8
                vec[2] = 0.56
            elif "epsilon" in lowered:
                vec[0] = 0.2
                vec[1] = 0.8
                vec[2] = -0.56
            else:
                vec[3] = 1.0
            norm = float(np.linalg.norm(vec))
            return (vec / norm).astype(np.float32)

        def encode_query(self, query: str) -> NDArray[np.float32]:
            del query
            # Query initially points closer to alpha [1, 0, 0] than gamma [0.2, 0.98, 0] or beta [0, 1, 0].
            vec = np.zeros(emb_cfg.dims, dtype=np.float32)
            vec[0] = 0.9
            vec[1] = math.sqrt(1.0 - 0.9 * 0.9)
            return vec

        def encode_document(self, text: str) -> NDArray[np.float32]:
            return self._vec_for(text)

    encoder = _OrthogonalEncoder(emb_cfg)
    with db_pool.connection() as conn, conn.transaction():
        conn.execute(
            """
            INSERT INTO embedding_models (id, name, dims, file_sha256, doc_template)
            VALUES (%s, %s, %s, %s, %s)
            ON CONFLICT (id) DO NOTHING
            """,
            (emb_cfg.model_id, emb_cfg.name, emb_cfg.dims, emb_cfg.files.model.sha256, emb_cfg.doc_template),
        )
        src = conn.execute(
            "INSERT INTO sources (kind, board_token, display_name) "
            "VALUES ('synthetic', 'rec-test', 'SYNTHETIC Rec') RETURNING id"
        ).fetchone()
        assert src is not None
        source_id = int(src[0])

        postings: dict[str, int] = {}
        for key, title, desc in (
            ("alpha", "Python Engineer", "Python backend role alpha."),
            ("beta", "Python Engineer", "Python backend role beta."),
            ("gamma", "Python Engineer", "Python backend role gamma."),
            ("delta", "Python Engineer", "Python backend role delta."),
            ("epsilon", "Python Engineer", "Python backend role epsilon."),
        ):
            digest = hashlib.sha256(title.encode()).digest()
            row = conn.execute(
                """
                INSERT INTO postings (
                    source_id, external_id, url, title, company, company_norm,
                    description, content_hash, status, canonical_id, skills
                )
                VALUES (%s, %s, %s, %s, 'Acme Labs', 'acme labs', %s, %s, 'active', NULL, %s)
                RETURNING id
                """,
                (source_id, key, f"https://example.invalid/{key}", title, desc, digest, ["python"]),
            ).fetchone()
            assert row is not None
            pid = int(row[0])
            postings[key] = pid
            vec = encoder.encode_document(f"{title} {desc}")
            conn.execute(
                "INSERT INTO posting_embeddings (posting_id, model_id, content_hash, embedding) "
                "VALUES (%s, %s, %s, %s::halfvec)",
                (pid, emb_cfg.model_id, digest, format_halfvec_literal(vec)),
            )
        refresh_lexeme_df(conn)

    # Spy on SearchService.search to prove GET /v1/recommendations calls it directly.
    search_calls: list[dict[str, object]] = []
    orig_search = SearchService.search

    def spy_search(self: SearchService, conn: Connection[TupleRow], **kwargs: object) -> object:
        search_calls.append(dict(kwargs))
        return orig_search(self, conn, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(SearchService, "search", spy_search)

    app = create_app(config=cfg, pool=db_pool, encoder=encoder, reranker=NoopReranker())
    with TestClient(app) as client:
        assert client.get("/v1/recommendations").status_code == 401
        headers, user_id = _signup(client)

        no_prof = client.get("/v1/recommendations", headers=headers)
        assert no_prof.status_code == 422
        assert no_prof.json()["error"]["code"] == "profile_required"

        prof = Profile(skills=["python"], target_role="engineer")
        assert client.put("/v1/profile", json=prof.model_dump(mode="json"), headers=headers).status_code == 200

        rec_before = client.get("/v1/recommendations", params={"k": 5}, headers=headers)
        assert rec_before.status_code == 200, rec_before.text
        before_ids = [r["posting_id"] for r in rec_before.json()["results"]]
        assert before_ids[0] == postings["alpha"]
        assert len(search_calls) == 1
        assert search_calls[0]["query"] is None
        assert search_calls[0]["profile"] == prof
        assert search_calls[0]["query_vector"] is not None

        # Save beta & gamma + dismiss alpha -> shift moves beta & gamma ahead of alpha!
        rec_search_id = rec_before.json()["search_id"]
        beta_rank = before_ids.index(postings["beta"]) + 1
        gamma_rank = before_ids.index(postings["gamma"]) + 1
        assert (
            client.post(
                "/v1/feedback",
                json={"posting_id": postings["beta"], "kind": "save", "search_id": rec_search_id, "rank": beta_rank},
                headers=headers,
            ).status_code
            == 201
        )
        assert (
            client.post(
                "/v1/feedback",
                json={
                    "posting_id": postings["gamma"],
                    "kind": "save",
                    "search_id": rec_search_id,
                    "rank": gamma_rank,
                },
                headers=headers,
            ).status_code
            == 201
        )
        assert (
            client.post(
                "/v1/feedback",
                json={"posting_id": postings["alpha"], "kind": "dismiss", "search_id": rec_search_id, "rank": 1},
                headers=headers,
            ).status_code
            == 201
        )

        rec_after = client.get("/v1/recommendations", params={"k": 5}, headers=headers)
        assert rec_after.status_code == 200
        after_ids = [r["posting_id"] for r in rec_after.json()["results"]]
        assert after_ids[0] in {postings["beta"], postings["gamma"]}
        assert postings["alpha"] not in after_ids[:2]

    # Verify search_logs recorded surface='recommend' and no LLM modules were imported.
    with db_pool.connection() as conn:
        surfaces = [
            row[0]
            for row in conn.execute(
                "SELECT surface FROM search_logs WHERE user_id = %s ORDER BY created_at ASC", (user_id,)
            ).fetchall()
        ]
    assert surfaces == ["recommend", "recommend"]
    after_llm = {m for m in sys.modules if m.startswith(llm_prefixes)}
    assert after_llm - before_llm == set(), f"Unexpected LLM modules loaded: {sorted(after_llm - before_llm)}"

    # Verify in a clean Python process that the recommendation & feedback modules import zero LLM/agent modules.
    proc = subprocess.run(  # noqa: S603
        [
            sys.executable,
            "-c",
            (
                "import sys, jobmatch.profile.feedback, jobmatch.api.routes.feedback, "
                "jobmatch.api.routes.search, jobmatch.search.service; "
                "bad = [m for m in sys.modules if m.startswith(('jobmatch.llm', 'jobmatch.agent', 'google.genai'))]; "
                "assert not bad, bad"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_web_job_cards_save_and_dismiss_with_and_without_js(
    db_pool: ConnectionPool[Connection[TupleRow]],
    tmp_path: Path,
) -> None:
    cfg = AppConfig(
        settings=Settings(database_url=None),
        limits=load_limits(DEFAULT_LIMITS_PATH),
    )
    encoder = DeterministicFakeEncoder(cfg.limits.embedding)
    _seed_postings(db_pool, encoder)

    limiter = InProcessRateLimiter(max_requests=50, window_seconds=60.0)
    app = create_app(config=cfg, pool=db_pool, encoder=encoder, reranker=NoopReranker(), rate_limiter=limiter)

    with TestClient(app) as client:
        headers, user_id = _signup(client)
        api_key = headers["Authorization"].removeprefix("Bearer ")
        client.cookies.update({"jm_api_key": api_key})

        # Save a profile so /recommendations also works.
        assert (
            client.post(
                "/profile",
                data={"skills": "python, fastapi", "years_experience": "2", "cities": "Bengaluru"},
            ).status_code
            == 200
        )

        # Search page returns job cards with Save and Dismiss forms carrying search_id and rank.
        search_html = client.post("/", data={"query": "python", "k": "10"})
        assert search_html.status_code == 200
        assert 'action="/feedback"' in search_html.text
        assert 'name="kind" value="save"' in search_html.text
        assert 'name="kind" value="dismiss"' in search_html.text

        posting_matches = re.findall(r'name="posting_id" value="(\d+)"', search_html.text)
        search_id_match = re.search(r'name="search_id" value="([0-9a-f-]+)"', search_html.text)
        rank_matches = re.findall(r'name="rank" value="(\d+)"', search_html.text)
        assert len(posting_matches) >= 2
        assert search_id_match is not None
        assert "1" in rank_matches

        first_pid = int(posting_matches[0])
        second_pid = int(posting_matches[2]) if len(posting_matches) > 2 else int(posting_matches[1])
        search_id = search_id_match.group(1)

        # 1. HTMX Save on card 1.
        htmx_save = client.post(
            "/feedback",
            data={"posting_id": str(first_pid), "kind": "save", "search_id": search_id, "rank": "1"},
            headers={"HX-Request": "true"},
        )
        assert htmx_save.status_code == 200
        assert "Saved (Unsave)" in htmx_save.text
        assert 'name="kind" value="unsave"' in htmx_save.text

        # 2. Plain POST (JS off) Dismiss on card 2 from /recommendations.
        rec_page = client.get("/recommendations")
        assert rec_page.status_code == 200
        assert "Saved (Unsave)" in rec_page.text
        assert 'action="/feedback"' in rec_page.text

        plain_dismiss = client.post(
            "/feedback",
            data={
                "posting_id": str(second_pid),
                "kind": "dismiss",
                "rank": "2",
                "next_path": "/recommendations",
            },
            follow_redirects=False,
        )
        assert plain_dismiss.status_code == 303
        assert plain_dismiss.headers["location"] == "/recommendations"

        rec_after = client.get("/recommendations")
        assert rec_after.status_code == 200
        assert "Dismissed" in rec_after.text

        # GET /feedback is never accepted (no feedback values in URL).
        assert client.get("/feedback", params={"posting_id": str(first_pid), "kind": "save"}).status_code == 405

    with db_pool.connection() as conn:
        rows = conn.execute(
            "SELECT posting_id, kind, search_id::text, rank FROM feedback_events WHERE user_id = %s ORDER BY id ASC",
            (user_id,),
        ).fetchall()
    assert rows[0] == (first_pid, "save", search_id, 1)
    assert rows[1][0] == second_pid and rows[1][1] == "dismiss" and rows[1][3] == 2
