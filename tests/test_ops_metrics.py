"""/metrics and /status: admin-only, Prometheus text with four groups, and no user text in any label."""

from __future__ import annotations

import json
from collections.abc import Iterator
from datetime import timedelta
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from prometheus_client.parser import text_string_to_metric_families
from psycopg import Connection
from psycopg.rows import TupleRow
from psycopg_pool import ConnectionPool

from jobmatch.api.main import create_app
from jobmatch.ingest.seed import DeterministicFakeEncoder
from jobmatch.llm.quota import effective_limits
from jobmatch.ops.metrics import safe_label
from jobmatch.ops.request_stats import RequestStats
from jobmatch.search.rerank import NoopReranker
from tests.test_api_service import _make_config, _seed_postings

ADMIN = "admin-key-for-ops-tests"
QUERY_SENTINEL = "MetricsQuerySentinelQ81"
SKILL_SENTINEL = "metricsskillsentinelz42"
STAGE_SENTINEL = "planted stage with spaces SentinelS9"
SOURCE = "synthetic:api-test-board"


@pytest.fixture()
def ops_client(db_pool: ConnectionPool[Connection[TupleRow]], tmp_path: Path) -> Iterator[TestClient]:
    cfg = _make_config(tmp_path, admin_api_key=ADMIN)
    encoder = DeterministicFakeEncoder(cfg.limits.embedding)
    _seed_postings(db_pool, encoder)
    app = create_app(config=cfg, pool=db_pool, encoder=encoder, reranker=NoopReranker())
    with TestClient(app) as client:
        yield client


def _fill(client: TestClient, pool: ConnectionPool[Connection[TupleRow]]) -> None:
    """Ingestion runs, LLM calls today and earlier, and searches that carry user text."""
    signup = client.post("/v1/users", json={"is_adult": True, "consent_version": "2026-12"})
    headers = {"Authorization": f"Bearer {signup.json()['api_key']}"}
    assert client.put("/v1/profile", json={"skills": [SKILL_SENTINEL, "python"]}, headers=headers).status_code == 200
    assert (
        client.post("/v1/search", json={"query": f"python {QUERY_SENTINEL}", "k": 3}, headers=headers).status_code
        == 200
    )
    assert client.post("/v1/search", json={"use_profile": True, "k": 3}, headers=headers).status_code == 200
    assert 400 <= client.get("/jobs/999999999").status_code < 500  # a 4xx for the error counts
    with pool.connection() as conn:
        source_id = conn.execute("SELECT id FROM sources WHERE board_token = 'api-test-board'").fetchone()
        assert source_id is not None
        conn.execute(
            "INSERT INTO source_runs (source_id, started_at, finished_at, status) VALUES"
            " (%(s)s, now() - interval '3 hours', now() - interval '3 hours', 'success'),"
            " (%(s)s, now() - interval '1 hour', now() - interval '1 hour', 'failed')",
            {"s": source_id[0]},
        )
        conn.execute(
            "INSERT INTO llm_calls (purpose, model, status, input_tokens, output_tokens, thought_tokens, created_at)"
            " VALUES ('extract', 'm', 'ok', 100, 20, 5, now()),"
            " ('extract', 'm', 'rate_limited', NULL, NULL, NULL, now()),"
            " ('agent', 'm', 'ok', 300, 40, 10, now()), ('judge', 'm', 'ok', 999, 999, 999, now() - interval '3 days')"
        )
        conn.execute(
            "INSERT INTO search_logs (surface, query_text, system_version, result_ids, stage_ms)"
            " VALUES ('search', %s, 'v', '{}', %s)",
            (QUERY_SENTINEL, json.dumps({STAGE_SENTINEL: 5.0, "fts": 2.0})),
        )
        conn.commit()


def _families(text: str) -> dict[str, list[tuple[dict[str, str], float]]]:
    out: dict[str, list[tuple[dict[str, str], float]]] = {}
    for family in text_string_to_metric_families(text):
        for sample in family.samples:
            out.setdefault(sample.name, []).append((dict(sample.labels), float(sample.value)))
    return out


def _value(fams: dict[str, list[tuple[dict[str, str], float]]], name: str, **labels: str) -> float:
    matches = [v for lab, v in fams[name] if all(lab.get(k) == want for k, want in labels.items())]
    assert len(matches) == 1, (name, labels, fams.get(name))
    return matches[0]


def test_metrics_and_status_refuse_without_the_admin_key(ops_client: TestClient) -> None:
    for path in ("/metrics", "/status"):
        assert ops_client.get(path).status_code == 401
        assert ops_client.get(path, headers={"X-Admin-Key": "wrong"}).status_code == 401
        signup = ops_client.post("/v1/users", json={"is_adult": True, "consent_version": "2026-12"})
        user_key = {"Authorization": f"Bearer {signup.json()['api_key']}"}
        assert ops_client.get(path, headers=user_key).status_code == 401  # a user key is not the operator's


def test_metrics_parse_as_prometheus_text_with_the_four_groups(
    ops_client: TestClient, db_pool: ConnectionPool[Connection[TupleRow]]
) -> None:
    _fill(ops_client, db_pool)
    resp = ops_client.get("/metrics", headers={"X-Admin-Key": ADMIN})
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/plain") and "version=" in resp.headers["content-type"]
    fams = _families(resp.text)

    # 1. Ingestion runs per source and status.
    assert _value(fams, "jobmatch_ingest_runs_total", source=SOURCE, status="success") == 1
    assert _value(fams, "jobmatch_ingest_runs_total", source=SOURCE, status="failed") == 1
    age = _value(fams, "jobmatch_ingest_last_success_age_seconds", source=SOURCE)
    assert timedelta(hours=2.9).total_seconds() < age < timedelta(hours=3.1).total_seconds()

    # 2. Latency per search stage.
    stages = {lab["stage"] for lab, _ in fams["jobmatch_search_stage_latency_ms"]}
    assert "fts" in stages and len(stages) >= 2
    assert {lab["quantile"] for lab, _ in fams["jobmatch_search_stage_latency_ms"]} == {"0.5", "0.95"}

    # 3. Error rate.
    assert _value(fams, "jobmatch_http_requests_total", status_class="4xx") >= 1
    assert _value(fams, "jobmatch_http_requests_total", status_class="2xx") >= 4
    assert 0.0 <= _value(fams, "jobmatch_http_error_ratio") <= 1.0

    # 4. LLM calls and tokens per purpose, today only, against budget.
    assert _value(fams, "jobmatch_llm_calls_today", purpose="extract", status="ok") == 1
    assert _value(fams, "jobmatch_llm_calls_today", purpose="extract", status="rate_limited") == 1
    assert _value(fams, "jobmatch_llm_tokens_today", purpose="agent", kind="input") == 300
    assert _value(fams, "jobmatch_llm_tokens_today", purpose="judge", kind="input") == 0  # 3 days ago
    llm_cfg = ops_client.app.state.runtime.config.limits.llm  # type: ignore[attr-defined]
    expected = effective_limits(llm_cfg, llm_cfg.default_model, "agent").purpose_rpd
    assert _value(fams, "jobmatch_llm_budget_today", purpose="agent") == expected


def test_no_query_text_or_profile_value_appears_in_any_metric_label(
    ops_client: TestClient, db_pool: ConnectionPool[Connection[TupleRow]]
) -> None:
    _fill(ops_client, db_pool)
    text = ops_client.get("/metrics", headers={"X-Admin-Key": ADMIN}).text
    for sentinel in (QUERY_SENTINEL, SKILL_SENTINEL, "SentinelS9"):
        assert sentinel.lower() not in text.lower()
    labels = [value for fam in _families(text).values() for lab, _ in fam for value in lab.values()]
    assert labels
    assert all(safe_label(value) == value for value in labels)
    stages = {lab["stage"] for lab, _ in _families(text)["jobmatch_search_stage_latency_ms"]}
    assert "other" in stages  # the planted free-text stage key was replaced, not exposed


def test_status_page_shows_the_four_sections(
    ops_client: TestClient, db_pool: ConnectionPool[Connection[TupleRow]]
) -> None:
    _fill(ops_client, db_pool)
    resp = ops_client.get("/status", headers={"X-Admin-Key": ADMIN})
    assert resp.status_code == 200 and resp.headers["cache-control"] == "no-store"
    for heading in ("Ingestion per source", "Search latency per stage", "Errors", "LLM use today"):
        assert heading in resp.text
    assert "synthetic: api-test-board" in resp.text and "failed" in resp.text
    assert QUERY_SENTINEL not in resp.text and SKILL_SENTINEL not in resp.text and "SentinelS9" not in resp.text


def test_safe_label_keeps_tokens_and_drops_free_text() -> None:
    assert safe_label("greenhouse:acme-co") == "greenhouse:acme-co"
    assert safe_label("rerank") == "rerank"
    for bad in ("two words", "x" * 65, "", "a/b", "<script>", 'quote"d'):
        assert safe_label(bad) == "other"


def test_request_stats_count_by_class_and_give_the_error_ratio() -> None:
    stats = RequestStats()
    for code in (200, 201, 302, 404, 500, 503, 99, 700):
        stats.record(code)
    counts = stats.snapshot()
    assert counts == {"2xx": 2, "3xx": 1, "4xx": 1, "5xx": 2}
    assert RequestStats.error_ratio(counts) == pytest.approx(2 / 6)
    assert RequestStats.error_ratio({"2xx": 0, "5xx": 0}) == 0.0
