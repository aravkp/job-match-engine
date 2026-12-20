"""Offline tests for the Hacker News 'Who is hiring' adapter using hand-written Algolia responses."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import httpx
import pytest
import respx
from psycopg import Connection
from psycopg.rows import TupleRow
from psycopg_pool import ConnectionPool

from jobmatch.config import IngestConfig, load_limits
from jobmatch.ingest.adapters import AdapterPayloadError, BoardConfig, HNAdapter, SourceAdapter
from jobmatch.ingest.http import PoliteHttpClient
from jobmatch.ingest.registry import DEFAULT_REGISTRY, fetch_boards
from jobmatch.ingest.runs import run_board_ingest

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures" / "adapters"


def _load_fixture(name: str) -> object:
    return json.loads((FIXTURES_DIR / name).read_text(encoding="utf-8"))


def _fast_ingest_config() -> IngestConfig:
    return load_limits().ingest.model_copy(update={"seconds_between_requests": 0.0})


def test_hn_adapter_registered_in_default_registry() -> None:
    assert "hn" in DEFAULT_REGISTRY
    adapter = DEFAULT_REGISTRY.get("hn")
    assert isinstance(adapter, SourceAdapter)
    assert isinstance(adapter, HNAdapter)
    assert adapter.kind == "hn"


def test_hn_adapter_selects_latest_hiring_thread_and_top_level_comments_only() -> None:
    search_payload = _load_fixture("hn_search.json")
    thread_payload = _load_fixture("hn_thread.json")
    board = BoardConfig(kind="hn", slug="whoishiring", name="Hacker News: Who is hiring")

    with respx.mock(assert_all_called=True) as mock:
        search_route = mock.get(
            "https://hn.algolia.com/api/v1/search_by_date",
            params={"tags": "story,author_whoishiring"},
        ).mock(return_value=httpx.Response(200, json=search_payload))
        item_route = mock.get("https://hn.algolia.com/api/v1/items/42900001").mock(
            return_value=httpx.Response(200, json=thread_payload)
        )

        with PoliteHttpClient(_fast_ingest_config()) as client:
            results = fetch_boards([board], client=client)

    assert search_route.call_count == 1
    assert item_route.call_count == 1
    assert len(results) == 1
    postings = results[0].postings

    # Nested reply (42900102) and deleted comment (42900301) must be excluded.
    assert [p.external_id for p in postings] == ["42900101", "42900201"]

    first = postings[0]
    assert first.source_kind == "hn"
    assert first.url == "https://news.ycombinator.com/item?id=42900101"
    assert first.company == "Examplecorp"
    assert first.location == "Bengaluru, India / Remote"
    assert first.title == "Senior Backend Engineer, ML Engineer"
    assert "Roles: Senior Backend Engineer, ML Engineer" in first.description
    assert "careers@examplecorp.invalid" not in first.description
    assert "examplecorp.invalid" not in first.description
    assert "[email]" in first.description
    assert first.posted_at == datetime(2026, 12, 1, 16, 15, tzinfo=UTC)

    second = postings[1]
    assert second.source_kind == "hn"
    assert second.url == "https://news.ycombinator.com/item?id=42900201"
    assert second.company == "Acme Labs"
    assert second.location == "Remote (India / US)"
    assert second.title == "Platform Engineer, Data Engineer, Product Designer"
    assert "Roles: Platform Engineer, Data Engineer, Product Designer" in second.description
    assert "talent@acmelabs.invalid" not in second.description
    assert "[email]" in second.description

    for posting in postings:
        serialized = posting.model_dump_json()
        for username in ("synthetic_hn_poster_alpha", "synthetic_hn_poster_beta", "synthetic_hn_replier_one"):
            assert username not in serialized


def test_hn_ingest_stores_no_commenter_username_in_any_row_column(
    db_pool: ConnectionPool[Connection[TupleRow]],
) -> None:
    search_payload = _load_fixture("hn_search.json")
    thread_payload = _load_fixture("hn_thread.json")
    board = BoardConfig(kind="hn", slug="whoishiring", name="Hacker News: Who is hiring")

    with respx.mock(assert_all_called=True) as mock:
        mock.get(
            "https://hn.algolia.com/api/v1/search_by_date",
            params={"tags": "story,author_whoishiring"},
        ).mock(return_value=httpx.Response(200, json=search_payload))
        mock.get("https://hn.algolia.com/api/v1/items/42900001").mock(
            return_value=httpx.Response(200, json=thread_payload)
        )

        with PoliteHttpClient(_fast_ingest_config()) as client:
            report = run_board_ingest(db_pool, board, client=client, ingest_config=_fast_ingest_config())

    assert report.run.status == "success"
    assert report.run.inserted == 2

    forbidden_usernames = (
        "synthetic_hn_poster_alpha",
        "synthetic_hn_poster_beta",
        "synthetic_hn_replier_one",
        "synthetic_hn_deleted",
    )
    with db_pool.connection() as conn:
        rows = conn.execute("SELECT * FROM postings ORDER BY external_id").fetchall()
        assert len(rows) == 2
        for row in rows:
            row_values = " | ".join(str(col) for col in row if col is not None)
            for username in forbidden_usernames:
                assert username not in row_values
            assert "careers@examplecorp.invalid" not in row_values
            assert "talent@acmelabs.invalid" not in row_values

        urls = [row[0] for row in conn.execute("SELECT url FROM postings ORDER BY external_id").fetchall()]
        assert urls == [
            "https://news.ycombinator.com/item?id=42900101",
            "https://news.ycombinator.com/item?id=42900201",
        ]


def test_hn_adapter_handles_empty_hits_and_rejects_malformed_payloads() -> None:
    board = BoardConfig(kind="hn", slug="whoishiring", name="Hacker News: Who is hiring")

    with respx.mock(assert_all_called=True) as mock:
        mock.get(
            "https://hn.algolia.com/api/v1/search_by_date",
            params={"tags": "story,author_whoishiring"},
        ).mock(return_value=httpx.Response(200, json={"hits": []}))
        with PoliteHttpClient(_fast_ingest_config()) as client:
            results = fetch_boards([board], client=client)
        assert len(results) == 1
        assert results[0].postings == []

    with respx.mock(assert_all_called=True) as mock:
        mock.get(
            "https://hn.algolia.com/api/v1/search_by_date",
            params={"tags": "story,author_whoishiring"},
        ).mock(return_value=httpx.Response(200, json={"hits": "not-a-list"}))
        with (
            PoliteHttpClient(_fast_ingest_config()) as client,
            pytest.raises(AdapterPayloadError, match="hits"),
        ):
            fetch_boards([board], client=client)

    with respx.mock(assert_all_called=True) as mock:
        mock.get(
            "https://hn.algolia.com/api/v1/search_by_date",
            params={"tags": "story,author_whoishiring"},
        ).mock(return_value=httpx.Response(200, json=_load_fixture("hn_search.json")))
        mock.get("https://hn.algolia.com/api/v1/items/42900001").mock(
            return_value=httpx.Response(200, json={"id": 42900001, "children": "bad"})
        )
        with (
            PoliteHttpClient(_fast_ingest_config()) as client,
            pytest.raises(AdapterPayloadError, match="children"),
        ):
            fetch_boards([board], client=client)
