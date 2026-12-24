"""Offline fixture tests for SourceAdapter protocol, registry, Greenhouse, Ashby, and Lever."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import httpx
import pytest
import respx

from jobmatch.config import IngestConfig, load_limits
from jobmatch.ingest.adapters import (
    AshbyAdapter,
    BoardConfig,
    GreenhouseAdapter,
    LeverAdapter,
    SourceAdapter,
)
from jobmatch.ingest.adapters.ashby import ASHBY_TIMEOUT_SECONDS
from jobmatch.ingest.http import DuplicateBoardFetchError, PoliteHttpClient
from jobmatch.ingest.normalize import normalize_posting
from jobmatch.ingest.registry import (
    DEFAULT_REGISTRY,
    UnknownSourceError,
    create_default_registry,
    fetch_boards,
)
from tests.fixtures.dummy_adapter import DummyAdapter

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures" / "adapters"


def _load_json_fixture(filename: str) -> object:
    return json.loads((FIXTURES_DIR / filename).read_text(encoding="utf-8"))


def _fast_ingest_config() -> IngestConfig:
    return load_limits().ingest.model_copy(update={"seconds_between_requests": 0.0})


def test_default_registry_contains_builtin_adapters() -> None:
    kinds = ("ashby", "greenhouse", "hn", "jobicy", "lever", "recruitee", "smartrecruiters")
    assert DEFAULT_REGISTRY.kinds() == kinds
    for kind in kinds:
        assert kind in DEFAULT_REGISTRY
        adapter = DEFAULT_REGISTRY.get(kind)
        assert isinstance(adapter, SourceAdapter)
        assert adapter.kind == kind

    with pytest.raises(UnknownSourceError):
        DEFAULT_REGISTRY.get("nonexistent")


def test_dummy_adapter_one_file_and_one_registry_line_picked_up_by_run() -> None:
    registry = create_default_registry()
    registry.register(DummyAdapter())  # one registry line for tests/fixtures/dummy_adapter.py

    boards = [
        BoardConfig(kind="dummy", slug="examplecorp", name="Examplecorp"),
        BoardConfig(kind="dummy", slug="disabled-co", name="Disabled Co", enabled=False),
    ]
    payload = {
        "items": [
            {
                "id": "d-1",
                "url": "https://dummy.example.invalid/jobs/d-1",
                "title": "SYNTHETIC Search Engineer",
                "description": "SYNTHETIC dummy role",
            }
        ]
    }

    with respx.mock(assert_all_called=True) as mock:
        route = mock.get("https://dummy.example.invalid/boards/examplecorp").mock(
            return_value=httpx.Response(200, json=payload)
        )
        with PoliteHttpClient(_fast_ingest_config()) as client:
            results = fetch_boards(boards, client=client, registry=registry)

    assert route.call_count == 1
    assert len(results) == 1
    assert results[0].board.slug == "examplecorp"
    assert len(results[0].postings) == 1
    assert results[0].postings[0].external_id == "d-1"
    assert results[0].postings[0].title == "SYNTHETIC Search Engineer"


def test_run_rejects_second_fetch_of_same_board() -> None:
    payload = _load_json_fixture("greenhouse.json")
    boards = [
        BoardConfig(kind="greenhouse", slug="examplecorp", name="Examplecorp"),
        BoardConfig(kind="greenhouse", slug="examplecorp", name="Examplecorp"),
    ]

    with respx.mock(assert_all_called=True) as mock:
        route = mock.get("https://boards-api.greenhouse.io/v1/boards/examplecorp/jobs?content=true").mock(
            return_value=httpx.Response(200, json=payload)
        )
        with (
            PoliteHttpClient(_fast_ingest_config()) as client,
            pytest.raises(DuplicateBoardFetchError),
        ):
            fetch_boards(boards, client=client)

    assert route.call_count == 1


def test_greenhouse_adapter_mapping_dates_and_double_unescape() -> None:
    payload = _load_json_fixture("greenhouse.json")
    board = BoardConfig(kind="greenhouse", slug="examplecorp", name="Examplecorp")
    url = "https://boards-api.greenhouse.io/v1/boards/examplecorp/jobs?content=true"

    with respx.mock(assert_all_called=True) as mock:
        route = mock.get(url).mock(return_value=httpx.Response(200, json=payload))
        with PoliteHttpClient(_fast_ingest_config()) as client:
            results = fetch_boards([board], client=client)

    # Single list request only; never one extra request per job.
    assert route.call_count == 1
    assert len(results) == 1
    postings = results[0].postings
    assert len(postings) == 2

    first = postings[0]
    assert first.external_id == "900101"
    assert first.url == "https://job-boards.greenhouse.io/examplecorp/jobs/900101"
    assert first.apply_url is None
    assert first.title == "Backend Engineer (Search)"
    assert first.company == "Examplecorp"
    assert first.location == "Bengaluru, India"
    assert first.pay is None
    assert first.source_kind == "greenhouse"
    assert first.remote_type is None
    # 2026-12-01T09:00:00-05:00 -> 14:00 UTC
    assert first.posted_at == datetime(2026, 12, 1, 14, 0, tzinfo=UTC)
    assert "<p>" not in first.description
    assert "&lt;" not in first.description
    assert "Python 3.12 & FastAPI" in first.description
    assert "PostgreSQL and pgvector" in first.description

    second = postings[1]
    assert second.external_id == "900102"
    assert second.title == "Platform & Data Engineer"
    # updated_at is present in fixture, first_published is absent -> posted_at MUST be NULL.
    assert second.posted_at is None
    assert second.location == "Hyderabad, India; Remote, India"
    # Double-escaped HTML (&amp;lt;h2&amp;gt;...) must come out clean.
    for artifact in ("&amp;", "&lt;", "&gt;", "<h2>", "<p>", "<li>"):
        assert artifact not in second.description
    assert "Overview" in second.description
    assert "Join Examplecorp & partners on data pipelines." in second.description
    assert "3+ years C++17 or Python" in second.description

    for posting in postings:
        normalized = normalize_posting(posting)
        assert normalized.company_norm == "examplecorp"


def test_ashby_adapter_listed_workplace_id_salary_locations_and_timeout() -> None:
    payload = _load_json_fixture("ashby.json")
    board = BoardConfig(kind="ashby", slug="acmelabs", name="Acme Labs")
    url = "https://api.ashbyhq.com/posting-api/job-board/acmelabs?includeCompensation=true"

    with respx.mock(assert_all_called=True) as mock:
        route = mock.get(url).mock(return_value=httpx.Response(200, json=payload))
        with PoliteHttpClient(_fast_ingest_config(), timeout_seconds=30.0) as client:
            results = fetch_boards([board], client=client)

    assert route.call_count == 1
    # Ashby must pass a generous timeout for >10 MB boards.
    timeout_ext = route.calls[0].request.extensions.get("timeout", {})
    assert isinstance(timeout_ext, dict)
    assert timeout_ext.get("read") == ASHBY_TIMEOUT_SECONDS
    assert ASHBY_TIMEOUT_SECONDS >= 120.0

    postings = results[0].postings
    # Job 3 has isListed=false and must be skipped.
    assert len(postings) == 2
    assert [p.external_id for p in postings] == [
        "ashby-job-101",
        "9f8e7d6c-1234-4321-9999-abcdef123456",
    ]

    first = postings[0]
    assert first.source_kind == "ashby"
    assert first.company == "Acme Labs"
    assert first.url == "https://jobs.ashbyhq.com/acmelabs/ashby-job-101"
    assert first.apply_url == "https://jobs.ashbyhq.com/acmelabs/ashby-job-101/application"
    # Hybrid MUST NOT become Remote even when isRemote is true.
    assert first.remote_type == "hybrid"
    # Primary postalAddress + secondaryLocations kept.
    assert first.location == "Bengaluru, KA, India; Mumbai, MH, India; Pune"
    # Only Salary component parsed; EquityPercentage and Bonus ignored.
    assert first.pay == "INR 3500000 - 5000000 (1 YEAR)"
    assert "Equity" not in first.pay
    assert "Bonus" not in first.pay
    assert "500000 (" not in first.pay
    # 2026-12-05T11:30:00+05:30 -> 06:00 UTC
    assert first.posted_at == datetime(2026, 12, 5, 6, 0, tzinfo=UTC)
    assert "ONNX Runtime inference" in first.description

    second = postings[1]
    assert second.external_id == "9f8e7d6c-1234-4321-9999-abcdef123456"
    assert second.remote_type == "remote"
    assert second.location == "Remote - India"
    # Only EquityCashValue in compensation -> pay must be None.
    assert second.pay is None
    assert second.posted_at is None

    for posting in postings:
        normalized = normalize_posting(posting)
        assert normalized.company_norm == "acme labs"


def test_lever_adapter_paging_lists_and_optional_fields() -> None:
    page1 = _load_json_fixture("lever_page1.json")
    page2 = _load_json_fixture("lever_page2.json")
    board = BoardConfig(kind="lever", slug="examplecorp", name="Examplecorp", region="global")

    registry = create_default_registry()
    registry.register(LeverAdapter(page_size=2), replace=True)

    with respx.mock(assert_all_called=True) as mock:
        route_p1 = mock.get(
            "https://api.lever.co/v0/postings/examplecorp",
            params={"mode": "json", "skip": "0", "limit": "2"},
        ).mock(return_value=httpx.Response(200, json=page1))
        route_p2 = mock.get(
            "https://api.lever.co/v0/postings/examplecorp",
            params={"mode": "json", "skip": "2", "limit": "2"},
        ).mock(return_value=httpx.Response(200, json=page2))

        with PoliteHttpClient(_fast_ingest_config()) as client:
            results = fetch_boards([board], client=client, registry=registry)

    assert route_p1.call_count == 1
    assert route_p2.call_count == 1
    postings = results[0].postings
    assert [p.external_id for p in postings] == ["lever-job-001", "lever-job-002", "lever-job-003"]

    first = postings[0]
    assert first.source_kind == "lever"
    assert first.title == "Senior Search Engineer"
    assert first.url == "https://jobs.lever.co/examplecorp/lever-job-001"
    assert first.apply_url == "https://jobs.lever.co/examplecorp/lever-job-001/apply"
    assert first.remote_type == "hybrid"
    assert first.location == "Bengaluru, IN"
    assert first.pay == "INR 2800000 - 4200000 (per-year-salary)"
    assert first.posted_at == datetime.fromtimestamp(1764585600000 / 1000.0, tz=UTC)
    # Joined description + lists[] + additional.
    assert "Build retrieval infrastructure at Examplecorp." in first.description
    assert "Requirements" in first.description
    assert "5+ years Python" in first.description
    assert "Experience with PostgreSQL full-text search" in first.description
    assert "Nice to have" in first.description
    assert "Competitive benefits and learning budget." in first.description

    second = postings[1]
    assert second.remote_type == "onsite"
    assert second.location == "Mumbai; Pune"
    # Missing salaryRange and createdAt handled cleanly.
    assert second.pay is None
    assert second.posted_at is None
    assert "Core Skills" in second.description
    assert "Linux administration" in second.description

    third = postings[2]
    assert third.remote_type == "remote"
    assert "FastAPI and Jinja2" in third.description
    assert "Async-first engineering culture." in third.description


def test_lever_adapter_uses_eu_host_when_region_is_eu() -> None:
    eu_payload = _load_json_fixture("lever_eu.json")
    board = BoardConfig(kind="lever", slug="eurocorp", name="Eurocorp", region="eu")

    with respx.mock(assert_all_called=True) as mock:
        eu_route = mock.get(
            "https://api.eu.lever.co/v0/postings/eurocorp",
            params={"mode": "json", "skip": "0", "limit": "100"},
        ).mock(return_value=httpx.Response(200, json=eu_payload))

        with PoliteHttpClient(_fast_ingest_config()) as client:
            results = fetch_boards([board], client=client)

    assert eu_route.call_count == 1
    postings = results[0].postings
    assert len(postings) == 1
    posting = postings[0]
    assert posting.external_id == "lever-eu-001"
    assert posting.location == "Berlin, DE"
    assert posting.remote_type is None  # "unspecified" -> None
    assert posting.pay is None
    assert posting.posted_at is None
    assert "Python and C# interoperability" in posting.description
    assert "Relocation support in Germany." in posting.description

    normalized = normalize_posting(posting)
    assert normalized.company_norm == "eurocorp"


def test_direct_adapter_calls_also_enforce_once_per_run() -> None:
    payload = _load_json_fixture("greenhouse.json")
    board = BoardConfig(kind="greenhouse", slug="examplecorp", name="Examplecorp")
    adapter = GreenhouseAdapter()

    with respx.mock(assert_all_called=True) as mock:
        mock.get("https://boards-api.greenhouse.io/v1/boards/examplecorp/jobs?content=true").mock(
            return_value=httpx.Response(200, json=payload)
        )
        with PoliteHttpClient(_fast_ingest_config()) as client:
            adapter.fetch_board(board, client)
            with pytest.raises(DuplicateBoardFetchError):
                adapter.fetch_board(board, client)


def test_ashby_adapter_protocol_and_direct_instantiation() -> None:
    assert isinstance(GreenhouseAdapter(), SourceAdapter)
    assert isinstance(AshbyAdapter(), SourceAdapter)
    assert isinstance(LeverAdapter(), SourceAdapter)


def test_ashby_missing_workplace_type_with_is_remote_true_stays_none() -> None:
    payload = {
        "jobs": [
            {
                "title": "SYNTHETIC Systems Engineer",
                "isListed": True,
                "isRemote": True,
                "jobUrl": "https://jobs.ashbyhq.com/acmelabs/slug-only-id?source=careers",
                "descriptionPlain": "SYNTHETIC text",
                "compensation": {
                    "compensationTiers": [
                        {
                            "components": [
                                {"compensationType": "Salary", "summary": "INR 25L - 30L"},
                            ]
                        }
                    ]
                },
            }
        ]
    }
    board = BoardConfig(kind="ashby", slug="acmelabs", name="Acme Labs")
    with respx.mock(assert_all_called=True) as mock:
        mock.get("https://api.ashbyhq.com/posting-api/job-board/acmelabs?includeCompensation=true").mock(
            return_value=httpx.Response(200, json=payload)
        )
        with PoliteHttpClient(_fast_ingest_config()) as client:
            postings = AshbyAdapter().fetch_board(board, client)

    assert len(postings) == 1
    assert postings[0].external_id == "slug-only-id"
    assert postings[0].remote_type is None
    assert postings[0].pay == "INR 25L - 30L"


def test_lever_paging_terminates_on_empty_trailing_page() -> None:
    page1 = _load_json_fixture("lever_page1.json")
    board = BoardConfig(kind="lever", slug="examplecorp", name="Examplecorp", region="global")

    with respx.mock(assert_all_called=True) as mock:
        mock.get(
            "https://api.lever.co/v0/postings/examplecorp",
            params={"mode": "json", "skip": "0", "limit": "2"},
        ).mock(return_value=httpx.Response(200, json=page1))
        mock.get(
            "https://api.lever.co/v0/postings/examplecorp",
            params={"mode": "json", "skip": "2", "limit": "2"},
        ).mock(return_value=httpx.Response(200, json=[]))

        with PoliteHttpClient(_fast_ingest_config()) as client:
            postings = LeverAdapter(page_size=2).fetch_board(board, client)

    assert [p.external_id for p in postings] == ["lever-job-001", "lever-job-002"]
