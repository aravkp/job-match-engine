"""SmartRecruiters, Recruitee and Jobicy adapters, against made-up payloads in each API's real shape."""

from __future__ import annotations

from datetime import UTC, datetime

import httpx
import pytest
import respx

from jobmatch.api.web.view import source_link_label
from jobmatch.config import IngestConfig, load_limits
from jobmatch.extraction.rules import read_location
from jobmatch.ingest import BoardConfig, PoliteHttpClient
from jobmatch.ingest.adapters import AdapterPayloadError, JobicyAdapter, RecruiteeAdapter, SmartRecruitersAdapter

NOW = datetime(2026, 12, 24, 12, 0, tzinfo=UTC)
SR = "https://api.smartrecruiters.com/v1/companies/examplecorp/postings"


def _client(max_age: int | None = 30) -> PoliteHttpClient:
    config: IngestConfig = load_limits().ingest.model_copy(
        update={"seconds_between_requests": 0.0, "max_posting_age_days": max_age}
    )
    return PoliteHttpClient(config, sleep=lambda _: None, wall_clock=lambda: NOW)


def _sr_detail(job_id: str, **changes: object) -> dict[str, object]:
    detail: dict[str, object] = {
        "id": job_id,
        "name": "SYNTHETIC Data Analyst",
        "active": True,
        "releasedDate": "2026-12-20T18:55:24.865Z",
        "postingUrl": f"https://jobs.smartrecruiters.com/examplecorp/{job_id}",
        "applyUrl": f"https://jobs.smartrecruiters.com/examplecorp/{job_id}?oga=true",
        "location": {
            "city": "Bengaluru",
            "country": "in",
            "remote": False,
            "hybrid": False,
            "fullLocation": "Bengaluru, KA, India",
        },
        "compensation": {"min": 1200000, "max": 1800000, "currency": "INR", "period": "YEARLY"},
        "jobAd": {
            "sections": {
                "companyDescription": {"title": "Company Description", "text": "<p>SYNTHETIC company.</p>"},
                "jobDescription": {"title": "Job Description", "text": "<p>Write <b>SQL</b>.</p>"},
                "qualifications": {"title": "Qualifications", "text": "<ul><li>Python</li></ul>"},
            }
        },
    }
    return detail | changes


@respx.mock
def test_smartrecruiters_pages_filters_and_reads_each_posting() -> None:
    first = [{"id": str(n), "visibility": "PUBLIC"} for n in range(2)]
    second = [{"id": "2", "visibility": "PUBLIC"}, {"id": "3", "visibility": "INTERNAL"}]
    listing = respx.get(SR).mock(
        side_effect=[
            httpx.Response(200, json={"totalFound": 4, "content": first}),
            httpx.Response(200, json={"totalFound": 4, "content": second}),
        ]
    )
    respx.get(f"{SR}/0").respond(json=_sr_detail("0"))
    respx.get(f"{SR}/1").respond(status_code=404)
    remote = {"city": None, "remote": True, "hybrid": False, "fullLocation": "India"}
    respx.get(f"{SR}/2").respond(
        json=_sr_detail("2", location=remote, compensation={"min": 0, "max": 0, "currency": "INR", "period": "YEARLY"})
    )
    internal = respx.get(f"{SR}/3").respond(json=_sr_detail("3"))

    board = BoardConfig(kind="smartrecruiters", slug="examplecorp", name="Examplecorp", country="in")
    with _client() as client:
        postings = SmartRecruitersAdapter().fetch_board(board, client)

    query = listing.calls[0].request.url.params
    assert query["country"] == "in"
    assert query["releasedAfter"] == "2026-11-24T12:00:00.000Z"
    assert listing.calls[1].request.url.params["offset"] == "2"
    assert not internal.called

    assert [p.external_id for p in postings] == ["0", "2"]
    job = postings[0]
    assert job.company == "Examplecorp"
    assert job.location == "Bengaluru, India"
    assert read_location(job.title, job.location).countries == ["IN"]
    assert job.remote_type is None  # false flags are defaults, not "on-site"
    assert job.pay == "INR 1200000 - 1800000 (YEARLY)"
    assert job.posted_at == datetime(2026, 12, 20, 18, 55, 24, 865000, tzinfo=UTC)
    assert job.description.index("SQL") < job.description.index("Python") < job.description.index("SYNTHETIC company")
    assert "<" not in job.description
    assert postings[1].remote_type == "remote" and postings[1].location == "India" and postings[1].pay is None


@respx.mock
def test_smartrecruiters_caps_requests_for_a_huge_company(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("jobmatch.ingest.adapters.smartrecruiters.MAX_POSTINGS_PER_BOARD", 2)
    content = [{"id": str(n), "visibility": "PUBLIC"} for n in range(3)]
    listing = respx.get(SR).respond(json={"totalFound": 900, "content": content})
    for n in range(3):
        respx.get(f"{SR}/{n}").respond(json=_sr_detail(str(n)))
    with _client(max_age=None) as client:
        postings = SmartRecruitersAdapter().fetch_board(
            BoardConfig(kind="smartrecruiters", slug="examplecorp", name="Examplecorp"), client
        )
    assert len(postings) == 2 and listing.call_count == 1
    assert "releasedAfter" not in listing.calls[0].request.url.params


@respx.mock
def test_recruitee_maps_published_offers() -> None:
    offer = {
        "id": 77,
        "status": "published",
        "title": "SYNTHETIC Engineer",
        "careers_url": "https://jobs.example.invalid/o/engineer",
        "careers_apply_url": "https://jobs.example.invalid/o/engineer/c/new",
        "description": "<p>Build.</p>",
        "requirements": "<p>Python</p>",
        "published_at": "2026-12-08 09:00:31 UTC",
        "locations": [{"city": "Pune", "country": "India"}, {"city": "Utrecht", "country": "Netherlands"}],
        "remote": False,
        "hybrid": True,
        "on_site": False,
        "salary": {"min": "3750", "max": "5250", "period": "month", "currency": "EUR"},
    }
    draft = offer | {"id": 78, "status": "draft"}
    respx.get("https://examplecorp.recruitee.com/api/offers/").respond(json={"offers": [offer, draft]})
    with _client() as client:
        postings = RecruiteeAdapter().fetch_board(
            BoardConfig(kind="recruitee", slug="examplecorp", name="Examplecorp"), client
        )
    assert len(postings) == 1
    job = postings[0]
    assert (job.external_id, job.location, job.remote_type) == ("77", "Pune, India; Utrecht, Netherlands", "hybrid")
    assert job.pay == "EUR 3750 - 5250 (month)"
    assert job.posted_at == datetime(2026, 12, 8, 9, 0, 31, tzinfo=UTC)
    assert job.description == "Build.\n\nPython"


@pytest.mark.parametrize("token", ["evil.example/x", "a.b", "-bad", "localhost:80#"])
def test_recruitee_rejects_a_token_that_would_change_the_host(token: str) -> None:
    with _client() as client, pytest.raises(AdapterPayloadError):
        RecruiteeAdapter().fetch_board(BoardConfig(kind="recruitee", slug=token, name="Examplecorp"), client)


@respx.mock
def test_jobicy_follows_the_cursor_and_links_only_to_jobicy() -> None:
    job = {
        "id": 5,
        "url": "https://jobicy.com/jobs/5-synthetic",
        "jobTitle": "SYNTHETIC Writer &amp; Editor",
        "companyName": "Examplecorp",
        "jobGeo": "Hong Kong,  Singapore",
        "jobDescription": "<p>Write.</p>",
        "pubDate": "2026-12-23T17:31:14+00:00",
        "salaryMin": 50000,
        "salaryMax": 60000,
        "salaryCurrency": "USD",
        "salaryPeriod": "yearly",
    }
    route = respx.get("https://jobicy.com/api/jobs").mock(
        side_effect=[
            httpx.Response(200, json={"jobs": [job], "hasMore": True, "nextCursor": "abc"}),
            httpx.Response(200, json={"jobs": [job | {"id": 6, "jobGeo": "Anywhere"}], "hasMore": False}),
        ]
    )
    with _client() as client:
        postings = JobicyAdapter().fetch_board(BoardConfig(kind="jobicy", slug="apac", name="Jobicy"), client)
    assert route.calls[0].request.url.params["geo"] == "apac"
    assert route.calls[1].request.url.params["cursor"] == "abc"
    first, second = postings
    assert first.title == "SYNTHETIC Writer & Editor" and first.company == "Examplecorp"
    assert first.url == first.apply_url == "https://jobicy.com/jobs/5-synthetic"
    assert first.location == "Remote - Hong Kong, Singapore" and first.remote_type == "remote"
    assert second.location is not None
    assert read_location(second.title, second.location).eligible_countries == ["*"]


def test_source_link_label_credits_job_sites() -> None:
    assert source_link_label("https://jobicy.com/jobs/5") == "View on Jobicy"
    assert source_link_label("https://news.ycombinator.com/item?id=1") == "View on Hacker News"
    assert source_link_label("https://jobicy.com.example.invalid/") == "Original posting"
    assert source_link_label(None) == "Original posting"
