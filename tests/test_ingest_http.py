"""Tests for jobmatch.ingest.http (PoliteHttpClient) using respx and an injected clock."""

from __future__ import annotations

import io
import json
from datetime import UTC, datetime

import httpx
import pytest
import respx

from jobmatch.config import IngestConfig, load_limits
from jobmatch.ingest.http import (
    DuplicateBoardFetchError,
    HttpFetchError,
    HttpStatusError,
    PoliteHttpClient,
    build_user_agent,
    get_package_version,
    parse_retry_after,
)
from jobmatch.logging import configure_logging, request_id_context


class FakeClock:
    """Deterministic clock and sleeper where sleep advances monotonic time."""

    def __init__(self, start: float = 100.0) -> None:
        self.now = start
        self.sleeps: list[float] = []

    def clock(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


def _make_ingest_config(*, seconds_between_requests: float = 1.0) -> IngestConfig:
    base = load_limits().ingest
    return base.model_copy(update={"seconds_between_requests": seconds_between_requests})


def test_user_agent_includes_package_version_and_contact_url() -> None:
    limits_ingest = load_limits().ingest
    expected_ua = f"jobmatch/{get_package_version()} (+{limits_ingest.user_agent_contact})"
    assert build_user_agent(limits_ingest.user_agent_contact) == expected_ua

    with respx.mock(assert_all_called=True) as mock:
        route = mock.get("https://boards-api.greenhouse.io/v1/boards/examplecorp/jobs").mock(
            return_value=httpx.Response(200, json={"jobs": []})
        )
        with PoliteHttpClient(limits_ingest) as client:
            assert client.user_agent == expected_ua
            client.get_json("https://boards-api.greenhouse.io/v1/boards/examplecorp/jobs")

    sent_ua = route.calls[0].request.headers.get("user-agent", "")
    assert sent_ua == expected_ua
    assert limits_ingest.user_agent_contact in sent_ua


def test_per_host_one_second_spacing_with_injected_clock() -> None:
    fake = FakeClock(start=50.0)
    cfg = _make_ingest_config(seconds_between_requests=1.0)

    with respx.mock(assert_all_called=True) as mock:
        gh_route = mock.get("https://boards-api.greenhouse.io/v1/boards/a/jobs").mock(
            return_value=httpx.Response(200, json={"jobs": []})
        )
        gh_route_2 = mock.get("https://boards-api.greenhouse.io/v1/boards/b/jobs").mock(
            return_value=httpx.Response(200, json={"jobs": []})
        )
        ashby_route = mock.get("https://api.ashbyhq.com/posting-api/job-board/c").mock(
            return_value=httpx.Response(200, json={"jobs": []})
        )

        with PoliteHttpClient(cfg, clock=fake.clock, sleep=fake.sleep) as client:
            # First request to Greenhouse: no sleep.
            client.get_json("https://boards-api.greenhouse.io/v1/boards/a/jobs")
            assert fake.sleeps == []

            # Immediate request to a DIFFERENT host (Ashby): no sleep.
            client.get_json("https://api.ashbyhq.com/posting-api/job-board/c")
            assert fake.sleeps == []

            # Advance clock by 0.25s, then hit Greenhouse again: must sleep 0.75s.
            fake.now += 0.25
            client.get_json("https://boards-api.greenhouse.io/v1/boards/b/jobs")
            assert fake.sleeps == [pytest.approx(0.75)]

            # Immediate third hit to Greenhouse: must sleep full 1.0s.
            client.get_json("https://boards-api.greenhouse.io/v1/boards/a/jobs")
            assert fake.sleeps == [pytest.approx(0.75), pytest.approx(1.0)]

    assert gh_route.call_count == 2
    assert gh_route_2.call_count == 1
    assert ashby_route.call_count == 1


def test_retries_on_429_honouring_numeric_and_http_date_retry_after() -> None:
    fake = FakeClock(start=10.0)
    wall_now = datetime(2026, 12, 16, 12, 0, 0, tzinfo=UTC)
    cfg = _make_ingest_config(seconds_between_requests=1.0)
    url = "https://boards-api.greenhouse.io/v1/boards/examplecorp/jobs"

    with respx.mock(assert_all_called=True) as mock:
        route = mock.get(url).mock(
            side_effect=[
                httpx.Response(429, headers={"Retry-After": "4"}, json={"error": "rate_limited"}),
                httpx.Response(
                    429,
                    headers={"Retry-After": "Wed, 16 Dec 2026 12:00:07 GMT"},
                    json={"error": "still_limited"},
                ),
                httpx.Response(200, json={"jobs": []}),
            ]
        )
        with PoliteHttpClient(
            cfg,
            max_retries=3,
            base_backoff_seconds=1.0,
            jitter_fn=lambda _: 0.0,
            clock=fake.clock,
            sleep=fake.sleep,
            wall_clock=lambda: wall_now,
        ) as client:
            payload = client.get_json(url)

    assert payload == {"jobs": []}
    assert route.call_count == 3
    assert fake.sleeps == [4.0, 7.0]


def test_retries_on_503_with_exponential_backoff_and_jitter() -> None:
    fake = FakeClock(start=0.0)
    cfg = _make_ingest_config(seconds_between_requests=1.0)
    url = "https://api.lever.co/v0/postings/examplecorp"

    with respx.mock(assert_all_called=True) as mock:
        route = mock.get(url).mock(
            side_effect=[
                httpx.Response(503, text="unavailable"),
                httpx.Response(503, text="unavailable"),
                httpx.Response(503, text="unavailable"),
                httpx.Response(200, json=[]),
            ]
        )
        with PoliteHttpClient(
            cfg,
            max_retries=3,
            base_backoff_seconds=1.0,
            max_backoff_seconds=10.0,
            jitter_fn=lambda d: 0.1 * d,
            clock=fake.clock,
            sleep=fake.sleep,
        ) as client:
            payload = client.get_json(url)

    assert payload == []
    assert route.call_count == 4
    # attempt 0 -> 1.0 + 0.1 = 1.1; attempt 1 -> 2.0 + 0.2 = 2.2; attempt 2 -> 4.0 + 0.4 = 4.4
    assert fake.sleeps == [pytest.approx(1.1), pytest.approx(2.2), pytest.approx(4.4)]


def test_retries_exhausted_raises_http_status_error_without_body_leak() -> None:
    fake = FakeClock(start=0.0)
    cfg = _make_ingest_config(seconds_between_requests=0.0)
    url = "https://api.ashbyhq.com/posting-api/job-board/examplecorp"
    error_body = "SYNTHETIC_INTERNAL_SERVER_TRACEBACK_DO_NOT_LEAK"

    with respx.mock(assert_all_called=True) as mock:
        route = mock.get(url).mock(return_value=httpx.Response(502, text=error_body))
        with (
            PoliteHttpClient(
                cfg,
                max_retries=2,
                base_backoff_seconds=0.5,
                jitter_fn=lambda _: 0.0,
                clock=fake.clock,
                sleep=fake.sleep,
            ) as client,
            pytest.raises(HttpStatusError) as exc_info,
        ):
            client.get_json(url)

    assert route.call_count == 3
    assert exc_info.value.status_code == 502
    assert error_body not in str(exc_info.value)
    assert fake.sleeps == [0.5, 1.0]


def test_no_retry_on_404_and_other_non_429_4xx() -> None:
    fake = FakeClock(start=0.0)
    cfg = _make_ingest_config(seconds_between_requests=1.0)
    url = "https://boards-api.greenhouse.io/v1/boards/missing-board/jobs"
    error_body = "SYNTHETIC_404_BODY_DO_NOT_LOG"
    stream = io.StringIO()
    configure_logging("INFO", stream=stream)

    with respx.mock(assert_all_called=True) as mock:
        route = mock.get(url).mock(return_value=httpx.Response(404, text=error_body))
        with (
            request_id_context("req-http-404"),
            PoliteHttpClient(cfg, max_retries=3, clock=fake.clock, sleep=fake.sleep) as client,
            pytest.raises(HttpStatusError) as exc_info,
        ):
            client.get_json(url)

    assert route.call_count == 1
    assert fake.sleeps == []
    assert exc_info.value.status_code == 404
    assert error_body not in str(exc_info.value)

    log_lines = [json.loads(line) for line in stream.getvalue().strip().splitlines()]
    assert len(log_lines) == 1
    assert log_lines[0]["request_id"] == "req-http-404"
    assert log_lines[0]["status_code"] == 404
    assert error_body not in stream.getvalue()


def test_second_fetch_of_same_board_in_one_run_raises() -> None:
    cfg = _make_ingest_config(seconds_between_requests=0.0)
    with PoliteHttpClient(cfg) as client:
        client.claim_board("greenhouse:examplecorp")
        assert client.is_board_fetched("greenhouse:examplecorp")
        with pytest.raises(DuplicateBoardFetchError):
            client.claim_board("greenhouse:examplecorp")
        with pytest.raises(DuplicateBoardFetchError):
            client.claim_board("GREENHOUSE:EXAMPLECORP")

    # A new run gets a fresh client and can fetch the board again.
    with PoliteHttpClient(cfg) as new_run_client:
        new_run_client.claim_board("greenhouse:examplecorp")


def test_parse_retry_after_invalid_and_edge_cases() -> None:
    now = datetime(2026, 12, 16, 12, 0, 0, tzinfo=UTC)
    assert parse_retry_after(None, now=now) is None
    assert parse_retry_after("   ", now=now) is None
    assert parse_retry_after("not-a-date", now=now) is None
    assert parse_retry_after("-5", now=now) == 0.0
    assert parse_retry_after("nan", now=now) is None
    assert parse_retry_after("2.5", now=now) == 2.5
    assert parse_retry_after("Wed, 16 Dec 2026 11:59:50 GMT", now=now) == 0.0


def test_invalid_json_raises_http_fetch_error() -> None:
    cfg = _make_ingest_config(seconds_between_requests=0.0)
    url = "https://boards-api.greenhouse.io/v1/boards/examplecorp/jobs"
    with respx.mock(assert_all_called=True) as mock:
        mock.get(url).mock(return_value=httpx.Response(200, text="<html>not json</html>"))
        with (
            PoliteHttpClient(cfg) as client,
            pytest.raises(HttpFetchError),
        ):
            client.get_json(url)


def test_retries_on_transient_transport_error_then_succeeds() -> None:
    fake = FakeClock(start=0.0)
    cfg = _make_ingest_config(seconds_between_requests=0.0)
    url = "https://boards-api.greenhouse.io/v1/boards/examplecorp/jobs"

    with respx.mock(assert_all_called=True) as mock:
        route = mock.get(url).mock(
            side_effect=[
                httpx.ReadTimeout("timed out"),
                httpx.Response(200, json={"jobs": []}),
            ]
        )
        with PoliteHttpClient(
            cfg,
            max_retries=2,
            base_backoff_seconds=1.5,
            jitter_fn=lambda _: 0.0,
            clock=fake.clock,
            sleep=fake.sleep,
        ) as client:
            payload = client.get_json(url)

    assert payload == {"jobs": []}
    assert route.call_count == 2
    assert fake.sleeps == [1.5]
