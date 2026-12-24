"""Shared polite HTTP client for source adapters: per-host pacing, retries, and User-Agent."""

from __future__ import annotations

import logging
import math
import secrets
import time
from collections.abc import Callable, Mapping
from datetime import UTC, datetime, timedelta
from email.utils import parsedate_to_datetime
from importlib.metadata import PackageNotFoundError, version
from types import TracebackType
from urllib.parse import urlsplit

import httpx

from jobmatch.config import IngestConfig, load_limits
from jobmatch.logging import log_event

DEFAULT_TIMEOUT_SECONDS = 60.0


class HttpFetchError(RuntimeError):
    """Raised when an HTTP request fails after retries or returns invalid content."""


class HttpStatusError(HttpFetchError):
    """Raised when an endpoint returns a non-retryable 4xx or exhausts retries on 429/5xx."""

    def __init__(self, status_code: int, url: str, message: str | None = None) -> None:
        self.status_code = status_code
        self.url = url
        detail = message or f"HTTP {status_code} from {urlsplit(url).netloc}"
        super().__init__(detail)


class DuplicateBoardFetchError(RuntimeError):
    """Raised when the same board is fetched more than once within a single run."""


def get_package_version() -> str:
    """Return the installed jobmatch distribution version, or '0.1.0' when running from source."""
    try:
        return version("jobmatch")
    except PackageNotFoundError:
        return "0.1.0"


def build_user_agent(contact: str, pkg_version: str | None = None) -> str:
    """Build the User-Agent header: 'jobmatch/<version> (+<contact>)'."""
    cleaned_contact = contact.strip()
    if not cleaned_contact:
        raise ValueError("ingest.user_agent_contact must not be empty")
    resolved_version = get_package_version() if pkg_version is None else pkg_version.strip()
    return f"jobmatch/{resolved_version} (+{cleaned_contact})"


def parse_retry_after(header_value: str | None, *, now: datetime | None = None) -> float | None:
    """Parse an HTTP Retry-After header (seconds or HTTP-date) into non-negative delay seconds."""
    if header_value is None:
        return None
    cleaned = header_value.strip()
    if not cleaned:
        return None

    try:
        seconds = float(cleaned)
    except ValueError:
        pass
    else:
        if not math.isfinite(seconds):
            return None
        return max(0.0, seconds)

    try:
        retry_dt = parsedate_to_datetime(cleaned)
    except (TypeError, ValueError):
        return None

    if retry_dt.tzinfo is None or retry_dt.utcoffset() is None:
        retry_dt = retry_dt.replace(tzinfo=UTC)
    ref_now = datetime.now(UTC) if now is None else now.astimezone(UTC)
    return max(0.0, (retry_dt.astimezone(UTC) - ref_now).total_seconds())


def _default_jitter(delay: float) -> float:
    """Return bounded non-negative jitter in [0, 0.25 * delay]."""
    if delay <= 0.0:
        return 0.0
    return delay * 0.25 * (secrets.randbelow(1000) / 1000.0)


def _extract_host(url: str) -> str:
    parts = urlsplit(url)
    host = parts.netloc.strip().lower()
    if not host:
        raise ValueError(f"URL is missing a host: {url!r}")
    return host


def _is_retryable_status(status_code: int) -> bool:
    return status_code == 429 or 500 <= status_code < 600


class PoliteHttpClient:
    """Run-scoped HTTP client enforcing per-host pacing, retries with backoff, and single board fetch."""

    def __init__(
        self,
        ingest_config: IngestConfig | None = None,
        *,
        timeout_seconds: float | httpx.Timeout = DEFAULT_TIMEOUT_SECONDS,
        max_retries: int = 3,
        base_backoff_seconds: float = 1.0,
        max_backoff_seconds: float = 30.0,
        jitter_fn: Callable[[float], float] | None = None,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
        wall_clock: Callable[[], datetime] | None = None,
        client: httpx.Client | None = None,
    ) -> None:
        if max_retries < 0:
            raise ValueError("max_retries must be >= 0")
        if base_backoff_seconds < 0.0:
            raise ValueError("base_backoff_seconds must be >= 0")
        if max_backoff_seconds < 0.0:
            raise ValueError("max_backoff_seconds must be >= 0")

        resolved_config = load_limits().ingest if ingest_config is None else ingest_config
        self._ingest_config = resolved_config
        self._min_interval = resolved_config.seconds_between_requests
        self._user_agent = build_user_agent(resolved_config.user_agent_contact)
        self._timeout: float | httpx.Timeout = timeout_seconds
        self._max_retries = max_retries
        self._base_backoff = base_backoff_seconds
        self._max_backoff = max_backoff_seconds
        self._jitter_fn = _default_jitter if jitter_fn is None else jitter_fn
        self._clock = clock
        self._sleep = sleep
        self._wall_clock: Callable[[], datetime] = (lambda: datetime.now(UTC)) if wall_clock is None else wall_clock

        self._owns_client = client is None
        self._client = httpx.Client(timeout=timeout_seconds, follow_redirects=True) if client is None else client
        self._last_request_by_host: dict[str, float] = {}
        self._fetched_boards: set[str] = set()

    @property
    def user_agent(self) -> str:
        """Return the configured User-Agent string."""
        return self._user_agent

    @property
    def min_interval_seconds(self) -> float:
        """Return the minimum interval enforced between requests to the same host."""
        return self._min_interval

    def oldest_allowed_posting(self) -> datetime | None:
        """Oldest posting date worth fetching, for sources that can filter by date; None when there is no limit."""
        days = self._ingest_config.max_posting_age_days
        return None if days is None else self._wall_clock() - timedelta(days=days)

    @property
    def fetched_boards(self) -> frozenset[str]:
        """Return the set of board keys claimed in this run."""
        return frozenset(self._fetched_boards)

    def close(self) -> None:
        """Close the underlying httpx.Client if owned by this instance."""
        if self._owns_client:
            self._client.close()

    def __enter__(self) -> PoliteHttpClient:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.close()

    def is_board_fetched(self, board_key: str) -> bool:
        """Return True if the given board key has already been claimed in this run."""
        return board_key.strip().lower() in self._fetched_boards

    def claim_board(self, board_key: str) -> None:
        """Mark a board as fetched in this run, raising DuplicateBoardFetchError on repeat."""
        normalized = board_key.strip().lower()
        if not normalized:
            raise ValueError("board_key must not be empty")
        if normalized in self._fetched_boards:
            raise DuplicateBoardFetchError(f"Board '{normalized}' has already been fetched in this run")
        self._fetched_boards.add(normalized)

    def _wait_for_host(self, host: str) -> None:
        last_ts = self._last_request_by_host.get(host)
        if last_ts is None or self._min_interval <= 0.0:
            return
        elapsed = self._clock() - last_ts
        if elapsed < self._min_interval:
            self._sleep(self._min_interval - elapsed)

    def _compute_retry_delay(self, attempt: int, response: httpx.Response | None) -> float:
        exp_delay = min(self._max_backoff, self._base_backoff * (2.0**attempt))
        jitter = max(0.0, self._jitter_fn(exp_delay))
        backoff_delay = min(self._max_backoff, exp_delay + jitter)

        if response is not None:
            retry_after = parse_retry_after(
                response.headers.get("retry-after"),
                now=self._wall_clock(),
            )
            if retry_after is not None:
                return max(backoff_delay, retry_after)
        return backoff_delay

    def get(
        self,
        url: str,
        *,
        params: Mapping[str, str | int | float] | None = None,
        timeout: float | httpx.Timeout | None = None,
        headers: Mapping[str, str] | None = None,
    ) -> httpx.Response:
        """Perform a polite GET request with per-host rate limiting and retries."""
        host = _extract_host(url)
        request_headers: dict[str, str] = {"User-Agent": self._user_agent}
        if headers:
            request_headers.update(headers)
        effective_timeout = self._timeout if timeout is None else timeout

        for attempt in range(self._max_retries + 1):
            self._wait_for_host(host)
            try:
                response = self._client.get(
                    url,
                    params=params,
                    headers=request_headers,
                    timeout=effective_timeout,
                )
            except httpx.TransportError as exc:
                self._last_request_by_host[host] = self._clock()
                if attempt >= self._max_retries:
                    log_event(
                        "ingest.http.transport_error",
                        level=logging.WARNING,
                        host=host,
                        attempt=attempt + 1,
                        error_type=type(exc).__name__,
                    )
                    raise HttpFetchError(f"HTTP request to {host} failed ({type(exc).__name__})") from exc
                delay = self._compute_retry_delay(attempt, None)
                log_event(
                    "ingest.http.retry",
                    level=logging.INFO,
                    host=host,
                    attempt=attempt + 1,
                    delay_seconds=round(delay, 3),
                    reason=type(exc).__name__,
                )
                self._sleep(delay)
                continue

            self._last_request_by_host[host] = self._clock()

            if response.status_code < 400:
                return response

            if not _is_retryable_status(response.status_code):
                log_event(
                    "ingest.http.client_error",
                    level=logging.WARNING,
                    host=host,
                    status_code=response.status_code,
                )
                raise HttpStatusError(response.status_code, url)

            if attempt >= self._max_retries:
                log_event(
                    "ingest.http.retries_exhausted",
                    level=logging.WARNING,
                    host=host,
                    status_code=response.status_code,
                    attempts=attempt + 1,
                )
                raise HttpStatusError(response.status_code, url)

            delay = self._compute_retry_delay(attempt, response)
            log_event(
                "ingest.http.retry",
                level=logging.INFO,
                host=host,
                status_code=response.status_code,
                attempt=attempt + 1,
                delay_seconds=round(delay, 3),
            )
            self._sleep(delay)

        raise HttpFetchError(f"Unexpected retry exit for {host}")

    def get_json(
        self,
        url: str,
        *,
        params: Mapping[str, str | int | float] | None = None,
        timeout: float | httpx.Timeout | None = None,
        headers: Mapping[str, str] | None = None,
    ) -> object:
        """Perform a polite GET request and decode its JSON body."""
        response = self.get(url, params=params, timeout=timeout, headers=headers)
        try:
            payload: object = response.json()
        except ValueError as exc:
            host = _extract_host(url)
            raise HttpFetchError(f"Invalid JSON payload from {host}") from exc
        return payload
