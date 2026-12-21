"""Request-id ASGI middleware and config-driven in-process per-key rate limiter."""

from __future__ import annotations

import logging
import math
import re
import threading
import time
from collections import deque
from collections.abc import Callable, MutableMapping
from dataclasses import dataclass
from datetime import datetime
from uuid import UUID, uuid4

from starlette.types import ASGIApp, Message, Receive, Scope, Send

from jobmatch.logging import log_event, request_id_context
from jobmatch.ops.request_stats import RequestStats

_SAFE_REQUEST_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,64}$")
_MAX_TRACKED_KEYS = 10_000


@dataclass(frozen=True)
class RateLimitDecision:
    """Result of evaluating one rate-limited call for a key."""

    allowed: bool
    limit: int
    remaining: int
    retry_after_seconds: int


class InProcessRateLimiter:
    """Thread-safe sliding-window per-key rate limiter configured from config/limits.yaml."""

    def __init__(
        self,
        *,
        max_requests: int,
        window_seconds: float,
        clock: Callable[[], float] | None = None,
    ) -> None:
        if max_requests <= 0:
            raise ValueError("max_requests must be > 0")
        if window_seconds <= 0.0:
            raise ValueError("window_seconds must be > 0")
        self._max_requests = max_requests
        self._window_seconds = window_seconds
        self._clock = time.monotonic if clock is None else clock
        self._lock = threading.Lock()
        self._buckets: dict[str, deque[float]] = {}

    @property
    def max_requests(self) -> int:
        """Configured maximum requests allowed per key in each sliding window."""
        return self._max_requests

    @property
    def window_seconds(self) -> float:
        """Configured sliding window duration in seconds."""
        return self._window_seconds

    def _prune_stale_buckets(self, cutoff: float) -> None:
        stale_keys = [key for key, bucket in self._buckets.items() if not bucket or bucket[-1] <= cutoff]
        for key in stale_keys:
            del self._buckets[key]

    def check_and_record(self, key: str) -> RateLimitDecision:
        """Check whether `key` is within its quota and record this request if allowed."""
        if not key:
            raise ValueError("Rate limit key must not be empty")
        now = self._clock()
        cutoff = now - self._window_seconds

        with self._lock:
            if len(self._buckets) >= _MAX_TRACKED_KEYS and key not in self._buckets:
                self._prune_stale_buckets(cutoff)

            bucket = self._buckets.get(key)
            if bucket is None:
                bucket = deque()
                self._buckets[key] = bucket

            while bucket and bucket[0] <= cutoff:
                bucket.popleft()

            if len(bucket) >= self._max_requests:
                oldest = bucket[0]
                retry_after = max(1, math.ceil((oldest + self._window_seconds) - now))
                return RateLimitDecision(
                    allowed=False,
                    limit=self._max_requests,
                    remaining=0,
                    retry_after_seconds=retry_after,
                )

            bucket.append(now)
            remaining = max(0, self._max_requests - len(bucket))
            return RateLimitDecision(
                allowed=True,
                limit=self._max_requests,
                remaining=remaining,
                retry_after_seconds=0,
            )


class DailyTurnCounter:
    """Thread-safe per-user daily turn counter that survives privacy memory deletion."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._counts: dict[UUID, tuple[datetime, int]] = {}

    def _prune_stale(self, current_day_start: datetime) -> None:
        stale_users = [uid for uid, (day_start, _) in self._counts.items() if day_start < current_day_start]
        for uid in stale_users:
            del self._counts[uid]

    def try_consume(
        self,
        user_id: UUID,
        *,
        day_start: datetime,
        db_count: int,
        limit: int,
    ) -> bool:
        """Reserve one turn for `user_id` on `day_start` if `max(tracked, db_count) < limit`."""
        with self._lock:
            if len(self._counts) >= _MAX_TRACKED_KEYS and user_id not in self._counts:
                self._prune_stale(day_start)
            entry = self._counts.get(user_id)
            tracked = entry[1] if entry is not None and entry[0] == day_start else 0
            effective = max(tracked, db_count)
            if effective >= limit:
                self._counts[user_id] = (day_start, effective)
                return False
            self._counts[user_id] = (day_start, effective + 1)
            return True

    def rollback(self, user_id: UUID, *, day_start: datetime) -> None:
        """Release one reserved turn when the DB transaction fails before committing."""
        with self._lock:
            entry = self._counts.get(user_id)
            if entry is not None and entry[0] == day_start and entry[1] > 0:
                self._counts[user_id] = (day_start, entry[1] - 1)

    def forget(self, user_id: UUID) -> None:
        """Remove tracked turn state when an account is erased (never on memory-only clear)."""
        with self._lock:
            self._counts.pop(user_id, None)


def _extract_incoming_request_id(scope: Scope) -> str:
    raw_headers = scope.get("headers") or []
    for raw_name, raw_value in raw_headers:
        if isinstance(raw_name, bytes) and isinstance(raw_value, bytes) and raw_name.lower() == b"x-request-id":
            candidate = raw_value.decode("latin-1").strip()
            if _SAFE_REQUEST_ID_RE.match(candidate):
                return str(candidate)
            break
    return uuid4().hex


class RequestIdMiddleware:
    """Bind a per-request ID, add X-Request-ID response header, and emit safe JSON request logs."""

    def __init__(self, app: ASGIApp, stats: RequestStats | None = None) -> None:
        self.app = app
        self.stats = stats

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        req_id = _extract_incoming_request_id(scope)
        state = scope.get("state")
        if not isinstance(state, dict):
            state = {}
            scope["state"] = state
        state["request_id"] = req_id

        method = str(scope.get("method", "UNKNOWN"))
        # Log path only, never query_string or body, so free-text queries/filters stay out of logs.
        path = str(scope.get("path", ""))
        started = time.perf_counter()
        status_code = 500

        async def send_wrapper(message: Message) -> None:
            nonlocal status_code
            if message["type"] == "http.response.start":
                raw_status = message.get("status")
                if isinstance(raw_status, int):
                    status_code = raw_status
                headers: list[tuple[bytes, bytes]] = list(message.get("headers") or [])
                has_req_id = any(name.lower() == b"x-request-id" for name, _ in headers)
                if not has_req_id:
                    headers.append((b"x-request-id", req_id.encode("ascii")))
                mutable_msg: MutableMapping[str, object] = message
                mutable_msg["headers"] = headers
            await send(message)

        response_started = False

        async def tracking_send(message: Message) -> None:
            nonlocal response_started
            if message["type"] == "http.response.start":
                response_started = True
            await send_wrapper(message)

        with request_id_context(req_id):
            try:
                await self.app(scope, receive, tracking_send)
            except Exception as exc:
                # Starlette re-raises after its 500 handler so the server can print the traceback, and an
                # exception message can hold user input (a form value, a query). Answer here and log only the type.
                log_event("api.unhandled_error", level=logging.ERROR, error_type=type(exc).__name__)
                if not response_started:
                    from jobmatch.api.errors import make_error_response

                    response = make_error_response(
                        status_code=500,
                        code="internal_error",
                        message="An unexpected error occurred.",
                        request_id=req_id,
                    )
                    await response(scope, receive, send_wrapper)
            finally:
                if self.stats is not None:
                    self.stats.record(status_code)
                duration_ms = round((time.perf_counter() - started) * 1000.0, 3)
                log_event(
                    "api.request",
                    method=method,
                    path=path,
                    status_code=status_code,
                    duration_ms=duration_ms,
                )
