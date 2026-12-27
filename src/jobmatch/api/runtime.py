"""Shared API runtime state and FastAPI dependencies."""

from __future__ import annotations

import secrets
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Annotated

from fastapi import Depends, Request
from psycopg import Connection
from psycopg.rows import TupleRow
from psycopg_pool import ConnectionPool

from jobmatch.api.limits import DailyTurnCounter, InProcessRateLimiter
from jobmatch.config import AppConfig
from jobmatch.db.pool import DatabaseUnavailableError
from jobmatch.embed.onnx_encoder import OnnxEncoder, TextEncoder
from jobmatch.ops.request_stats import RequestStats
from jobmatch.queue.schedule import IngestTriggerResult
from jobmatch.search.rerank import NoopReranker, OnnxReranker, Reranker

if TYPE_CHECKING:
    from jobmatch.llm.base import LLMClient

IngestRunner = Callable[[ConnectionPool[Connection[TupleRow]]], IngestTriggerResult]


_ONE_TIME_KEY_TTL = timedelta(minutes=5)
_ONE_TIME_KEY_MAX_ITEMS = 1000


def utc_now() -> datetime:
    """Return the current timezone-aware UTC timestamp."""
    return datetime.now(UTC)


@dataclass
class AppRuntime:
    """Process-scoped dependencies wired into the FastAPI app."""

    config: AppConfig
    rate_limiter: InProcessRateLimiter
    anonymous_rate_limiter: InProcessRateLimiter
    encoder_factory: Callable[[], TextEncoder]
    ingest_runner: IngestRunner
    pool: ConnectionPool[Connection[TupleRow]] | None = None
    owns_pool: bool = False
    encoder: TextEncoder | None = None
    reranker: Reranker | None = None
    reranker_factory: Callable[[], Reranker] | None = None
    llm_client: LLMClient | None = None
    llm_client_factory: Callable[[], LLMClient] | None = None
    daily_turn_counter: DailyTurnCounter = field(default_factory=DailyTurnCounter)
    request_stats: RequestStats = field(default_factory=RequestStats)
    clock: Callable[[], datetime] = utc_now
    # Random per process, so a visitor's rate-limit key cannot be turned back into a network address.
    anonymous_key_salt: bytes = field(default_factory=lambda: secrets.token_bytes(32), repr=False)
    _encoder_lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)
    _reranker_lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)
    _llm_lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)
    _one_time_lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)
    _one_time_keys: dict[str, tuple[str, datetime]] = field(default_factory=dict, init=False, repr=False)

    def resolve_encoder(self) -> TextEncoder:
        """Return the cached TextEncoder or construct it via encoder_factory."""
        if self.encoder is not None:
            return self.encoder
        with self._encoder_lock:
            if self.encoder is None:
                self.encoder = self.encoder_factory()
            return self.encoder

    def resolve_reranker(self) -> Reranker:
        """Return the cached Reranker or construct it via reranker_factory."""
        if self.reranker is not None:
            return self.reranker
        with self._reranker_lock:
            if self.reranker is None:
                if self.reranker_factory is None:
                    return NoopReranker()
                self.reranker = self.reranker_factory()
            return self.reranker

    def resolve_llm_client(self) -> LLMClient:
        """Return the cached LLMClient or construct GeminiLLMClient with the live pool."""
        if self.llm_client is not None:
            return self.llm_client
        with self._llm_lock:
            if self.llm_client is None:
                if self.llm_client_factory is not None:
                    self.llm_client = self.llm_client_factory()
                else:
                    from jobmatch.llm.gemini import build_llm_client

                    self.llm_client = build_llm_client(
                        limits=self.config.limits,
                        settings=self.config.settings,
                        db=self.pool,
                        clock=self.clock,
                    )
            return self.llm_client

    def issue_one_time_key(self, api_key: str) -> str:
        """Store a newly created API key under a single-use token so it can be shown once."""
        token = secrets.token_urlsafe(24)
        now = self.clock()
        expires_at = now + _ONE_TIME_KEY_TTL
        with self._one_time_lock:
            expired = [key for key, (_, exp) in self._one_time_keys.items() if exp <= now]
            for key in expired:
                del self._one_time_keys[key]
            while len(self._one_time_keys) >= _ONE_TIME_KEY_MAX_ITEMS:
                oldest_key = next(iter(self._one_time_keys))
                del self._one_time_keys[oldest_key]
            self._one_time_keys[token] = (api_key, expires_at)
        return token

    def consume_one_time_key(self, token: str | None) -> str | None:
        """Pop and return the API key for `token` at most once, or None if missing/expired."""
        if not token:
            return None
        now = self.clock()
        with self._one_time_lock:
            entry = self._one_time_keys.pop(token, None)
        if entry is None:
            return None
        api_key, expires_at = entry
        if expires_at <= now:
            return None
        return api_key


def default_encoder_factory(config: AppConfig) -> Callable[[], TextEncoder]:
    """Create a lazy factory loading OnnxEncoder from configured limits."""

    def _build() -> TextEncoder:
        return OnnxEncoder(config.limits.embedding)

    return _build


def default_reranker_factory(config: AppConfig) -> Callable[[], Reranker]:
    """Create a lazy factory loading OnnxReranker from configured limits."""

    def _build() -> Reranker:
        if config.limits.rerank is None:
            return NoopReranker()
        return OnnxReranker(config.limits.rerank, retrieval_config=config.limits.retrieval)

    return _build


def get_runtime(request: Request) -> AppRuntime:
    """FastAPI dependency returning the typed AppRuntime attached to app.state."""
    runtime = getattr(request.app.state, "runtime", None)
    if not isinstance(runtime, AppRuntime):
        raise RuntimeError("AppRuntime is not initialized on app.state.runtime")
    return runtime


def get_pool(
    runtime: Annotated[AppRuntime, Depends(get_runtime)],
) -> ConnectionPool[Connection[TupleRow]]:
    """FastAPI dependency returning the open Postgres pool or raising DatabaseUnavailableError."""
    if runtime.pool is None:
        raise DatabaseUnavailableError("DATABASE_URL is not configured")
    return runtime.pool
