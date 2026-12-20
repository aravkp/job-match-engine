"""Shared API runtime state and FastAPI dependencies."""

from __future__ import annotations

import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Annotated

from fastapi import Depends, Request
from psycopg import Connection
from psycopg.rows import TupleRow
from psycopg_pool import ConnectionPool

from jobmatch.api.limits import InProcessRateLimiter
from jobmatch.config import AppConfig
from jobmatch.db.pool import DatabaseUnavailableError
from jobmatch.embed.onnx_encoder import OnnxEncoder, TextEncoder
from jobmatch.queue.schedule import IngestTriggerResult
from jobmatch.search.rerank import Reranker

IngestRunner = Callable[[ConnectionPool[Connection[TupleRow]]], IngestTriggerResult]


def utc_now() -> datetime:
    """Return the current timezone-aware UTC timestamp."""
    return datetime.now(UTC)


@dataclass
class AppRuntime:
    """Process-scoped dependencies wired into the FastAPI app."""

    config: AppConfig
    rate_limiter: InProcessRateLimiter
    encoder_factory: Callable[[], TextEncoder]
    ingest_runner: IngestRunner
    pool: ConnectionPool[Connection[TupleRow]] | None = None
    owns_pool: bool = False
    encoder: TextEncoder | None = None
    reranker: Reranker | None = None
    clock: Callable[[], datetime] = utc_now
    _encoder_lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)

    def resolve_encoder(self) -> TextEncoder:
        """Return the cached TextEncoder or construct it via encoder_factory."""
        if self.encoder is not None:
            return self.encoder
        with self._encoder_lock:
            if self.encoder is None:
                self.encoder = self.encoder_factory()
            return self.encoder


def default_encoder_factory(config: AppConfig) -> Callable[[], TextEncoder]:
    """Create a lazy factory loading OnnxEncoder from configured limits."""

    def _build() -> TextEncoder:
        return OnnxEncoder(config.limits.embedding)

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
