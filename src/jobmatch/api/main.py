"""FastAPI application factory and module entrypoint (`uvicorn jobmatch.api.main:app`)."""

from __future__ import annotations

import logging
import threading
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from datetime import datetime

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from psycopg import Connection
from psycopg.rows import TupleRow
from psycopg_pool import ConnectionPool

from jobmatch.api.errors import register_exception_handlers
from jobmatch.api.limits import DailyTurnCounter, InProcessRateLimiter, RequestIdMiddleware
from jobmatch.api.routes import (
    admin,
    agent,
    feedback,
    health,
    jobs,
    ops,
    profile,
    search,
    users,
    web,
    web_chat,
    web_profile,
)
from jobmatch.api.runtime import (
    AppRuntime,
    IngestRunner,
    default_encoder_factory,
    default_reranker_factory,
    utc_now,
)
from jobmatch.api.web.view import WEB_STATIC_DIR
from jobmatch.config import AppConfig, load_config
from jobmatch.db.pool import create_pool
from jobmatch.embed.onnx_encoder import TextEncoder
from jobmatch.llm.base import LLMClient
from jobmatch.logging import configure_logging, install_access_log_sanitizer
from jobmatch.queue.schedule import IngestTriggerResult, trigger_ingest
from jobmatch.search.rerank import Reranker


def _default_ingest_runner(config: AppConfig) -> IngestRunner:
    def _run(pool: ConnectionPool[Connection[TupleRow]]) -> IngestTriggerResult:
        return trigger_ingest(pool, ingest_config=config.limits.ingest)

    return _run


def create_app(
    *,
    config: AppConfig | None = None,
    pool: ConnectionPool[Connection[TupleRow]] | None = None,
    encoder: TextEncoder | None = None,
    encoder_factory: Callable[[], TextEncoder] | None = None,
    reranker: Reranker | None = None,
    reranker_factory: Callable[[], Reranker] | None = None,
    llm_client: LLMClient | None = None,
    llm_client_factory: Callable[[], LLMClient] | None = None,
    rate_limiter: InProcessRateLimiter | None = None,
    daily_turn_counter: DailyTurnCounter | None = None,
    ingest_runner: IngestRunner | None = None,
    clock: Callable[[], datetime] = utc_now,
    rate_limit_clock: Callable[[], float] | None = None,
) -> FastAPI:
    """Create and configure the jobmatch FastAPI application."""
    install_access_log_sanitizer()
    resolved_config = load_config() if config is None else config
    resolved_limiter = (
        rate_limiter
        if rate_limiter is not None
        else InProcessRateLimiter(
            max_requests=resolved_config.limits.api.rate_limit_requests,
            window_seconds=resolved_config.limits.api.rate_limit_window_seconds,
            clock=rate_limit_clock,
        )
    )
    resolved_encoder_factory = (
        encoder_factory if encoder_factory is not None else default_encoder_factory(resolved_config)
    )
    resolved_reranker_factory = (
        reranker_factory if reranker_factory is not None else default_reranker_factory(resolved_config)
    )
    resolved_ingest_runner = ingest_runner if ingest_runner is not None else _default_ingest_runner(resolved_config)
    resolved_turn_counter = daily_turn_counter if daily_turn_counter is not None else DailyTurnCounter()

    runtime = AppRuntime(
        config=resolved_config,
        rate_limiter=resolved_limiter,
        anonymous_rate_limiter=InProcessRateLimiter(
            max_requests=resolved_config.limits.api.anonymous_rate_limit_requests,
            window_seconds=resolved_config.limits.api.rate_limit_window_seconds,
            clock=rate_limit_clock,
        ),
        encoder_factory=resolved_encoder_factory,
        ingest_runner=resolved_ingest_runner,
        pool=pool,
        owns_pool=False,
        encoder=encoder,
        reranker=reranker,
        reranker_factory=resolved_reranker_factory,
        llm_client=llm_client,
        llm_client_factory=llm_client_factory,
        daily_turn_counter=resolved_turn_counter,
        clock=clock,
    )

    @asynccontextmanager
    async def lifespan(app_instance: FastAPI) -> AsyncIterator[None]:
        del app_instance
        jm_logger = logging.getLogger("jobmatch")
        if not jm_logger.handlers:
            configure_logging(runtime.config.settings.log_level)
        install_access_log_sanitizer()

        if runtime.pool is None and runtime.config.settings.database_url:
            runtime.pool = create_pool(
                runtime.config.settings.database_url,
                min_size=1,
                max_size=10,
            )
            runtime.owns_pool = True
            threading.Thread(target=search.warm_up_models, args=(runtime,), name="warm-up", daemon=True).start()

        try:
            yield
        finally:
            if runtime.owns_pool and runtime.pool is not None:
                runtime.pool.close(timeout=2.0)
                runtime.pool = None
                runtime.owns_pool = False

    application = FastAPI(
        title="Job Sieve API",
        version="0.1.0",
        lifespan=lifespan,
    )
    application.state.runtime = runtime

    application.add_middleware(RequestIdMiddleware, stats=runtime.request_stats)
    register_exception_handlers(application)

    application.mount("/static", StaticFiles(directory=str(WEB_STATIC_DIR)), name="static")

    application.include_router(health.router)
    application.include_router(users.router)
    application.include_router(profile.router)
    application.include_router(feedback.router)
    application.include_router(search.router)
    application.include_router(jobs.router)
    application.include_router(agent.router)
    application.include_router(admin.router)
    application.include_router(ops.router)
    application.include_router(web.router)
    application.include_router(web_profile.router)
    application.include_router(web_chat.router)
    return application


app = create_app()
