"""Hybrid job search and recommendations endpoints (POST /v1/search, GET /v1/recommendations)."""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Annotated
from uuid import UUID

import numpy as np
from fastapi import APIRouter, Depends, Query
from numpy.typing import NDArray
from psycopg import Connection
from psycopg.rows import TupleRow
from psycopg_pool import ConnectionPool

from jobmatch.api.auth import AuthenticatedUser, require_authenticated_user
from jobmatch.api.errors import ApiError
from jobmatch.api.runtime import AppRuntime, get_pool, get_runtime
from jobmatch.api.schemas import SearchApiResponse, SearchRequest
from jobmatch.config import EmbeddingConfig
from jobmatch.db.sql import get_query
from jobmatch.embed.fetch import ModelFilesMissingError, ModelIntegrityError
from jobmatch.embed.onnx_encoder import TextEncoder
from jobmatch.logging import log_event
from jobmatch.models.profile import Profile
from jobmatch.models.search import Filters, SearchResponse
from jobmatch.profile.feedback import resolve_profile_query_vector
from jobmatch.profile.to_query import profile_to_query
from jobmatch.search.rerank import (
    RERANK_UNAVAILABLE_FLAG,
    RerankCandidate,
    Reranker,
    RerankOutput,
)
from jobmatch.search.service import SearchService

router = APIRouter(prefix="/v1", tags=["search"])

SEARCH_SYSTEM_VERSION = "hybrid-rerank-v1"
RECOMMEND_SYSTEM_VERSION = "recommend-shift-v1"


class _UnavailableEncoder:
    """Encoder stub used when the embedding model fails to load so SearchService degrades cleanly."""

    def __init__(self, embedding_config: EmbeddingConfig) -> None:
        self._config = embedding_config

    @property
    def config(self) -> EmbeddingConfig:
        return self._config

    def encode_documents(self, texts: Sequence[str], *, batch_size: int = 32) -> NDArray[np.float32]:
        del texts, batch_size
        raise ModelFilesMissingError("Embedding model is unavailable")

    def encode_queries(self, queries: Sequence[str], *, batch_size: int = 32) -> NDArray[np.float32]:
        del queries, batch_size
        raise ModelFilesMissingError("Embedding model is unavailable")

    def encode_document(self, text: str) -> NDArray[np.float32]:
        del text
        raise ModelFilesMissingError("Embedding model is unavailable")

    def encode_query(self, query: str) -> NDArray[np.float32]:
        del query
        raise ModelFilesMissingError("Embedding model is unavailable")


def resolve_search_encoder(runtime: AppRuntime) -> TextEncoder:
    try:
        return runtime.resolve_encoder()
    except (ModelFilesMissingError, ModelIntegrityError, OSError, RuntimeError, ValueError):
        return _UnavailableEncoder(runtime.config.limits.embedding)


class _UnavailableReranker:
    """Reranker stub used when reranker model files are missing or invalid."""

    def rerank(
        self,
        query: str,
        candidates: Sequence[RerankCandidate],
        *,
        timeout_ms: int,
    ) -> tuple[list[RerankOutput], list[str]]:
        del query, timeout_ms
        return (
            [RerankOutput(posting_id=c.posting_id, score=None) for c in candidates],
            [RERANK_UNAVAILABLE_FLAG],
        )


def resolve_search_reranker(runtime: AppRuntime) -> Reranker:
    try:
        return runtime.resolve_reranker()
    except (ModelFilesMissingError, ModelIntegrityError, OSError, RuntimeError, ValueError) as exc:
        # Remember the failure: retrying would hash and load the model on every request.
        log_event("search.rerank.unavailable", error_type=type(exc).__name__)
        unavailable = _UnavailableReranker()
        runtime.reranker = unavailable
        return unavailable


def warm_up_models(runtime: AppRuntime) -> None:
    """Load both models and run them once, so the first search after a restart is not the slow one."""
    try:
        retrieval = runtime.config.limits.retrieval
        resolve_search_encoder(runtime).encode_query("warm up")
        filler = "warm up " * retrieval.rerank_doc_tokens
        candidates = [
            RerankCandidate(posting_id=i, rrf_score=0.0, rrf_rank=i, doc_text=filler)
            for i in range(1, retrieval.rerank_depth + 1)
        ]
        resolve_search_reranker(runtime).rerank("warm up", candidates, timeout_ms=60_000)
    except Exception as exc:  # a failed warm-up must never stop the service; searches report their own state
        log_event("api.warm_up.failed", error_type=type(exc).__name__)
        return
    log_event("api.warm_up.completed")


def _build_search_service(runtime: AppRuntime, encoder: TextEncoder) -> SearchService:
    reranker = resolve_search_reranker(runtime)
    return SearchService(
        encoder=encoder,
        reranker=reranker,
        retrieval_config=runtime.config.limits.retrieval,
        embedding_config=runtime.config.limits.embedding,
        rerank_config=runtime.config.limits.rerank,
    )


def _load_valid_profile(conn: Connection[TupleRow], user_id: UUID) -> tuple[Profile | None, str]:
    profile_row = conn.execute(
        get_query("get_user_profile", "api.sql"),
        {"user_id": user_id},
    ).fetchone()
    if profile_row is None or profile_row[0] is None:
        return None, ""
    profile = Profile.model_validate(profile_row[0])
    try:
        profile_text = profile_to_query(profile).strip()
    except ValueError:
        return profile, ""
    return profile, profile_text


def _insert_search_log(
    conn: Connection[TupleRow],
    *,
    user_id: UUID,
    surface: str,
    query_text: str | None,
    filters: Filters,
    system_version: str,
    result_ids: list[int],
    stage_ms: dict[str, float],
    degraded: list[str],
) -> UUID:
    filters_payload = filters.model_dump(mode="json", exclude_none=True)
    log_row = conn.execute(
        get_query("insert_search_log", "api.sql"),
        {
            "user_id": user_id,
            "surface": surface,
            "query_text": query_text,
            "filters": json.dumps(filters_payload, separators=(",", ":")),
            "system_version": system_version,
            "result_ids": result_ids,
            "stage_ms": json.dumps(stage_ms, separators=(",", ":")),
            "degraded": degraded,
        },
    ).fetchone()
    if log_row is None:
        raise RuntimeError("insert_search_log returned no id")
    return log_row[0] if isinstance(log_row[0], UUID) else UUID(str(log_row[0]))


def execute_user_search(
    *,
    body: SearchRequest,
    user_id: UUID,
    runtime: AppRuntime,
    pool: ConnectionPool[Connection[TupleRow]],
) -> SearchApiResponse:
    """Execute hybrid search for `user_id`, log metadata to search_logs, and return ranked results."""
    encoder = resolve_search_encoder(runtime)
    service = _build_search_service(runtime, encoder)

    with pool.connection() as conn, conn.transaction():
        profile: Profile | None = None
        profile_text = ""
        if body.use_profile:
            profile, profile_text = _load_valid_profile(conn, user_id)

        if body.query is None and not profile_text:
            raise ApiError(
                status_code=422,
                code="empty_query",
                message="Provide a non-empty query or a saved profile.",
            )

        query_vector: NDArray[np.float32] | None = None
        if body.query is None and profile is not None:
            query_vector, _ = resolve_profile_query_vector(
                conn,
                user_id=user_id,
                profile=profile,
                encoder=encoder,
                embedding_config=runtime.config.limits.embedding,
                feedback_config=runtime.config.limits.feedback,
            )

        search_response = service.search(
            conn,
            query=body.query,
            profile=profile,
            filters=body.filters,
            k=body.k,
            debug=body.debug,
            query_vector=query_vector,
        )

        search_id = _insert_search_log(
            conn,
            user_id=user_id,
            surface="search",
            query_text=body.query,
            filters=body.filters,
            system_version=SEARCH_SYSTEM_VERSION,
            result_ids=[item.posting_id for item in search_response.results],
            stage_ms=search_response.stage_ms,
            degraded=search_response.degraded,
        )

    log_event(
        "api.search.completed",
        k=body.k,
        use_profile=body.use_profile,
        has_query=body.query is not None,
        result_count=len(search_response.results),
        degraded_count=len(search_response.degraded),
        debug=body.debug,
    )

    return SearchApiResponse(
        search_id=search_id,
        results=search_response.results,
        degraded=search_response.degraded,
        stage_ms=search_response.stage_ms,
    )


def execute_anonymous_search(
    *,
    body: SearchRequest,
    runtime: AppRuntime,
    pool: ConnectionPool[Connection[TupleRow]],
) -> SearchResponse:
    """Search for a visitor without an account. Nothing is stored: no search log, profile or feedback."""
    if body.query is None:
        raise ApiError(status_code=422, code="empty_query", message="Provide a non-empty query.")
    service = _build_search_service(runtime, resolve_search_encoder(runtime))
    with pool.connection() as conn:
        search_response = service.search(
            conn,
            query=body.query,
            profile=None,
            filters=body.filters,
            k=body.k,
        )
    log_event(
        "api.search.anonymous.completed",
        k=body.k,
        result_count=len(search_response.results),
        degraded_count=len(search_response.degraded),
    )
    return search_response


def execute_user_recommendations(
    *,
    user_id: UUID,
    runtime: AppRuntime,
    pool: ConnectionPool[Connection[TupleRow]],
    k: int = 10,
    debug: bool = False,
) -> SearchApiResponse:
    """Rank active postings from the user's profile and feedback shift through SearchService (no LLM)."""
    encoder = resolve_search_encoder(runtime)
    service = _build_search_service(runtime, encoder)
    empty_filters = Filters()

    with pool.connection() as conn, conn.transaction():
        profile, profile_text = _load_valid_profile(conn, user_id)
        if profile is None or not profile_text:
            raise ApiError(
                status_code=422,
                code="profile_required",
                message="Save a profile first to get recommendations.",
            )

        query_vector, _ = resolve_profile_query_vector(
            conn,
            user_id=user_id,
            profile=profile,
            encoder=encoder,
            embedding_config=runtime.config.limits.embedding,
            feedback_config=runtime.config.limits.feedback,
        )

        search_response = service.search(
            conn,
            query=None,
            profile=profile,
            filters=empty_filters,
            k=k,
            debug=debug,
            query_vector=query_vector,
        )

        search_id = _insert_search_log(
            conn,
            user_id=user_id,
            surface="recommend",
            query_text=None,
            filters=empty_filters,
            system_version=RECOMMEND_SYSTEM_VERSION,
            result_ids=[item.posting_id for item in search_response.results],
            stage_ms=search_response.stage_ms,
            degraded=search_response.degraded,
        )

    log_event(
        "api.recommendations.completed",
        k=k,
        result_count=len(search_response.results),
        degraded_count=len(search_response.degraded),
        debug=debug,
    )

    return SearchApiResponse(
        search_id=search_id,
        results=search_response.results,
        degraded=search_response.degraded,
        stage_ms=search_response.stage_ms,
    )


@router.post("/search", response_model=SearchApiResponse)
def search_jobs(
    body: SearchRequest,
    user: Annotated[AuthenticatedUser, Depends(require_authenticated_user)],
    runtime: Annotated[AppRuntime, Depends(get_runtime)],
    pool: Annotated[ConnectionPool[Connection[TupleRow]], Depends(get_pool)],
) -> SearchApiResponse:
    """Execute hybrid search, log metadata to search_logs, and return ranked results."""
    return execute_user_search(
        body=body,
        user_id=user.user_id,
        runtime=runtime,
        pool=pool,
    )


@router.get("/recommendations", response_model=SearchApiResponse)
def get_recommendations(
    user: Annotated[AuthenticatedUser, Depends(require_authenticated_user)],
    runtime: Annotated[AppRuntime, Depends(get_runtime)],
    pool: Annotated[ConnectionPool[Connection[TupleRow]], Depends(get_pool)],
    k: Annotated[int, Query(ge=1, le=50)] = 10,
    debug: Annotated[bool, Query()] = False,
) -> SearchApiResponse:
    """Return profile-only recommendations ranked through SearchService with feedback shift (no LLM)."""
    return execute_user_recommendations(
        user_id=user.user_id,
        runtime=runtime,
        pool=pool,
        k=k,
        debug=debug,
    )
