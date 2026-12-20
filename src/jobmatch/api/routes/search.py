"""Hybrid job search endpoint (POST /v1/search)."""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Annotated
from uuid import UUID

import numpy as np
from fastapi import APIRouter, Depends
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


def _resolve_search_encoder(runtime: AppRuntime) -> TextEncoder:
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


def _resolve_search_reranker(runtime: AppRuntime) -> Reranker:
    try:
        return runtime.resolve_reranker()
    except (ModelFilesMissingError, ModelIntegrityError, OSError, RuntimeError, ValueError) as exc:
        # Remember the failure: retrying would hash and load the model on every request.
        log_event("search.rerank.unavailable", error_type=type(exc).__name__)
        unavailable = _UnavailableReranker()
        runtime.reranker = unavailable
        return unavailable


def execute_user_search(
    *,
    body: SearchRequest,
    user_id: UUID,
    runtime: AppRuntime,
    pool: ConnectionPool[Connection[TupleRow]],
) -> SearchApiResponse:
    """Execute hybrid search for `user_id`, log metadata to search_logs, and return ranked results."""
    encoder = _resolve_search_encoder(runtime)
    reranker = _resolve_search_reranker(runtime)
    service = SearchService(
        encoder=encoder,
        reranker=reranker,
        retrieval_config=runtime.config.limits.retrieval,
        embedding_config=runtime.config.limits.embedding,
        rerank_config=runtime.config.limits.rerank,
    )

    with pool.connection() as conn, conn.transaction():
        profile: Profile | None = None
        if body.use_profile:
            profile_row = conn.execute(
                get_query("get_user_profile", "api.sql"),
                {"user_id": user_id},
            ).fetchone()
            if profile_row is not None and profile_row[0] is not None:
                profile = Profile.model_validate(profile_row[0])

        profile_text = profile_to_query(profile).strip() if profile is not None else ""
        if body.query is None and not profile_text:
            raise ApiError(
                status_code=422,
                code="empty_query",
                message="Provide a non-empty query or a saved profile.",
            )

        search_response = service.search(
            conn,
            query=body.query,
            profile=profile,
            filters=body.filters,
            k=body.k,
            debug=body.debug,
        )

        filters_payload = body.filters.model_dump(mode="json", exclude_none=True)
        log_row = conn.execute(
            get_query("insert_search_log", "api.sql"),
            {
                "user_id": user_id,
                "surface": "search",
                "query_text": body.query,
                "filters": json.dumps(filters_payload, separators=(",", ":")),
                "system_version": SEARCH_SYSTEM_VERSION,
                "result_ids": [item.posting_id for item in search_response.results],
                "stage_ms": json.dumps(search_response.stage_ms, separators=(",", ":")),
                "degraded": search_response.degraded,
            },
        ).fetchone()
        if log_row is None:
            raise RuntimeError("insert_search_log returned no id")
        search_id = log_row[0] if isinstance(log_row[0], UUID) else UUID(str(log_row[0]))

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
