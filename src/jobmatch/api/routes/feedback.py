"""Feedback route (POST /v1/feedback) recording user interactions and updating profile shift."""

from __future__ import annotations

from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, status
from psycopg import Connection
from psycopg.rows import TupleRow
from psycopg_pool import ConnectionPool

from jobmatch.api.auth import AuthenticatedUser, require_authenticated_user
from jobmatch.api.errors import ApiError
from jobmatch.api.routes.search import resolve_search_encoder
from jobmatch.api.runtime import AppRuntime, get_pool, get_runtime
from jobmatch.api.schemas import FeedbackRequest, FeedbackResponse
from jobmatch.db.sql import get_query
from jobmatch.logging import log_event
from jobmatch.profile.feedback import record_feedback_event

router = APIRouter(prefix="/v1", tags=["feedback"])


def execute_user_feedback(
    *,
    body: FeedbackRequest,
    user_id: UUID,
    runtime: AppRuntime,
    pool: ConnectionPool[Connection[TupleRow]],
) -> FeedbackResponse:
    """Validate posting/search ownership, persist feedback_events row, and refresh adjusted_embedding."""
    encoder = resolve_search_encoder(runtime)
    limits = runtime.config.limits

    with pool.connection() as conn, conn.transaction():
        posting_row = conn.execute(
            get_query("posting_exists", "feedback.sql"),
            {"posting_id": body.posting_id},
        ).fetchone()
        if posting_row is None:
            raise ApiError(
                status_code=404,
                code="job_not_found",
                message=f"Job {body.posting_id} not found.",
            )

        if body.search_id is not None:
            search_row = conn.execute(
                get_query("user_search_exists", "feedback.sql"),
                {"search_id": body.search_id, "user_id": user_id},
            ).fetchone()
            if search_row is None:
                raise ApiError(
                    status_code=422,
                    code="invalid_search_id",
                    message="Search id was not found for this account.",
                )

        recorded = record_feedback_event(
            conn,
            user_id=user_id,
            posting_id=body.posting_id,
            kind=body.kind,
            search_id=body.search_id,
            rank=body.rank,
            encoder=encoder,
            embedding_config=limits.embedding,
            feedback_config=limits.feedback,
            created_at=runtime.clock(),
        )

    log_event(
        "api.feedback.recorded",
        kind=recorded.kind,
        has_search_id=recorded.search_id is not None,
        has_rank=recorded.rank is not None,
        embedding_updated=recorded.embedding_updated,
    )

    return FeedbackResponse(
        id=recorded.id,
        posting_id=recorded.posting_id,
        kind=recorded.kind,
        search_id=recorded.search_id,
        rank=recorded.rank,
        created_at=recorded.created_at,
        embedding_updated=recorded.embedding_updated,
    )


@router.post("/feedback", response_model=FeedbackResponse, status_code=status.HTTP_201_CREATED)
def post_feedback(
    body: FeedbackRequest,
    user: Annotated[AuthenticatedUser, Depends(require_authenticated_user)],
    runtime: Annotated[AppRuntime, Depends(get_runtime)],
    pool: Annotated[ConnectionPool[Connection[TupleRow]], Depends(get_pool)],
) -> FeedbackResponse:
    """Record a user feedback event (click, save, dismiss, apply, unsave) and update feedback shift."""
    return execute_user_feedback(
        body=body,
        user_id=user.user_id,
        runtime=runtime,
        pool=pool,
    )
