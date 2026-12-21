"""Agent JSON API endpoints: POST /v1/agent/opt-in, POST /v1/agent/chat, GET/DELETE /v1/memory."""

from __future__ import annotations

from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, Response, status
from psycopg import Connection
from psycopg.rows import TupleRow
from psycopg_pool import ConnectionPool

from jobmatch.agent.chat import ChatPolicyError, execute_chat_turn
from jobmatch.agent.memory import clear_user_memory, get_user_memory
from jobmatch.api.auth import AuthenticatedUser, require_authenticated_user
from jobmatch.api.errors import ApiError
from jobmatch.api.routes.search import resolve_search_encoder, resolve_search_reranker
from jobmatch.api.runtime import AppRuntime, get_pool, get_runtime
from jobmatch.api.web.view import AGENT_OPT_IN_TEXT
from jobmatch.db.sql import get_query
from jobmatch.logging import log_event
from jobmatch.models.agent import (
    AgentAnswer,
    AgentChatRequest,
    AgentOptInRequest,
    AgentOptInResponse,
    MemoryResponse,
)
from jobmatch.search.service import SearchService

router = APIRouter(prefix="/v1", tags=["agent"])


def build_agent_search_service(runtime: AppRuntime) -> SearchService:
    """Build SearchService for agent tools and resting fallback without requiring an LLM."""
    encoder = resolve_search_encoder(runtime)
    reranker = resolve_search_reranker(runtime)
    return SearchService(
        encoder=encoder,
        reranker=reranker,
        retrieval_config=runtime.config.limits.retrieval,
        embedding_config=runtime.config.limits.embedding,
        rerank_config=runtime.config.limits.rerank,
    )


def enable_agent_opt_in(
    pool: ConnectionPool[Connection[TupleRow]],
    *,
    user: AuthenticatedUser,
    not_in_eea_ch_uk: bool,
    is_adult: bool,
    accepted: bool = True,
) -> AgentOptInResponse:
    """Record the separate assistant opt-in (18+ and not in EEA/Switzerland/UK)."""
    if not user.is_adult or not is_adult:
        raise ApiError(
            status_code=422,
            code="age_requirement_not_met",
            message="You must confirm that you are 18 or older to enable the assistant.",
        )
    if not not_in_eea_ch_uk:
        raise ApiError(
            status_code=422,
            code="region_requirement_not_met",
            message="Confirm that you are not in the EEA, Switzerland, or the UK to enable the assistant.",
        )
    if not accepted:
        raise ApiError(
            status_code=422,
            code="consent_required",
            message="Accept the assistant notice above to enable chat.",
        )
    with pool.connection() as conn, conn.transaction():
        row = conn.execute(get_query("enable_user_agent", "agent.sql"), {"user_id": user.user_id}).fetchone()
    if row is None:
        raise ApiError(status_code=404, code="user_not_found", message="Account not found.")
    log_event("api.agent.opted_in", agent_enabled=bool(row[0]))
    return AgentOptInResponse(agent_enabled=bool(row[0]), notice=AGENT_OPT_IN_TEXT)


def run_user_chat_turn(
    *,
    user: AuthenticatedUser,
    conversation_id: UUID | None,
    message: str,
    runtime: AppRuntime,
    pool: ConnectionPool[Connection[TupleRow]],
) -> AgentAnswer:
    """Execute one chat turn for `user`, translating ChatPolicyError to ApiError."""
    search_service = build_agent_search_service(runtime)
    llm_client = runtime.resolve_llm_client()
    try:
        return execute_chat_turn(
            pool,
            user_id=user.user_id,
            agent_enabled=user.agent_enabled,
            is_adult=user.is_adult,
            conversation_id=conversation_id,
            message=message,
            search_service=search_service,
            llm_client=llm_client,
            limits=runtime.config.limits,
            now=runtime.clock(),
            turn_counter=runtime.daily_turn_counter,
        )
    except ChatPolicyError as exc:
        raise ApiError(
            status_code=exc.status_code,
            code=exc.code,
            message=exc.message,
            headers=exc.headers,
        ) from None


@router.post("/agent/opt-in", response_model=AgentOptInResponse)
def post_agent_opt_in(
    body: AgentOptInRequest,
    user: Annotated[AuthenticatedUser, Depends(require_authenticated_user)],
    pool: Annotated[ConnectionPool[Connection[TupleRow]], Depends(get_pool)],
) -> AgentOptInResponse:
    """Record separate opt-in for the Gemini free-tier assistant."""
    return enable_agent_opt_in(
        pool,
        user=user,
        not_in_eea_ch_uk=body.not_in_eea_ch_uk,
        is_adult=body.is_adult,
        accepted=body.accepted,
    )


@router.post("/agent/chat", response_model=AgentAnswer)
def post_agent_chat(
    body: AgentChatRequest,
    user: Annotated[AuthenticatedUser, Depends(require_authenticated_user)],
    runtime: Annotated[AppRuntime, Depends(get_runtime)],
    pool: Annotated[ConnectionPool[Connection[TupleRow]], Depends(get_pool)],
) -> AgentAnswer:
    """Send a message to the assistant and receive a validated AgentAnswer (or resting/templated fallback)."""
    return run_user_chat_turn(
        user=user,
        conversation_id=body.conversation_id,
        message=body.message,
        runtime=runtime,
        pool=pool,
    )


@router.get("/memory", response_model=MemoryResponse)
def get_memory(
    user: Annotated[AuthenticatedUser, Depends(require_authenticated_user)],
    runtime: Annotated[AppRuntime, Depends(get_runtime)],
    pool: Annotated[ConnectionPool[Connection[TupleRow]], Depends(get_pool)],
) -> MemoryResponse:
    """Return stored preference memory (with source message_id) and recent plain-text turns."""
    with pool.connection() as conn:
        return get_user_memory(conn, user.user_id, config=runtime.config.limits.agent)


@router.delete("/memory", status_code=status.HTTP_204_NO_CONTENT, response_class=Response)
def delete_memory(
    user: Annotated[AuthenticatedUser, Depends(require_authenticated_user)],
    pool: Annotated[ConnectionPool[Connection[TupleRow]], Depends(get_pool)],
) -> Response:
    """Clear stored preference memory and conversation history for the caller."""
    with pool.connection() as conn, conn.transaction():
        clear_user_memory(conn, user.user_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)
