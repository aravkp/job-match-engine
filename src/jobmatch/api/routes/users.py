"""User account sign-up route (POST /v1/users)."""

from __future__ import annotations

from datetime import datetime
from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, Request, Response, status
from psycopg import Connection
from psycopg.rows import TupleRow
from psycopg_pool import ConnectionPool

from jobmatch.api.auth import generate_api_key, hash_api_key, set_auth_cookie
from jobmatch.api.errors import ApiError
from jobmatch.api.runtime import AppRuntime, get_pool, get_runtime
from jobmatch.api.schemas import CreateUserRequest, CreateUserResponse
from jobmatch.db.sql import get_query
from jobmatch.logging import log_event

router = APIRouter(prefix="/v1", tags=["users"])


def create_account(
    pool: ConnectionPool[Connection[TupleRow]],
    *,
    consent_version: str,
    consent_at: datetime,
) -> CreateUserResponse:
    """Insert a new pseudonymous user row and return its one-time API key."""
    api_key = generate_api_key()
    key_hash = hash_api_key(api_key)

    with pool.connection() as conn, conn.transaction():
        row = conn.execute(
            get_query("create_user", "api.sql"),
            {
                "key_hash": key_hash,
                "consent_version": consent_version,
                "consent_at": consent_at,
                "is_adult": True,
            },
        ).fetchone()
    if row is None:
        raise RuntimeError("create_user query returned no row")

    user_id = row[0] if isinstance(row[0], UUID) else UUID(str(row[0]))
    stored_consent_version = str(row[1])
    stored_consent_at = row[2]
    if not isinstance(stored_consent_at, datetime):
        raise TypeError(f"Expected datetime for consent_at, got {type(stored_consent_at).__name__}")
    is_adult = bool(row[3])
    agent_enabled = bool(row[4])

    log_event("api.user.created", is_adult=is_adult, agent_enabled=agent_enabled)

    return CreateUserResponse(
        user_id=user_id,
        api_key=api_key,
        consent_version=stored_consent_version,
        consent_at=stored_consent_at,
        is_adult=is_adult,
        agent_enabled=agent_enabled,
    )


@router.post("/users", response_model=CreateUserResponse, status_code=status.HTTP_201_CREATED)
def create_user(
    body: CreateUserRequest,
    request: Request,
    response: Response,
    runtime: Annotated[AppRuntime, Depends(get_runtime)],
    pool: Annotated[ConnectionPool[Connection[TupleRow]], Depends(get_pool)],
) -> CreateUserResponse:
    """Create a pseudonymous account, return its API key once, and set an HttpOnly cookie."""
    if not body.is_adult:
        raise ApiError(
            status_code=422,
            code="age_requirement_not_met",
            message="You must confirm that you are 18 or older to sign up.",
        )

    created = create_account(
        pool,
        consent_version=body.consent_version,
        consent_at=runtime.clock(),
    )
    set_auth_cookie(response, request, created.api_key)
    return created
