"""Profile routes: GET/PUT /v1/profile, POST /v1/profile/resume, DELETE /v1/me and GET /v1/me/export.

The resume route builds a draft in memory and stores nothing (CLAUDE.md rule 2): no table, log line, error report
or outbound request ever carries resume text, and its errors never echo it.
"""

from __future__ import annotations

import json
from datetime import datetime
from typing import Annotated, Any
from uuid import UUID

from fastapi import APIRouter, Depends, Request, Response, status
from fastapi.concurrency import run_in_threadpool
from psycopg import Connection
from psycopg.rows import TupleRow
from psycopg_pool import ConnectionPool

from jobmatch.api.auth import SESSION_COOKIE_NAME, AuthenticatedUser, require_authenticated_user
from jobmatch.api.errors import ApiError
from jobmatch.api.resume_upload import read_resume_form
from jobmatch.api.runtime import AppRuntime, get_pool, get_runtime
from jobmatch.api.schemas import ProfileResponse, ResumeDraftResponse
from jobmatch.config import ProfileConfig
from jobmatch.db.sql import get_query
from jobmatch.logging import log_event
from jobmatch.models.profile import Profile
from jobmatch.privacy.accounts import delete_user, export_user
from jobmatch.profile.resume_parse import (
    ResumeDraft,
    ResumeError,
    draft_profile_from_pdf,
    draft_profile_from_text,
)

router = APIRouter(prefix="/v1", tags=["profile"])

_RESUME_STATUS = {"resume_too_large": 413, "resume_bad_request": 400}


def load_profile(conn: Connection[TupleRow], user_id: UUID) -> tuple[Profile | None, datetime | None]:
    row = conn.execute(get_query("get_user_profile_with_time", "accounts.sql"), {"user_id": user_id}).fetchone()
    if row is None or row[0] is None:
        return None, None
    return Profile.model_validate(row[0]), row[1]


def save_profile(
    conn: Connection[TupleRow], user_id: UUID, profile: Profile, *, now: datetime | None = None
) -> tuple[Profile, datetime]:
    """Save the profile. Stored embeddings are cleared so a stale one is never used for the new profile."""
    row = conn.execute(
        get_query("upsert_user_profile", "accounts.sql"),
        {"user_id": user_id, "data": json.dumps(profile.model_dump(mode="json")), "now": now},
    ).fetchone()
    if row is None:
        raise RuntimeError("upsert_user_profile returned no row")
    log_event("profile.saved", skills=len(profile.skills))
    return Profile.model_validate(row[0]), row[1]


def resume_error_to_api(exc: ResumeError) -> ApiError:
    log_event("profile.resume.refused", code=exc.code)
    return ApiError(status_code=_RESUME_STATUS.get(exc.code, 422), code=exc.code, message=exc.message)


async def draft_from_request(request: Request, config: ProfileConfig) -> ResumeDraft:
    """Read `file` (PDF) or `text` from the form and build a draft. Raises ResumeError."""
    data, text, form = await read_resume_form(request, config)
    try:
        if data is not None:
            return await run_in_threadpool(draft_profile_from_pdf, data, config=config)
        return await run_in_threadpool(draft_profile_from_text, text or "", config=config)
    finally:
        await form.close()
        del data, text


@router.get("/profile", response_model=ProfileResponse)
def get_profile(
    user: Annotated[AuthenticatedUser, Depends(require_authenticated_user)],
    pool: Annotated[ConnectionPool[Connection[TupleRow]], Depends(get_pool)],
) -> ProfileResponse:
    with pool.connection() as conn:
        profile, updated_at = load_profile(conn, user.user_id)
    return ProfileResponse(profile=profile, updated_at=updated_at)


@router.put("/profile", response_model=ProfileResponse)
def put_profile(
    body: Profile,
    user: Annotated[AuthenticatedUser, Depends(require_authenticated_user)],
    runtime: Annotated[AppRuntime, Depends(get_runtime)],
    pool: Annotated[ConnectionPool[Connection[TupleRow]], Depends(get_pool)],
) -> ProfileResponse:
    with pool.connection() as conn, conn.transaction():
        profile, updated_at = save_profile(conn, user.user_id, body, now=runtime.clock())
    return ProfileResponse(profile=profile, updated_at=updated_at)


@router.post("/profile/resume", response_model=ResumeDraftResponse)
async def post_resume(
    request: Request,
    user: Annotated[AuthenticatedUser, Depends(require_authenticated_user)],
    runtime: Annotated[AppRuntime, Depends(get_runtime)],
) -> ResumeDraftResponse:
    """Return a draft profile from a PDF (`file`) or pasted text (`text`). Stores nothing."""
    del user
    try:
        draft = await draft_from_request(request, runtime.config.limits.profile)
    except ResumeError as exc:
        raise resume_error_to_api(exc) from None
    log_event("profile.resume.drafted", filled=",".join(draft.filled), pages=draft.pages_read)
    return ResumeDraftResponse(draft=draft.profile, filled=draft.filled, pages_read=draft.pages_read)


@router.delete("/me", status_code=status.HTTP_204_NO_CONTENT, response_class=Response)
def delete_me(
    user: Annotated[AuthenticatedUser, Depends(require_authenticated_user)],
    runtime: Annotated[AppRuntime, Depends(get_runtime)],
    pool: Annotated[ConnectionPool[Connection[TupleRow]], Depends(get_pool)],
) -> Response:
    """Delete the account and everything tied to it."""
    with pool.connection() as conn, conn.transaction():
        delete_user(conn, user.user_id)
    runtime.daily_turn_counter.forget(user.user_id)
    response = Response(status_code=status.HTTP_204_NO_CONTENT)
    response.delete_cookie(SESSION_COOKIE_NAME, path="/")
    return response


@router.get("/me/export")
def export_me(
    user: Annotated[AuthenticatedUser, Depends(require_authenticated_user)],
    pool: Annotated[ConnectionPool[Connection[TupleRow]], Depends(get_pool)],
) -> Response:
    """Everything stored for the account, as a JSON download."""
    with pool.connection() as conn:
        data: dict[str, Any] = export_user(conn, user.user_id)
    return Response(
        content=json.dumps(data, ensure_ascii=False, indent=2, default=str),
        media_type="application/json",
        headers={"Content-Disposition": 'attachment; filename="jobmatch-export.json"', "Cache-Control": "no-store"},
    )
