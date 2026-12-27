"""Web pages for the profile, resume draft, account export and deletion, and /privacy.

Every profile value travels in a POST body. No GET route reads profile or resume values from the URL. The resume
is parsed in memory to pre-fill the form, the user reviews the draft, and nothing is saved until they press Save.
"""

from __future__ import annotations

import json
from typing import Annotated

from fastapi import APIRouter, Depends, Form, Request, Response, status
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import HTMLResponse, RedirectResponse

from jobmatch.api.auth import SESSION_COOKIE_NAME, AuthenticatedUser, try_authenticated_user
from jobmatch.api.errors import ApiError
from jobmatch.api.routes.profile import draft_from_request, load_profile, save_profile
from jobmatch.api.routes.web import _base_context, templates
from jobmatch.api.runtime import AppRuntime, get_runtime
from jobmatch.api.web.profile_view import ProfileFormState, parse_profile_form, profile_to_form_state
from jobmatch.api.web.view import SENIORITY_OPTIONS
from jobmatch.logging import log_event
from jobmatch.privacy.accounts import delete_user, export_user
from jobmatch.profile.resume_parse import ResumeError

router = APIRouter(tags=["web"], include_in_schema=False)

DELETE_CONFIRM_WORD = "delete"


def _render_profile(
    request: Request,
    runtime: AppRuntime,
    *,
    form_state: ProfileFormState,
    errors: list[str] | None = None,
    notice: str | None = None,
    draft_filled: list[str] | None = None,
    resume_error: str | None = None,
    account_error: str | None = None,
    status_code: int = status.HTTP_200_OK,
) -> HTMLResponse:
    return templates.TemplateResponse(
        request,
        "profile.html",
        context={
            **_base_context(runtime, signed_in=True),
            "form_state": form_state,
            "seniority_options": SENIORITY_OPTIONS,
            "errors": errors or [],
            "notice": notice,
            "draft_filled": draft_filled,
            "resume_error": resume_error,
            "account_error": account_error,
            "max_resume_mb": runtime.config.limits.profile.resume_max_bytes // 1_000_000,
            "delete_confirm_word": DELETE_CONFIRM_WORD,
            "inactive_days": runtime.config.limits.accounts.inactive_purge_days,
        },
        status_code=status_code,
        headers={"Cache-Control": "no-store"},
    )


def _signed_in_user(
    request: Request, response: Response, runtime: AppRuntime, *, rate_limit: bool
) -> AuthenticatedUser | None:
    return try_authenticated_user(request, response, runtime, enforce_rate_limit=rate_limit)


def _to_signin() -> RedirectResponse:
    return RedirectResponse(url="/signin", status_code=status.HTTP_303_SEE_OTHER)


@router.get("/profile", response_model=None)
def profile_page(
    request: Request, response: Response, runtime: Annotated[AppRuntime, Depends(get_runtime)]
) -> Response:
    user = _signed_in_user(request, response, runtime, rate_limit=False)
    if user is None or runtime.pool is None:
        return _to_signin()
    with runtime.pool.connection() as conn:
        profile, _ = load_profile(conn, user.user_id)
    return _render_profile(request, runtime, form_state=profile_to_form_state(profile))


@router.post("/profile", response_model=None)
def profile_submit(
    request: Request,
    response: Response,
    runtime: Annotated[AppRuntime, Depends(get_runtime)],
    skills: Annotated[str, Form()] = "",
    years_experience: Annotated[str, Form()] = "",
    seniority: Annotated[list[str] | None, Form()] = None,
    countries: Annotated[str, Form()] = "",
    cities: Annotated[str, Form()] = "",
    remote_ok: Annotated[str | None, Form()] = None,
    min_salary_inr: Annotated[str, Form()] = "",
    target_role: Annotated[str, Form()] = "",
    apply_from: Annotated[str, Form()] = "",
) -> Response:
    try:
        user = _signed_in_user(request, response, runtime, rate_limit=True)
    except ApiError as exc:
        return _render_profile(request, runtime, form_state=ProfileFormState(), errors=[exc.message], status_code=429)
    if user is None or runtime.pool is None:
        return _to_signin()
    profile, state, errors = parse_profile_form(
        skills=skills,
        years_experience=years_experience,
        seniority=seniority or [],
        countries=countries,
        cities=cities,
        remote_ok=remote_ok is not None,
        min_salary_inr=min_salary_inr,
        target_role=target_role,
        apply_from=apply_from,
    )
    if profile is None:
        return _render_profile(
            request, runtime, form_state=state, errors=errors, status_code=status.HTTP_422_UNPROCESSABLE_CONTENT
        )
    with runtime.pool.connection() as conn, conn.transaction():
        saved, _ = save_profile(conn, user.user_id, profile, now=runtime.clock())
    return _render_profile(request, runtime, form_state=profile_to_form_state(saved), notice="Profile saved.")


@router.post("/profile/resume", response_model=None)
async def profile_resume_submit(
    request: Request, response: Response, runtime: Annotated[AppRuntime, Depends(get_runtime)]
) -> Response:
    """Pre-fill the form from a resume. Nothing is saved; the user reviews the draft and presses Save."""
    try:
        user = await run_in_threadpool(_signed_in_user, request, response, runtime, rate_limit=True)
    except ApiError as exc:
        return _render_profile(
            request, runtime, form_state=ProfileFormState(), resume_error=exc.message, status_code=429
        )
    if user is None or runtime.pool is None:
        return _to_signin()
    try:
        draft = await draft_from_request(request, runtime.config.limits.profile)
    except ResumeError as exc:
        log_event("profile.resume.refused", code=exc.code)
        with runtime.pool.connection() as conn:
            profile, _ = load_profile(conn, user.user_id)
        return _render_profile(
            request,
            runtime,
            form_state=profile_to_form_state(profile),
            resume_error=exc.message,
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
        )
    log_event("profile.resume.drafted", filled=",".join(draft.filled), pages=draft.pages_read)
    return _render_profile(request, runtime, form_state=profile_to_form_state(draft.profile), draft_filled=draft.filled)


@router.post("/account/export", response_model=None)
def account_export(
    request: Request, response: Response, runtime: Annotated[AppRuntime, Depends(get_runtime)]
) -> Response:
    user = _signed_in_user(request, response, runtime, rate_limit=True)
    if user is None or runtime.pool is None:
        return _to_signin()
    with runtime.pool.connection() as conn:
        data = export_user(conn, user.user_id)
    return Response(
        content=json.dumps(data, ensure_ascii=False, indent=2, default=str),
        media_type="application/json",
        headers={"Content-Disposition": 'attachment; filename="jobmatch-export.json"', "Cache-Control": "no-store"},
    )


@router.post("/account/delete", response_model=None)
def account_delete(
    request: Request,
    response: Response,
    runtime: Annotated[AppRuntime, Depends(get_runtime)],
    confirm: Annotated[str, Form()] = "",
) -> Response:
    user = _signed_in_user(request, response, runtime, rate_limit=True)
    if user is None or runtime.pool is None:
        return _to_signin()
    if confirm.strip().casefold() != DELETE_CONFIRM_WORD:
        with runtime.pool.connection() as conn:
            profile, _ = load_profile(conn, user.user_id)
        return _render_profile(
            request,
            runtime,
            form_state=profile_to_form_state(profile),
            account_error=f'Type "{DELETE_CONFIRM_WORD}" to confirm. Nothing was deleted.',
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
        )
    with runtime.pool.connection() as conn, conn.transaction():
        delete_user(conn, user.user_id)
    runtime.daily_turn_counter.forget(user.user_id)
    page = templates.TemplateResponse(
        request,
        "account_deleted.html",
        context=_base_context(runtime, signed_in=False),
        headers={"Cache-Control": "no-store"},
    )
    page.delete_cookie(SESSION_COOKIE_NAME, path="/")
    return page


@router.get("/privacy", response_class=HTMLResponse)
def privacy_page(
    request: Request, response: Response, runtime: Annotated[AppRuntime, Depends(get_runtime)]
) -> HTMLResponse:
    user = _signed_in_user(request, response, runtime, rate_limit=False)
    context = {
        **_base_context(runtime, signed_in=user is not None),
        "inactive_days": runtime.config.limits.accounts.inactive_purge_days,
    }
    return templates.TemplateResponse(request, "privacy.html", context=context)
