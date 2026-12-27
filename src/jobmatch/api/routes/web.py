"""Server-rendered Jinja + HTMX web pages (/, /signup, /signup/key, /signin, /signout, /jobs/{id})."""

from __future__ import annotations

from typing import Annotated
from uuid import UUID

import psycopg
from fastapi import APIRouter, Depends, Form, Request, Response, status
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.templating import Jinja2Templates
from psycopg_pool import PoolTimeout
from starlette.datastructures import FormData

from jobmatch.api.auth import (
    SESSION_COOKIE_NAME,
    authenticate_key_token,
    set_auth_cookie,
    should_use_secure_cookie,
    try_authenticated_user,
)
from jobmatch.api.errors import ApiError
from jobmatch.api.routes.feedback import execute_user_feedback
from jobmatch.api.routes.jobs import fetch_job_detail
from jobmatch.api.routes.search import execute_user_recommendations, execute_user_search
from jobmatch.api.routes.users import create_account
from jobmatch.api.runtime import AppRuntime, get_pool, get_runtime
from jobmatch.api.schemas import FeedbackRequest
from jobmatch.api.web.view import (
    K_OPTIONS,
    REMOTE_TYPE_OPTIONS,
    SENIORITY_OPTIONS,
    SIGNUP_NO_RECOVERY_TEXT,
    SIGNUP_PRIVACY_TEXT,
    WEB_CONSENT_VERSION,
    WEB_TEMPLATES_DIR,
    SearchFormState,
    parse_search_form,
    to_job_card_view,
    to_job_page_view,
)
from jobmatch.db.pool import DatabaseUnavailableError
from jobmatch.ingest.maintenance import database_has_synthetic_data
from jobmatch.profile.feedback import FeedbackKind, get_user_feedback_states

router = APIRouter(tags=["web"], include_in_schema=False)


async def _read_form(request: Request) -> FormData:
    """Read the form body on the event loop, so handlers that block can be plain `def` and run in a thread."""
    return await request.form()


SIGNUP_ONCE_COOKIE_NAME = "jm_signup_once"
templates = Jinja2Templates(directory=str(WEB_TEMPLATES_DIR))


def _is_truthy_form_flag(value: str | None) -> bool:
    if value is None:
        return False
    return value.strip().lower() in {"true", "1", "on", "yes"}


def _form_str(form: FormData, key: str) -> str:
    raw = form.get(key)
    return raw if isinstance(raw, str) else ""


def _form_str_opt(form: FormData, key: str) -> str | None:
    raw = form.get(key)
    return raw if isinstance(raw, str) else None


def _form_str_list(form: FormData, key: str) -> list[str]:
    return [item for item in form.getlist(key) if isinstance(item, str)]


def _has_synthetic_data(runtime: AppRuntime) -> bool:
    if runtime.pool is None:
        return False
    try:
        with runtime.pool.connection() as conn:
            return database_has_synthetic_data(conn)
    except (DatabaseUnavailableError, PoolTimeout, psycopg.Error, OSError):
        return False


def _base_context(runtime: AppRuntime, *, signed_in: bool) -> dict[str, object]:
    return {
        "has_synthetic_data": _has_synthetic_data(runtime),
        "contact_url": runtime.config.limits.ingest.user_agent_contact,
        "signed_in": signed_in,
    }


def _rate_limit_headers(response: Response) -> dict[str, str]:
    headers: dict[str, str] = {}
    for key in ("X-RateLimit-Limit", "X-RateLimit-Remaining"):
        val = response.headers.get(key)
        if val is not None:
            headers[key] = val
    return headers


def _render_error_page(
    request: Request,
    *,
    runtime: AppRuntime,
    signed_in: bool,
    error_title: str,
    error_message: str,
    show_auth_links: bool,
    status_code: int,
    headers: dict[str, str] | None = None,
) -> HTMLResponse:
    return templates.TemplateResponse(
        request,
        "error.html",
        context={
            **_base_context(runtime, signed_in=signed_in),
            "error_title": error_title,
            "error_message": error_message,
            "show_auth_links": show_auth_links,
        },
        status_code=status_code,
        headers=headers,
    )


@router.get("/signup", response_class=HTMLResponse)
def signup_page(
    request: Request,
    response: Response,
    runtime: Annotated[AppRuntime, Depends(get_runtime)],
) -> HTMLResponse:
    """Render the 18+ and privacy consent sign-up page."""
    signed_in = try_authenticated_user(request, response, runtime, enforce_rate_limit=False) is not None
    context = {
        **_base_context(runtime, signed_in=signed_in),
        "privacy_text": SIGNUP_PRIVACY_TEXT,
        "no_recovery_text": SIGNUP_NO_RECOVERY_TEXT,
        "is_adult_checked": False,
        "consent_checked": False,
        "error_message": None,
    }
    return templates.TemplateResponse(request, "signup.html", context=context)


@router.post("/signup", response_model=None)
def signup_submit(
    request: Request,
    response: Response,
    runtime: Annotated[AppRuntime, Depends(get_runtime)],
    is_adult: Annotated[str | None, Form()] = None,
    consent: Annotated[str | None, Form()] = None,
) -> Response:
    """Create a pseudonymous account, set the session cookie, and redirect to the one-time key page."""
    adult_ok = _is_truthy_form_flag(is_adult)
    consent_ok = _is_truthy_form_flag(consent)

    if not adult_ok or not consent_ok:
        signed_in = try_authenticated_user(request, response, runtime, enforce_rate_limit=False) is not None
        missing_msg = (
            "Confirm both that you are 18 or older and that you consent to the terms above."
            if not adult_ok and not consent_ok
            else (
                "You must confirm that you are 18 or older to sign up."
                if not adult_ok
                else "You must accept the privacy notice to create an account."
            )
        )
        context = {
            **_base_context(runtime, signed_in=signed_in),
            "privacy_text": SIGNUP_PRIVACY_TEXT,
            "no_recovery_text": SIGNUP_NO_RECOVERY_TEXT,
            "is_adult_checked": adult_ok,
            "consent_checked": consent_ok,
            "error_message": missing_msg,
        }
        return templates.TemplateResponse(
            request,
            "signup.html",
            context=context,
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
        )

    try:
        pool = get_pool(runtime)
        created = create_account(
            pool,
            consent_version=WEB_CONSENT_VERSION,
            consent_at=runtime.clock(),
        )
    except (ApiError, DatabaseUnavailableError, PoolTimeout, psycopg.OperationalError):
        return _render_error_page(
            request,
            runtime=runtime,
            signed_in=False,
            error_title="Service unavailable",
            error_message="Database is temporarily unavailable. Please try again shortly.",
            show_auth_links=False,
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        )
    flash_token = runtime.issue_one_time_key(created.api_key)

    redirect_resp = RedirectResponse(url="/signup/key", status_code=status.HTTP_303_SEE_OTHER)
    set_auth_cookie(redirect_resp, request, created.api_key)
    redirect_resp.set_cookie(
        key=SIGNUP_ONCE_COOKIE_NAME,
        value=flash_token,
        httponly=True,
        samesite="lax",
        secure=should_use_secure_cookie(request),
        path="/signup/key",
    )
    return redirect_resp


@router.get("/signup/key", response_class=HTMLResponse)
def signup_key_page(
    request: Request,
    response: Response,
    runtime: Annotated[AppRuntime, Depends(get_runtime)],
) -> HTMLResponse:
    """Display the newly created key at most once; subsequent reloads never show it again."""
    flash_token = request.cookies.get(SIGNUP_ONCE_COOKIE_NAME)
    api_key = runtime.consume_one_time_key(flash_token)
    signed_in = try_authenticated_user(request, response, runtime, enforce_rate_limit=False) is not None

    context = {
        **_base_context(runtime, signed_in=signed_in),
        "api_key": api_key,
    }
    rendered = templates.TemplateResponse(
        request,
        "key.html",
        context=context,
        headers={
            "Cache-Control": "no-store, no-cache, must-revalidate",
            "Pragma": "no-cache",
        },
    )
    rendered.delete_cookie(
        key=SIGNUP_ONCE_COOKIE_NAME,
        path="/signup/key",
        httponly=True,
        samesite="lax",
        secure=should_use_secure_cookie(request),
    )
    return rendered


@router.get("/signin", response_class=HTMLResponse)
def signin_page(
    request: Request,
    response: Response,
    runtime: Annotated[AppRuntime, Depends(get_runtime)],
) -> HTMLResponse:
    """Render the key sign-in form."""
    signed_in = try_authenticated_user(request, response, runtime, enforce_rate_limit=False) is not None
    context = {
        **_base_context(runtime, signed_in=signed_in),
        "error_message": None,
    }
    return templates.TemplateResponse(request, "signin.html", context=context)


@router.post("/signin", response_model=None)
def signin_submit(
    request: Request,
    response: Response,
    runtime: Annotated[AppRuntime, Depends(get_runtime)],
    api_key: Annotated[str, Form()] = "",
) -> Response:
    """Verify the submitted API key, set the HttpOnly session cookie, and redirect to /."""
    cleaned_key = api_key.strip()
    if not cleaned_key:
        signed_in = try_authenticated_user(request, response, runtime, enforce_rate_limit=False) is not None
        return templates.TemplateResponse(
            request,
            "signin.html",
            context={
                **_base_context(runtime, signed_in=signed_in),
                "error_message": "Enter your account key.",
            },
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
        )

    try:
        pool = get_pool(runtime)
        user = authenticate_key_token(pool, cleaned_key, now=runtime.clock())
    except (ApiError, DatabaseUnavailableError, PoolTimeout, psycopg.OperationalError):
        return _render_error_page(
            request,
            runtime=runtime,
            signed_in=False,
            error_title="Service unavailable",
            error_message="Database is temporarily unavailable. Please try again shortly.",
            show_auth_links=False,
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        )
    if user is None:
        return templates.TemplateResponse(
            request,
            "signin.html",
            context={
                **_base_context(runtime, signed_in=False),
                "error_message": "Key not recognized. Check that you pasted the full key or create a new account.",
            },
            status_code=status.HTTP_401_UNAUTHORIZED,
        )

    redirect_resp = RedirectResponse(url="/", status_code=status.HTTP_303_SEE_OTHER)
    set_auth_cookie(redirect_resp, request, cleaned_key)
    return redirect_resp


@router.post("/signout", response_class=RedirectResponse)
def signout_submit(request: Request) -> RedirectResponse:
    """Clear the session cookie and redirect to /signin."""
    redirect_resp = RedirectResponse(url="/signin", status_code=status.HTTP_303_SEE_OTHER)
    redirect_resp.delete_cookie(
        key=SESSION_COOKIE_NAME,
        path="/",
        httponly=True,
        samesite="lax",
        secure=should_use_secure_cookie(request),
    )
    return redirect_resp


def _render_search_view(
    request: Request,
    *,
    runtime: AppRuntime,
    signed_in: bool,
    form_state: SearchFormState,
    cards: list[object],
    degraded: list[str],
    has_searched: bool,
    error_message: str | None,
    is_htmx: bool,
    search_id: str = "",
    next_path: str = "/",
    status_code: int = 200,
    headers: dict[str, str] | None = None,
) -> HTMLResponse:
    context = {
        **_base_context(runtime, signed_in=signed_in),
        "form_state": form_state,
        "cards": cards,
        "degraded": degraded,
        "has_searched": has_searched,
        "error_message": error_message,
        "search_id": search_id,
        "next_path": next_path,
        "remote_options": REMOTE_TYPE_OPTIONS,
        "seniority_options": SENIORITY_OPTIONS,
        "k_options": K_OPTIONS,
    }
    template_name = "partials/results.html" if is_htmx else "search.html"
    return templates.TemplateResponse(
        request,
        template_name,
        context=context,
        status_code=status_code,
        headers=headers,
    )


@router.get("/", response_class=HTMLResponse)
def search_page(
    request: Request,
    response: Response,
    runtime: Annotated[AppRuntime, Depends(get_runtime)],
) -> HTMLResponse:
    """Render the empty job search form; searches always submit via POST / so queries never enter URLs."""
    user = try_authenticated_user(request, response, runtime, enforce_rate_limit=False)
    return _render_search_view(
        request,
        runtime=runtime,
        signed_in=user is not None,
        form_state=SearchFormState(),
        cards=[],
        degraded=[],
        has_searched=False,
        error_message=None,
        is_htmx=False,
    )


@router.post("/", response_class=HTMLResponse)
def search_submit(
    request: Request,
    response: Response,
    form: Annotated[FormData, Depends(_read_form)],
    runtime: Annotated[AppRuntime, Depends(get_runtime)],
) -> HTMLResponse:
    """Handle search form submissions for both plain POST (no JS) and HTMX partial swaps."""
    is_htmx = request.headers.get("hx-request", "").strip().lower() == "true"
    try:
        user = try_authenticated_user(request, response, runtime, enforce_rate_limit=True)
    except ApiError as exc:
        return _render_search_view(
            request,
            runtime=runtime,
            signed_in=True,
            form_state=SearchFormState(),
            cards=[],
            degraded=[],
            has_searched=False,
            error_message=exc.message,
            is_htmx=is_htmx,
            status_code=exc.status_code,
            headers=exc.headers,
        )
    except (DatabaseUnavailableError, PoolTimeout, psycopg.OperationalError):
        return _render_search_view(
            request,
            runtime=runtime,
            signed_in=False,
            form_state=SearchFormState(),
            cards=[],
            degraded=[],
            has_searched=False,
            error_message="Database is temporarily unavailable. Please try again shortly.",
            is_htmx=is_htmx,
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        )

    if user is None:
        if is_htmx:
            return HTMLResponse(
                content='<div class="alert alert-error" role="alert">Sign in required.</div>',
                status_code=status.HTTP_401_UNAUTHORIZED,
                headers={"HX-Redirect": "/signin"},
            )
        return _render_error_page(
            request,
            runtime=runtime,
            signed_in=False,
            error_title="Sign in required",
            error_message="Sign in with your account key or create an account to search jobs.",
            show_auth_links=True,
            status_code=status.HTTP_401_UNAUTHORIZED,
        )

    form_state, search_req, parse_error = parse_search_form(
        query=_form_str(form, "query"),
        remote_types=_form_str_list(form, "remote_types"),
        seniority=_form_str_list(form, "seniority"),
        countries_text=_form_str(form, "countries"),
        cities_text=_form_str(form, "cities"),
        apply_from=_form_str(form, "apply_from"),
        min_salary_inr_text=_form_str(form, "min_salary_inr"),
        exclude_unknown_raw=_form_str_opt(form, "exclude_unknown"),
        include_unknown_raw=_form_str_opt(form, "include_unknown"),
        k_raw=_form_str(form, "k") or "10",
        india_only_raw=_form_str_opt(form, "india_only"),
    )

    headers = _rate_limit_headers(response)
    if parse_error is not None or search_req is None:
        return _render_search_view(
            request,
            runtime=runtime,
            signed_in=True,
            form_state=form_state,
            cards=[],
            degraded=[],
            has_searched=False,
            error_message=parse_error,
            is_htmx=is_htmx,
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            headers=headers,
        )

    pool = get_pool(runtime)
    try:
        search_resp = execute_user_search(
            body=search_req,
            user_id=user.user_id,
            runtime=runtime,
            pool=pool,
        )
        with pool.connection() as conn:
            feedback_states = get_user_feedback_states(
                conn,
                user_id=user.user_id,
                posting_ids=[item.posting_id for item in search_resp.results],
            )
    except ApiError as exc:
        merged_headers = {**headers, **(exc.headers or {})}
        return _render_search_view(
            request,
            runtime=runtime,
            signed_in=True,
            form_state=form_state,
            cards=[],
            degraded=[],
            has_searched=False,
            error_message=exc.message,
            is_htmx=is_htmx,
            status_code=exc.status_code,
            headers=merged_headers,
        )
    except (DatabaseUnavailableError, PoolTimeout, psycopg.OperationalError):
        return _render_search_view(
            request,
            runtime=runtime,
            signed_in=True,
            form_state=form_state,
            cards=[],
            degraded=[],
            has_searched=False,
            error_message="Database is temporarily unavailable. Please try again shortly.",
            is_htmx=is_htmx,
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            headers=headers,
        )

    cards: list[object] = [
        to_job_card_view(
            item,
            rank=idx,
            feedback_state=feedback_states.get(item.posting_id),
        )
        for idx, item in enumerate(search_resp.results, start=1)
    ]
    return _render_search_view(
        request,
        runtime=runtime,
        signed_in=True,
        form_state=form_state,
        cards=cards,
        degraded=search_resp.degraded,
        has_searched=True,
        error_message=None,
        is_htmx=is_htmx,
        search_id=str(search_resp.search_id),
        next_path="/",
        headers=headers,
    )


_MAX_PG_BIGINT = 9_223_372_036_854_775_807


@router.get("/jobs/{job_id}", response_class=HTMLResponse)
def job_page(
    job_id: str,
    request: Request,
    response: Response,
    runtime: Annotated[AppRuntime, Depends(get_runtime)],
) -> HTMLResponse:
    """Render the full detail page for a single job posting."""
    try:
        user = try_authenticated_user(request, response, runtime, enforce_rate_limit=True)
    except ApiError as exc:
        return _render_error_page(
            request,
            runtime=runtime,
            signed_in=True,
            error_title="Rate limit exceeded" if exc.status_code == 429 else "Request error",
            error_message=exc.message,
            show_auth_links=False,
            status_code=exc.status_code,
            headers=exc.headers,
        )
    except (DatabaseUnavailableError, PoolTimeout, psycopg.OperationalError):
        return _render_error_page(
            request,
            runtime=runtime,
            signed_in=False,
            error_title="Service unavailable",
            error_message="Database is temporarily unavailable. Please try again shortly.",
            show_auth_links=False,
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        )

    if user is None:
        return _render_error_page(
            request,
            runtime=runtime,
            signed_in=False,
            error_title="Sign in required",
            error_message="Sign in with your account key or create an account to view this job posting.",
            show_auth_links=True,
            status_code=status.HTTP_401_UNAUTHORIZED,
        )

    if not job_id.isascii() or not job_id.isdigit():
        return _render_error_page(
            request,
            runtime=runtime,
            signed_in=True,
            error_title="Job not found",
            error_message="Invalid job identifier.",
            show_auth_links=False,
            status_code=status.HTTP_404_NOT_FOUND,
            headers=_rate_limit_headers(response),
        )
    parsed_id = int(job_id)
    if parsed_id <= 0 or parsed_id > _MAX_PG_BIGINT:
        return _render_error_page(
            request,
            runtime=runtime,
            signed_in=True,
            error_title="Job not found",
            error_message="Job not found.",
            show_auth_links=False,
            status_code=status.HTTP_404_NOT_FOUND,
            headers=_rate_limit_headers(response),
        )

    try:
        pool = get_pool(runtime)
        detail = fetch_job_detail(pool, parsed_id)
        with pool.connection() as conn:
            feedback_state = get_user_feedback_states(
                conn,
                user_id=user.user_id,
                posting_ids=[parsed_id],
            ).get(parsed_id)
    except ApiError as exc:
        return _render_error_page(
            request,
            runtime=runtime,
            signed_in=True,
            error_title="Job not found" if exc.status_code == 404 else "Request error",
            error_message=exc.message,
            show_auth_links=False,
            status_code=exc.status_code,
            headers={**_rate_limit_headers(response), **(exc.headers or {})},
        )
    except (DatabaseUnavailableError, PoolTimeout, psycopg.OperationalError):
        return _render_error_page(
            request,
            runtime=runtime,
            signed_in=True,
            error_title="Service unavailable",
            error_message="Database is temporarily unavailable. Please try again shortly.",
            show_auth_links=False,
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            headers=_rate_limit_headers(response),
        )

    return templates.TemplateResponse(
        request,
        "job.html",
        context={
            **_base_context(runtime, signed_in=True),
            "job": to_job_page_view(detail, feedback_state=feedback_state),
        },
        headers=_rate_limit_headers(response),
    )


_ALLOWED_FEEDBACK_KINDS: dict[str, FeedbackKind] = {
    "click": "click",
    "save": "save",
    "dismiss": "dismiss",
    "apply": "apply",
    "unsave": "unsave",
}
_FEEDBACK_NOTICES: dict[FeedbackKind, str] = {
    "save": "Saved.",
    "unsave": "Removed from saved.",
    "dismiss": "Dismissed.",
    "apply": "Marked as applied.",
    "click": "Recorded.",
}


@router.get("/recommendations", response_class=HTMLResponse)
def recommendations_page(
    request: Request,
    response: Response,
    runtime: Annotated[AppRuntime, Depends(get_runtime)],
) -> HTMLResponse:
    """Render profile-only recommendations ranked through SearchService (no LLM)."""
    try:
        user = try_authenticated_user(request, response, runtime, enforce_rate_limit=True)
    except ApiError as exc:
        return _render_error_page(
            request,
            runtime=runtime,
            signed_in=True,
            error_title="Rate limit exceeded" if exc.status_code == 429 else "Request error",
            error_message=exc.message,
            show_auth_links=False,
            status_code=exc.status_code,
            headers=exc.headers,
        )
    except (DatabaseUnavailableError, PoolTimeout, psycopg.OperationalError):
        return _render_error_page(
            request,
            runtime=runtime,
            signed_in=False,
            error_title="Service unavailable",
            error_message="Database is temporarily unavailable. Please try again shortly.",
            show_auth_links=False,
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        )

    if user is None:
        return templates.TemplateResponse(
            request,
            "recommendations.html",
            context={
                **_base_context(runtime, signed_in=False),
                "needs_profile": False,
                "cards": [],
                "degraded": [],
                "has_searched": False,
                "error_message": None,
                "search_id": "",
                "next_path": "/recommendations",
            },
            status_code=status.HTTP_401_UNAUTHORIZED,
        )

    headers = {**_rate_limit_headers(response), "Cache-Control": "no-store"}
    try:
        pool = get_pool(runtime)
        rec_resp = execute_user_recommendations(
            user_id=user.user_id,
            runtime=runtime,
            pool=pool,
            k=10,
        )
        with pool.connection() as conn:
            feedback_states = get_user_feedback_states(
                conn,
                user_id=user.user_id,
                posting_ids=[item.posting_id for item in rec_resp.results],
            )
    except ApiError as exc:
        if exc.code == "profile_required":
            return templates.TemplateResponse(
                request,
                "recommendations.html",
                context={
                    **_base_context(runtime, signed_in=True),
                    "needs_profile": True,
                    "cards": [],
                    "degraded": [],
                    "has_searched": False,
                    "error_message": None,
                    "search_id": "",
                    "next_path": "/recommendations",
                },
                headers=headers,
            )
        return templates.TemplateResponse(
            request,
            "recommendations.html",
            context={
                **_base_context(runtime, signed_in=True),
                "needs_profile": False,
                "cards": [],
                "degraded": [],
                "has_searched": False,
                "error_message": exc.message,
                "search_id": "",
                "next_path": "/recommendations",
            },
            status_code=exc.status_code,
            headers={**headers, **(exc.headers or {})},
        )
    except (DatabaseUnavailableError, PoolTimeout, psycopg.OperationalError):
        return _render_error_page(
            request,
            runtime=runtime,
            signed_in=True,
            error_title="Service unavailable",
            error_message="Database is temporarily unavailable. Please try again shortly.",
            show_auth_links=False,
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            headers=headers,
        )

    cards: list[object] = [
        to_job_card_view(
            item,
            rank=idx,
            feedback_state=feedback_states.get(item.posting_id),
        )
        for idx, item in enumerate(rec_resp.results, start=1)
    ]
    return templates.TemplateResponse(
        request,
        "recommendations.html",
        context={
            **_base_context(runtime, signed_in=True),
            "needs_profile": False,
            "cards": cards,
            "degraded": rec_resp.degraded,
            "has_searched": True,
            "error_message": None,
            "search_id": str(rec_resp.search_id),
            "next_path": "/recommendations",
        },
        headers=headers,
    )


def _render_card_feedback_partial(
    request: Request,
    *,
    posting_id: int,
    rank: int | None,
    feedback_state: str | None,
    search_id: str,
    next_path: str,
    feedback_notice: str | None = None,
    feedback_error: str | None = None,
    status_code: int = 200,
    headers: dict[str, str] | None = None,
) -> HTMLResponse:
    return templates.TemplateResponse(
        request,
        "partials/card_feedback.html",
        context={
            "card": {
                "posting_id": posting_id,
                "rank": rank,
                "feedback_state": feedback_state,
            },
            "search_id": search_id,
            "next_path": next_path,
            "feedback_notice": feedback_notice,
            "feedback_error": feedback_error,
        },
        status_code=status_code,
        headers=headers,
    )


@router.post("/feedback", response_model=None)
def feedback_submit(
    request: Request,
    response: Response,
    form: Annotated[FormData, Depends(_read_form)],
    runtime: Annotated[AppRuntime, Depends(get_runtime)],
) -> Response:
    """Handle Save/Dismiss/Unsave button submissions for both HTMX partial swaps and plain POST."""
    is_htmx = request.headers.get("hx-request", "").strip().lower() == "true"
    try:
        user = try_authenticated_user(request, response, runtime, enforce_rate_limit=True)
    except ApiError as exc:
        if is_htmx:
            return HTMLResponse(
                content=f'<div class="alert alert-error" role="alert">{exc.message}</div>',
                status_code=exc.status_code,
                headers=exc.headers,
            )
        return _render_error_page(
            request,
            runtime=runtime,
            signed_in=True,
            error_title="Rate limit exceeded" if exc.status_code == 429 else "Request error",
            error_message=exc.message,
            show_auth_links=False,
            status_code=exc.status_code,
            headers=exc.headers,
        )
    except (DatabaseUnavailableError, PoolTimeout, psycopg.OperationalError):
        if is_htmx:
            return HTMLResponse(
                content='<div class="alert alert-error" role="alert">Database is temporarily unavailable.</div>',
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            )
        return _render_error_page(
            request,
            runtime=runtime,
            signed_in=False,
            error_title="Service unavailable",
            error_message="Database is temporarily unavailable. Please try again shortly.",
            show_auth_links=False,
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        )

    if user is None:
        if is_htmx:
            return HTMLResponse(
                content='<div class="alert alert-error" role="alert">Sign in required.</div>',
                status_code=status.HTTP_401_UNAUTHORIZED,
                headers={"HX-Redirect": "/signin"},
            )
        return _render_error_page(
            request,
            runtime=runtime,
            signed_in=False,
            error_title="Sign in required",
            error_message="Sign in with your account key or create an account to save or dismiss jobs.",
            show_auth_links=True,
            status_code=status.HTTP_401_UNAUTHORIZED,
        )

    posting_raw = _form_str(form, "posting_id").strip()
    kind_raw = _form_str(form, "kind").strip().lower()
    search_id_raw = _form_str(form, "search_id").strip()
    rank_raw = _form_str(form, "rank").strip()
    next_path_raw = _form_str(form, "next_path").strip()
    headers = _rate_limit_headers(response)

    if not posting_raw.isascii() or not posting_raw.isdigit():
        if is_htmx:
            return HTMLResponse(
                content='<div class="alert alert-error" role="alert">Invalid job identifier.</div>',
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                headers=headers,
            )
        return _render_error_page(
            request,
            runtime=runtime,
            signed_in=True,
            error_title="Invalid request",
            error_message="Invalid job identifier.",
            show_auth_links=False,
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            headers=headers,
        )
    posting_id = int(posting_raw)
    if posting_id <= 0 or posting_id > _MAX_PG_BIGINT:
        if is_htmx:
            return HTMLResponse(
                content='<div class="alert alert-error" role="alert">Job not found.</div>',
                status_code=status.HTTP_404_NOT_FOUND,
                headers=headers,
            )
        return _render_error_page(
            request,
            runtime=runtime,
            signed_in=True,
            error_title="Job not found",
            error_message="Job not found.",
            show_auth_links=False,
            status_code=status.HTTP_404_NOT_FOUND,
            headers=headers,
        )

    kind = _ALLOWED_FEEDBACK_KINDS.get(kind_raw)
    parsed_rank: int | None = None
    if rank_raw:
        if not rank_raw.isascii() or not rank_raw.isdigit():
            rank_err = "Rank must be a positive whole number."
            if is_htmx:
                return _render_card_feedback_partial(
                    request,
                    posting_id=posting_id,
                    rank=None,
                    feedback_state=None,
                    search_id=search_id_raw,
                    next_path=next_path_raw,
                    feedback_error=rank_err,
                    status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                    headers=headers,
                )
            return _render_error_page(
                request,
                runtime=runtime,
                signed_in=True,
                error_title="Invalid feedback",
                error_message=rank_err,
                show_auth_links=False,
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                headers=headers,
            )
        parsed_rank = int(rank_raw)
        if parsed_rank < 1 or parsed_rank > 32767:
            parsed_rank = None

    parsed_search_id: UUID | None = None
    if search_id_raw:
        try:
            parsed_search_id = UUID(search_id_raw)
        except ValueError:
            err_msg = "Invalid search identifier."
            if is_htmx:
                return _render_card_feedback_partial(
                    request,
                    posting_id=posting_id,
                    rank=parsed_rank,
                    feedback_state=None,
                    search_id="",
                    next_path=next_path_raw,
                    feedback_error=err_msg,
                    status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                    headers=headers,
                )
            return _render_error_page(
                request,
                runtime=runtime,
                signed_in=True,
                error_title="Invalid feedback",
                error_message=err_msg,
                show_auth_links=False,
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                headers=headers,
            )

    if kind is None:
        err_msg = "Unsupported feedback action."
        if is_htmx:
            return _render_card_feedback_partial(
                request,
                posting_id=posting_id,
                rank=parsed_rank,
                feedback_state=None,
                search_id=search_id_raw,
                next_path=next_path_raw,
                feedback_error=err_msg,
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                headers=headers,
            )
        return _render_error_page(
            request,
            runtime=runtime,
            signed_in=True,
            error_title="Invalid feedback",
            error_message=err_msg,
            show_auth_links=False,
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            headers=headers,
        )

    safe_next = next_path_raw if next_path_raw in {"/recommendations", f"/jobs/{posting_id}"} else ""

    try:
        pool = get_pool(runtime)
        execute_user_feedback(
            body=FeedbackRequest(
                posting_id=posting_id,
                kind=kind,
                search_id=parsed_search_id,
                rank=parsed_rank,
            ),
            user_id=user.user_id,
            runtime=runtime,
            pool=pool,
        )
        with pool.connection() as conn:
            new_state = get_user_feedback_states(
                conn,
                user_id=user.user_id,
                posting_ids=[posting_id],
            ).get(posting_id)
        detail = None if (is_htmx or safe_next) else fetch_job_detail(pool, posting_id)
    except ApiError as exc:
        merged_headers = {**headers, **(exc.headers or {})}
        if is_htmx:
            return _render_card_feedback_partial(
                request,
                posting_id=posting_id,
                rank=parsed_rank,
                feedback_state=None,
                search_id=search_id_raw,
                next_path=safe_next,
                feedback_error=exc.message,
                status_code=exc.status_code,
                headers=merged_headers,
            )
        return _render_error_page(
            request,
            runtime=runtime,
            signed_in=True,
            error_title="Job not found" if exc.status_code == 404 else "Request error",
            error_message=exc.message,
            show_auth_links=False,
            status_code=exc.status_code,
            headers=merged_headers,
        )
    except (DatabaseUnavailableError, PoolTimeout, psycopg.OperationalError):
        if is_htmx:
            return _render_card_feedback_partial(
                request,
                posting_id=posting_id,
                rank=parsed_rank,
                feedback_state=None,
                search_id=search_id_raw,
                next_path=safe_next,
                feedback_error="Database is temporarily unavailable. Please try again shortly.",
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                headers=headers,
            )
        return _render_error_page(
            request,
            runtime=runtime,
            signed_in=True,
            error_title="Service unavailable",
            error_message="Database is temporarily unavailable. Please try again shortly.",
            show_auth_links=False,
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            headers=headers,
        )

    if is_htmx:
        return _render_card_feedback_partial(
            request,
            posting_id=posting_id,
            rank=parsed_rank,
            feedback_state=new_state,
            search_id=search_id_raw,
            next_path=safe_next,
            feedback_notice=_FEEDBACK_NOTICES[kind],
            headers=headers,
        )

    if safe_next:
        return RedirectResponse(url=safe_next, status_code=status.HTTP_303_SEE_OTHER, headers=headers)

    if detail is None:
        raise RuntimeError("Job detail missing after non-HTMX feedback submission")
    return templates.TemplateResponse(
        request,
        "feedback_done.html",
        context={
            **_base_context(runtime, signed_in=True),
            "action_label": _FEEDBACK_NOTICES[kind],
            "posting_id": posting_id,
            "job_title": detail.title,
            "job_company": detail.company,
        },
        headers=headers,
    )
