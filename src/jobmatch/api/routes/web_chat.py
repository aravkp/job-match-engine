"""Server-rendered Jinja + HTMX chat page (/chat, /chat/opt-in, /chat/new, /chat/memory/delete).

Every chat message travels in a POST body. No GET route ever reads chat text from URL query parameters.
Works identically with and without JavaScript.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Annotated
from uuid import UUID

import psycopg
from fastapi import APIRouter, Depends, Form, Request, Response, status
from fastapi.responses import HTMLResponse, RedirectResponse
from psycopg_pool import PoolTimeout

from jobmatch.agent.memory import (
    clear_user_memory,
    conversation_owned_by_user,
    create_conversation,
    get_latest_conversation_id,
    load_preferences,
    load_recent_turns,
)
from jobmatch.api.auth import AuthenticatedUser, try_authenticated_user
from jobmatch.api.errors import ApiError
from jobmatch.api.routes.agent import enable_agent_opt_in, run_user_chat_turn
from jobmatch.api.routes.web import (
    _base_context,
    _is_truthy_form_flag,
    _rate_limit_headers,
    _render_error_page,
    templates,
)
from jobmatch.api.runtime import AppRuntime, get_pool, get_runtime
from jobmatch.api.web.view import _REMOTE_LABELS, AGENT_OPT_IN_TEXT, format_salary_range
from jobmatch.db.pool import DatabaseUnavailableError
from jobmatch.db.sql import get_query
from jobmatch.models.agent import PreferenceEntry
from jobmatch.search.features import PostingRecord
from jobmatch.search.service import load_postings_map

router = APIRouter(tags=["web"], include_in_schema=False)


@dataclass(frozen=True)
class CitedJobView:
    """Autoescape-ready view model for a cited job card inside a chat turn."""

    posting_id: int
    title: str
    company: str
    location_display: str
    remote_display: str
    salary_display: str
    skills: list[str]
    job_url: str


@dataclass(frozen=True)
class ChatTurnView:
    """Display model for one user + assistant turn on /chat."""

    turn: int
    user_text: str
    assistant_text: str | None
    cited_jobs: list[CitedJobView]
    follow_up: str | None
    status: str


@dataclass(frozen=True)
class PreferenceItemView:
    """Display model for one stored preference pointing back to its source message."""

    key_label: str
    value_display: str
    message_id: int | None


def _to_cited_job_view(posting: PostingRecord) -> CitedJobView:
    return CitedJobView(
        posting_id=posting.posting_id,
        title=posting.title,
        company=posting.company,
        location_display=posting.location if posting.location else "not stated",
        remote_display=_REMOTE_LABELS[posting.remote_type] if posting.remote_type else "not stated",
        salary_display=format_salary_range(posting.salary_min_inr, posting.salary_max_inr),
        skills=list(posting.skills),
        job_url=f"/jobs/{posting.posting_id}",
    )


def _format_pref_value(key: str, value: object) -> str:
    if value is None:
        return "not stated"
    if isinstance(value, list):
        if not value:
            return "not stated"
        if "*" in value:
            return "Anywhere"
        return ", ".join(str(item) for item in value)
    if key == "min_salary_inr" and isinstance(value, int) and not isinstance(value, bool):
        return format_salary_range(value, None)
    return str(value)


def _to_preference_views(prefs: Mapping[str, PreferenceEntry]) -> list[PreferenceItemView]:
    views: list[PreferenceItemView] = []
    for key in sorted(prefs):
        entry = prefs[key]
        views.append(
            PreferenceItemView(
                key_label=key.replace("_", " "),
                value_display=_format_pref_value(key, entry.value),
                message_id=entry.message_id,
            )
        )
    return views


def _load_turn_metadata(
    runtime: AppRuntime,
    conversation_id: UUID,
) -> dict[int, tuple[str, str | None]]:
    """Return {turn: (status, follow_up)} from assistant message payloads."""
    if runtime.pool is None:
        return {}
    meta: dict[int, tuple[str, str | None]] = {}
    with runtime.pool.connection() as conn:
        rows = conn.execute(
            get_query("get_recent_conversation_messages", "agent.sql"),
            {"conversation_id": conversation_id, "history_turns": runtime.config.limits.agent.history_turns},
        ).fetchall()
    for _msg_id, _conv_id, turn_raw, role_raw, content_raw, _created_at in rows:
        if role_raw != "assistant" or not isinstance(content_raw, Mapping):
            continue
        turn = int(str(turn_raw))
        status_val = str(content_raw.get("status", "answered"))
        follow_up_raw = content_raw.get("follow_up")
        follow_up = str(follow_up_raw) if isinstance(follow_up_raw, str) and follow_up_raw.strip() else None
        meta[turn] = (status_val, follow_up)
    return meta


def _load_chat_state(
    runtime: AppRuntime,
    user: AuthenticatedUser,
    *,
    conversation_id: UUID | None = None,
) -> tuple[UUID | None, list[ChatTurnView], list[PreferenceItemView]]:
    if runtime.pool is None:
        return None, [], []
    with runtime.pool.connection() as conn:
        prefs, _ = load_preferences(conn, user.user_id)
        pref_views = _to_preference_views(prefs)

        active_conv_id = conversation_id
        if active_conv_id is not None and not conversation_owned_by_user(conn, active_conv_id, user.user_id):
            active_conv_id = None
        if active_conv_id is None:
            active_conv_id = get_latest_conversation_id(conn, user.user_id)
        if active_conv_id is None:
            return None, [], pref_views

        turns = load_recent_turns(conn, active_conv_id, config=runtime.config.limits.agent)
        all_cited_ids: list[int] = []
        for t in turns:
            all_cited_ids.extend(t.cited_job_ids)
        postings_map = load_postings_map(conn, list(dict.fromkeys(all_cited_ids))) if all_cited_ids else {}

    meta_by_turn = _load_turn_metadata(runtime, active_conv_id)
    turn_views: list[ChatTurnView] = []
    for t in turns:
        turn_status, follow_up = meta_by_turn.get(t.turn, ("answered", None))
        cited = [_to_cited_job_view(postings_map[pid]) for pid in t.cited_job_ids if pid in postings_map]
        turn_views.append(
            ChatTurnView(
                turn=t.turn,
                user_text=t.user_text,
                assistant_text=t.assistant_text,
                cited_jobs=cited,
                follow_up=follow_up,
                status=turn_status,
            )
        )
    return active_conv_id, turn_views, pref_views


def _render_chat_view(
    request: Request,
    *,
    runtime: AppRuntime,
    signed_in: bool,
    agent_enabled: bool,
    conversation_id: UUID | None = None,
    turns: list[ChatTurnView] | None = None,
    preferences: list[PreferenceItemView] | None = None,
    draft_message: str = "",
    error_message: str | None = None,
    notice: str | None = None,
    is_adult_checked: bool = False,
    not_in_eea_checked: bool = False,
    accepted_checked: bool = False,
    is_htmx: bool = False,
    status_code: int = status.HTTP_200_OK,
    headers: dict[str, str] | None = None,
) -> HTMLResponse:
    agent_cfg = runtime.config.limits.agent
    context = {
        **_base_context(runtime, signed_in=signed_in),
        "agent_enabled": agent_enabled,
        "opt_in_text": AGENT_OPT_IN_TEXT,
        "conversation_id": str(conversation_id) if conversation_id is not None else "",
        "turns": turns or [],
        "preferences": preferences or [],
        "draft_message": draft_message,
        "error_message": error_message,
        "notice": notice,
        "max_message_chars": agent_cfg.max_user_message_chars,
        "max_turns_per_day": agent_cfg.max_turns_per_user_per_day,
        "history_turns_limit": agent_cfg.history_turns,
        "is_adult_checked": is_adult_checked,
        "not_in_eea_checked": not_in_eea_checked,
        "accepted_checked": accepted_checked,
    }
    merged_headers = {"Cache-Control": "no-store", **(headers or {})}
    template_name = "partials/chat_workspace.html" if (is_htmx and signed_in and agent_enabled) else "chat.html"
    return templates.TemplateResponse(
        request,
        template_name,
        context=context,
        status_code=status_code,
        headers=merged_headers,
    )


@router.get("/chat", response_class=HTMLResponse)
def chat_page(
    request: Request,
    response: Response,
    runtime: Annotated[AppRuntime, Depends(get_runtime)],
) -> HTMLResponse:
    """Render the assistant chat page (sign-in prompt, opt-in form, or conversation workspace)."""
    try:
        user = try_authenticated_user(request, response, runtime, enforce_rate_limit=False)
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
        return _render_chat_view(request, runtime=runtime, signed_in=False, agent_enabled=False)

    if not user.agent_enabled:
        return _render_chat_view(request, runtime=runtime, signed_in=True, agent_enabled=False)

    try:
        conv_id, turns, prefs = _load_chat_state(runtime, user)
    except (DatabaseUnavailableError, PoolTimeout, psycopg.OperationalError):
        return _render_error_page(
            request,
            runtime=runtime,
            signed_in=True,
            error_title="Service unavailable",
            error_message="Database is temporarily unavailable. Please try again shortly.",
            show_auth_links=False,
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        )

    return _render_chat_view(
        request,
        runtime=runtime,
        signed_in=True,
        agent_enabled=True,
        conversation_id=conv_id,
        turns=turns,
        preferences=prefs,
    )


@router.post("/chat/opt-in", response_model=None)
def chat_opt_in_submit(
    request: Request,
    response: Response,
    runtime: Annotated[AppRuntime, Depends(get_runtime)],
    is_adult: Annotated[str | None, Form()] = None,
    not_in_eea_ch_uk: Annotated[str | None, Form()] = None,
    accepted: Annotated[str | None, Form()] = None,
) -> Response:
    """Record the separate assistant opt-in and redirect to /chat."""
    try:
        user = try_authenticated_user(request, response, runtime, enforce_rate_limit=True)
    except ApiError as exc:
        return _render_chat_view(
            request,
            runtime=runtime,
            signed_in=True,
            agent_enabled=False,
            error_message=exc.message,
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
            error_message="Sign in with your account key or create an account to enable the assistant.",
            show_auth_links=True,
            status_code=status.HTTP_401_UNAUTHORIZED,
        )

    adult_ok = _is_truthy_form_flag(is_adult)
    region_ok = _is_truthy_form_flag(not_in_eea_ch_uk)
    accepted_ok = _is_truthy_form_flag(accepted)

    try:
        pool = get_pool(runtime)
        enable_agent_opt_in(
            pool,
            user=user,
            not_in_eea_ch_uk=region_ok,
            is_adult=adult_ok,
            accepted=accepted_ok,
        )
    except ApiError as exc:
        return _render_chat_view(
            request,
            runtime=runtime,
            signed_in=True,
            agent_enabled=False,
            error_message=exc.message,
            is_adult_checked=adult_ok,
            not_in_eea_checked=region_ok,
            accepted_checked=accepted_ok,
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
        )

    return RedirectResponse(url="/chat", status_code=status.HTTP_303_SEE_OTHER)


@router.post("/chat", response_class=HTMLResponse)
def chat_submit(
    request: Request,
    response: Response,
    runtime: Annotated[AppRuntime, Depends(get_runtime)],
    message: Annotated[str | None, Form()] = None,
    conversation_id: Annotated[str | None, Form()] = None,
) -> HTMLResponse:
    """Handle chat message POST submissions for both plain HTML POST (no JS) and HTMX."""
    is_htmx = request.headers.get("hx-request", "").strip().lower() == "true"
    try:
        user = try_authenticated_user(request, response, runtime, enforce_rate_limit=True)
    except ApiError as exc:
        return _render_chat_view(
            request,
            runtime=runtime,
            signed_in=True,
            agent_enabled=True,
            error_message=exc.message,
            is_htmx=is_htmx,
            status_code=exc.status_code,
            headers=exc.headers,
        )
    except (DatabaseUnavailableError, PoolTimeout, psycopg.OperationalError):
        return _render_chat_view(
            request,
            runtime=runtime,
            signed_in=False,
            agent_enabled=False,
            error_message="Database is temporarily unavailable. Please try again shortly.",
            is_htmx=False,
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
            error_message="Sign in with your account key or create an account to use the assistant.",
            show_auth_links=True,
            status_code=status.HTTP_401_UNAUTHORIZED,
        )

    message_text = message if isinstance(message, str) else ""
    conv_str = conversation_id.strip() if isinstance(conversation_id, str) else ""
    conv_uuid: UUID | None = None
    if conv_str:
        try:
            conv_uuid = UUID(conv_str)
        except ValueError:
            conv_uuid = None

    headers = _rate_limit_headers(response)
    if not user.agent_enabled:
        return _render_chat_view(
            request,
            runtime=runtime,
            signed_in=True,
            agent_enabled=False,
            error_message="Enable the assistant opt-in before sending a chat message.",
            is_htmx=False,
            status_code=status.HTTP_403_FORBIDDEN,
            headers=headers,
        )

    try:
        pool = get_pool(runtime)
        answer = run_user_chat_turn(
            user=user,
            conversation_id=conv_uuid,
            message=message_text,
            runtime=runtime,
            pool=pool,
        )
        conv_id, turns, prefs = _load_chat_state(runtime, user, conversation_id=answer.conversation_id)
    except ApiError as exc:
        conv_id, turns, prefs = _load_chat_state(runtime, user, conversation_id=conv_uuid)
        return _render_chat_view(
            request,
            runtime=runtime,
            signed_in=True,
            agent_enabled=True,
            conversation_id=conv_id,
            turns=turns,
            preferences=prefs,
            draft_message=message_text,
            error_message=exc.message,
            is_htmx=is_htmx,
            status_code=exc.status_code,
            headers={**headers, **(exc.headers or {})},
        )
    except (DatabaseUnavailableError, PoolTimeout, psycopg.OperationalError):
        return _render_chat_view(
            request,
            runtime=runtime,
            signed_in=True,
            agent_enabled=True,
            conversation_id=conv_uuid,
            draft_message=message_text,
            error_message="Database is temporarily unavailable. Please try again shortly.",
            is_htmx=is_htmx,
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            headers=headers,
        )

    return _render_chat_view(
        request,
        runtime=runtime,
        signed_in=True,
        agent_enabled=True,
        conversation_id=conv_id,
        turns=turns,
        preferences=prefs,
        draft_message="",
        is_htmx=is_htmx,
        headers=headers,
    )


@router.post("/chat/new", response_model=None)
def chat_new_conversation(
    request: Request,
    response: Response,
    runtime: Annotated[AppRuntime, Depends(get_runtime)],
) -> Response:
    """Start a fresh empty conversation for the signed-in user."""
    user = try_authenticated_user(request, response, runtime, enforce_rate_limit=True)
    if user is None or runtime.pool is None:
        return RedirectResponse(url="/signin", status_code=status.HTTP_303_SEE_OTHER)
    with runtime.pool.connection() as conn, conn.transaction():
        create_conversation(conn, user.user_id)
    return RedirectResponse(url="/chat", status_code=status.HTTP_303_SEE_OTHER)


@router.post("/chat/memory/delete", response_model=None)
def chat_memory_delete(
    request: Request,
    response: Response,
    runtime: Annotated[AppRuntime, Depends(get_runtime)],
) -> Response:
    """Clear stored chat preferences and conversation history for the signed-in user."""
    user = try_authenticated_user(request, response, runtime, enforce_rate_limit=True)
    if user is None or runtime.pool is None:
        return RedirectResponse(url="/signin", status_code=status.HTTP_303_SEE_OTHER)
    with runtime.pool.connection() as conn, conn.transaction():
        clear_user_memory(conn, user.user_id)
    return RedirectResponse(url="/chat", status_code=status.HTTP_303_SEE_OTHER)
