"""Postgres conversation history (last N turns as plain text) and preference memory (PRD 6.5)."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from datetime import datetime
from typing import Any
from uuid import UUID

from google.genai import types
from psycopg import Connection
from psycopg.rows import TupleRow

from jobmatch.config import AgentConfig, load_limits
from jobmatch.db.sql import get_query
from jobmatch.llm.quota import day_window_utc
from jobmatch.logging import log_event
from jobmatch.models.agent import MemoryResponse, MemoryTurn, PreferenceEntry
from jobmatch.privacy.redact import redact_text
from jobmatch.queue.jobs import ensure_utc


def _as_uuid(value: object) -> UUID:
    return value if isinstance(value, UUID) else UUID(str(value))


def _as_int_list(value: object) -> list[int]:
    if not isinstance(value, list):
        return []
    out: list[int] = []
    for item in value:
        if isinstance(item, int) and not isinstance(item, bool) and item > 0:
            out.append(item)
    return out


def _rows_to_turns(rows: Sequence[tuple[object, ...]]) -> list[MemoryTurn]:
    grouped: dict[tuple[UUID, int], dict[str, Any]] = {}
    order: list[tuple[UUID, int]] = []
    for msg_id_raw, conv_id_raw, turn_raw, role_raw, content_raw, created_at_raw in rows:
        conv_id = _as_uuid(conv_id_raw)
        turn = int(str(turn_raw))
        key = (conv_id, turn)
        if key not in grouped:
            grouped[key] = {
                "conversation_id": conv_id,
                "turn": turn,
                "user_message_id": None,
                "user_text": "",
                "assistant_message_id": None,
                "assistant_text": None,
                "cited_job_ids": [],
                "created_at": created_at_raw,
            }
            order.append(key)
        entry = grouped[key]
        payload = dict(content_raw) if isinstance(content_raw, Mapping) else {}
        text = str(payload.get("text", ""))
        if role_raw == "user":
            entry["user_message_id"] = int(str(msg_id_raw))
            entry["user_text"] = text
            entry["created_at"] = created_at_raw
        elif role_raw == "assistant":
            entry["assistant_message_id"] = int(str(msg_id_raw))
            entry["assistant_text"] = text
            entry["cited_job_ids"] = _as_int_list(payload.get("cited_job_ids"))

    turns: list[MemoryTurn] = []
    for key in order:
        entry = grouped[key]
        if entry["user_message_id"] is None:
            continue
        turns.append(
            MemoryTurn(
                conversation_id=entry["conversation_id"],
                turn=entry["turn"],
                user_message_id=entry["user_message_id"],
                user_text=entry["user_text"],
                assistant_message_id=entry["assistant_message_id"],
                assistant_text=entry["assistant_text"],
                cited_job_ids=entry["cited_job_ids"],
                created_at=entry["created_at"],
            )
        )
    return turns


def create_conversation(conn: Connection[TupleRow], user_id: UUID) -> UUID:
    """Create a new conversation owned by `user_id` and return its UUID."""
    row = conn.execute(get_query("create_conversation", "agent.sql"), {"user_id": user_id}).fetchone()
    if row is None:
        raise RuntimeError("create_conversation returned no row")
    return _as_uuid(row[0])


def conversation_owned_by_user(conn: Connection[TupleRow], conversation_id: UUID, user_id: UUID) -> bool:
    """Return True if `conversation_id` belongs to `user_id`."""
    row = conn.execute(
        get_query("conversation_owned_by_user", "agent.sql"),
        {"conversation_id": conversation_id, "user_id": user_id},
    ).fetchone()
    return row is not None


def get_latest_conversation_id(conn: Connection[TupleRow], user_id: UUID) -> UUID | None:
    """Return the user's most recent conversation id, or None if none exist."""
    row = conn.execute(get_query("get_latest_conversation_id", "agent.sql"), {"user_id": user_id}).fetchone()
    return _as_uuid(row[0]) if row is not None else None


def count_user_turns_today(
    conn: Connection[TupleRow],
    user_id: UUID,
    *,
    now: datetime,
    timezone_name: str,
) -> int:
    """Count user chat turns since midnight in `timezone_name` up to `now`."""
    now_utc = ensure_utc(now)
    day_start, _ = day_window_utc(now_utc, timezone_name)
    row = conn.execute(
        get_query("count_user_turns_since", "agent.sql"),
        {"user_id": user_id, "since": day_start, "upper_now": now_utc},
    ).fetchone()
    return int(row[0]) if row is not None else 0


def next_turn_number(conn: Connection[TupleRow], conversation_id: UUID) -> int:
    """Return the next 1-based turn number for `conversation_id`."""
    row = conn.execute(
        get_query("get_next_turn_number", "agent.sql"),
        {"conversation_id": conversation_id},
    ).fetchone()
    return int(row[0]) if row is not None else 1


def append_user_message(
    conn: Connection[TupleRow],
    *,
    conversation_id: UUID,
    turn: int,
    message: str,
    now: datetime | None = None,
) -> tuple[int, str]:
    """Redact `message`, insert it as a user turn, and return `(message_id, redacted_text)`."""
    redacted = redact_text(message).strip()
    row = conn.execute(
        get_query("insert_message", "agent.sql"),
        {
            "conversation_id": conversation_id,
            "turn": turn,
            "role": "user",
            "content": json.dumps({"text": redacted}),
            "now": now,
        },
    ).fetchone()
    if row is None:
        raise RuntimeError("insert_message (user) returned no row")
    return int(str(row[0])), redacted


def append_assistant_message(
    conn: Connection[TupleRow],
    *,
    conversation_id: UUID,
    turn: int,
    text: str,
    cited_job_ids: Sequence[int],
    follow_up: str | None = None,
    status: str = "answered",
    fallback_reason: str | None = None,
    seen_job_ids: Sequence[int] = (),
    now: datetime | None = None,
) -> int:
    """Insert an assistant message into `messages` and return its id."""
    payload: dict[str, Any] = {
        "text": text,
        "cited_job_ids": [int(pid) for pid in cited_job_ids],
        "status": status,
    }
    if follow_up:
        payload["follow_up"] = follow_up
    if fallback_reason:
        payload["fallback_reason"] = fallback_reason
    if seen_job_ids:
        payload["seen_job_ids"] = sorted({int(pid) for pid in seen_job_ids})
    row = conn.execute(
        get_query("insert_message", "agent.sql"),
        {
            "conversation_id": conversation_id,
            "turn": turn,
            "role": "assistant",
            "content": json.dumps(payload),
            "now": now,
        },
    ).fetchone()
    if row is None:
        raise RuntimeError("insert_message (assistant) returned no row")
    return int(str(row[0]))


def load_recent_turns(
    conn: Connection[TupleRow],
    conversation_id: UUID,
    *,
    history_turns: int | None = None,
    config: AgentConfig | None = None,
) -> list[MemoryTurn]:
    """Load up to the last `history_turns` turns for `conversation_id` in chronological order."""
    cfg = load_limits().agent if config is None else config
    limit = cfg.history_turns if history_turns is None else history_turns
    if limit <= 0:
        return []
    rows = conn.execute(
        get_query("get_recent_conversation_messages", "agent.sql"),
        {"conversation_id": conversation_id, "history_turns": limit},
    ).fetchall()
    return _rows_to_turns(rows)


def turns_to_llm_contents(turns: Sequence[MemoryTurn]) -> list[types.Content]:
    """Convert prior turns to plain-text Content items (no tool calls replayed; ARCHITECTURE.md)."""
    contents: list[types.Content] = []
    for turn in turns:
        contents.append(types.Content(role="user", parts=[types.Part(text=turn.user_text)]))
        if turn.assistant_text is not None:
            reply_text = turn.assistant_text
            if turn.cited_job_ids:
                ids_str = ", ".join(str(pid) for pid in turn.cited_job_ids)
                reply_text = f"{reply_text}\n[Cited job IDs: {ids_str}]"
            contents.append(types.Content(role="model", parts=[types.Part(text=reply_text)]))
    return contents


def collect_conversation_job_ids(conn: Connection[TupleRow], conversation_id: UUID) -> set[int]:
    """Return job ids returned by tools or cited in earlier turns of `conversation_id`."""
    rows = conn.execute(
        get_query("get_conversation_assistant_contents", "agent.sql"),
        {"conversation_id": conversation_id},
    ).fetchall()
    ids: set[int] = set()
    for (content_raw,) in rows:
        if not isinstance(content_raw, Mapping):
            continue
        ids.update(_as_int_list(content_raw.get("cited_job_ids")))
        ids.update(_as_int_list(content_raw.get("seen_job_ids")))
    return ids


def load_preferences(conn: Connection[TupleRow], user_id: UUID) -> tuple[dict[str, PreferenceEntry], datetime | None]:
    """Load `user_memory.preferences` where each field points to its source `message_id`."""
    row = conn.execute(
        get_query("get_user_memory_with_time", "agent.sql"),
        {"user_id": user_id},
    ).fetchone()
    if row is None or not isinstance(row[0], Mapping):
        return {}, None
    prefs: dict[str, PreferenceEntry] = {}
    for key, raw_entry in row[0].items():
        if isinstance(raw_entry, Mapping) and "value" in raw_entry:
            msg_id_raw = raw_entry.get("message_id")
            msg_id = int(msg_id_raw) if isinstance(msg_id_raw, int) and not isinstance(msg_id_raw, bool) else None
            prefs[str(key)] = PreferenceEntry(value=raw_entry["value"], message_id=msg_id)
        else:
            prefs[str(key)] = PreferenceEntry(value=raw_entry, message_id=None)
    updated_at = row[1] if isinstance(row[1], datetime) else None
    return prefs, updated_at


def get_user_memory(
    conn: Connection[TupleRow],
    user_id: UUID,
    *,
    config: AgentConfig | None = None,
) -> MemoryResponse:
    """Return the user's stored preference memory and recent plain-text turns."""
    cfg = load_limits().agent if config is None else config
    prefs, updated_at = load_preferences(conn, user_id)
    turns: list[MemoryTurn] = []
    if cfg.history_turns > 0:
        rows = conn.execute(
            get_query("get_recent_user_messages", "agent.sql"),
            {"user_id": user_id, "history_turns": cfg.history_turns},
        ).fetchall()
        turns = _rows_to_turns(rows)
    return MemoryResponse(
        preferences=prefs,
        updated_at=updated_at,
        turns=turns,
        history_turns_limit=cfg.history_turns,
    )


def clear_user_memory(conn: Connection[TupleRow], user_id: UUID) -> None:
    """Delete stored preferences (`user_memory`) and conversation history (`conversations`) for `user_id`."""
    conn.execute(get_query("delete_user_memory", "agent.sql"), {"user_id": user_id})
    conn.execute(get_query("delete_user_conversations", "agent.sql"), {"user_id": user_id})
    log_event("agent.memory.cleared")
