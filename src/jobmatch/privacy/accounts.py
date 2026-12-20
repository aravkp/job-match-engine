"""Erasure, export and the inactivity purge for user accounts (PRD 6.7, docs/PRIVACY.md).

Every table that holds a user's data is reached from `users(id)` by ON DELETE CASCADE, so deleting the users row
deletes all of it. `USER_DATA_TABLES` names them; a test compares it with the database catalog, so a new table that
references a user and is not covered here fails the suite.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any
from uuid import UUID

from psycopg import Connection
from psycopg.rows import TupleRow

from jobmatch.config import AccountsConfig, load_limits
from jobmatch.db.sql import get_query
from jobmatch.logging import log_event

# Table -> how it is tied to a user. Export keys in brackets.
USER_DATA_TABLES: dict[str, str] = {
    "users": "the account itself [account]",
    "profiles": "user_id [profile]",
    "search_logs": "user_id [searches]",
    "feedback_events": "user_id [feedback]",
    "conversations": "user_id [conversations]",
    "messages": "conversation_id -> conversations.user_id [conversations[].messages]",
    "user_memory": "user_id [memory]",
}


def delete_user(conn: Connection[TupleRow], user_id: UUID) -> bool:
    """Delete the account and, through the cascades, everything tied to it. True when an account was deleted."""
    row = conn.execute(get_query("delete_user", "accounts.sql"), {"user_id": user_id}).fetchone()
    deleted = row is not None
    log_event("privacy.account.deleted", deleted=deleted)
    return deleted


def export_user(conn: Connection[TupleRow], user_id: UUID) -> dict[str, Any]:
    """Everything stored for the user, as JSON-ready data. The key hash is left out."""
    row = conn.execute(get_query("export_user", "accounts.sql"), {"user_id": user_id}).fetchone()
    data: dict[str, Any] = dict(row[0]) if row is not None and row[0] is not None else {}
    log_event("privacy.account.exported")
    return data


def purge_inactive_accounts(conn: Connection[TupleRow], *, now: datetime, config: AccountsConfig | None = None) -> int:
    """Delete accounts with no activity for `inactive_purge_days`. Returns how many were deleted."""
    cfg = load_limits().accounts if config is None else config
    cutoff = now - timedelta(days=cfg.inactive_purge_days)
    total = 0
    while True:
        rows = conn.execute(
            get_query("purge_inactive_users", "accounts.sql"),
            {"cutoff": cutoff, "batch_size": cfg.purge_batch_size},
        ).fetchall()
        total += len(rows)
        if len(rows) < cfg.purge_batch_size:
            break
    log_event("privacy.accounts.purged", count=total, inactive_days=cfg.inactive_purge_days)
    return total
