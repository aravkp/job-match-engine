"""Post-ingest maintenance helpers: lexeme_df refresh, stale embedding purge, and seed marker check."""

from __future__ import annotations

from datetime import UTC, datetime

from psycopg import Connection
from psycopg.rows import TupleRow

from jobmatch.db.sql import get_query


def _ensure_utc(value: datetime) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        return value.replace(tzinfo=UTC)
    return value.astimezone(UTC)


def refresh_lexeme_df(conn: Connection[TupleRow]) -> int:
    """Rebuild lexeme_df atomically from active canonical postings using ts_stat()."""
    conn.execute(get_query("delete_lexeme_df", "maintenance.sql"))
    conn.execute(get_query("insert_lexeme_df", "maintenance.sql"))
    row = conn.execute(get_query("count_lexeme_df", "maintenance.sql")).fetchone()
    return int(row[0]) if row is not None else 0


def delete_expired_posting_embeddings(
    conn: Connection[TupleRow],
    *,
    older_than_days: int = 14,
    now: datetime | None = None,
) -> int:
    """Hard-delete embeddings for postings expired for over `older_than_days` days."""
    if older_than_days <= 0:
        raise ValueError("older_than_days must be > 0")
    effective_now = _ensure_utc(now) if now is not None else None
    rows = conn.execute(
        get_query("delete_expired_posting_embeddings", "maintenance.sql"),
        {"days": older_than_days, "now": effective_now},
    ).fetchall()
    return len(rows)


def database_has_synthetic_data(conn: Connection[TupleRow]) -> bool:
    """Return True if the database contains a synthetic dev-seed source marker."""
    row = conn.execute(get_query("has_synthetic_source", "maintenance.sql")).fetchone()
    return bool(row[0]) if row is not None else False
