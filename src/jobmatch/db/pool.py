"""Database connection pooling, URL normalization, and HNSW session helpers."""

from __future__ import annotations

from typing import Literal
from urllib.parse import urlsplit, urlunsplit

import psycopg
from psycopg import Connection, sql
from psycopg.conninfo import conninfo_to_dict
from psycopg.rows import TupleRow
from psycopg_pool import ConnectionPool, PoolTimeout

from jobmatch.config import Settings

HnswIterativeScan = Literal["strict_order", "relaxed_order", "off"]
_VALID_ITERATIVE_SCANS: frozenset[str] = frozenset({"strict_order", "relaxed_order", "off"})


class DatabaseConfigError(RuntimeError):
    """Raised when DATABASE_URL is missing or invalid."""


class DatabaseUnavailableError(RuntimeError):
    """Raised when the configured Postgres database cannot be reached."""


def sanitize_database_url(database_url: str) -> str:
    """Return a database URL with any password replaced by '***' for safe logging."""
    parts = urlsplit(database_url)
    if parts.password is None:
        return database_url
    user = parts.username or ""
    host = parts.hostname or ""
    port = f":{parts.port}" if parts.port is not None else ""
    netloc = f"{user}:***@{host}{port}"
    return urlunsplit((parts.scheme, netloc, parts.path, parts.query, parts.fragment))


def normalize_sqlalchemy_url(database_url: str) -> str:
    """Rewrite a Postgres URL to use SQLAlchemy's postgresql+psycopg driver."""
    stripped = database_url.strip()
    if not stripped:
        raise DatabaseConfigError("DATABASE_URL is empty")
    if stripped.startswith("postgresql+psycopg://"):
        return stripped
    if stripped.startswith("postgresql://"):
        return "postgresql+psycopg://" + stripped.removeprefix("postgresql://")
    if stripped.startswith("postgres://"):
        return "postgresql+psycopg://" + stripped.removeprefix("postgres://")
    raise DatabaseConfigError(f"Unsupported database URL scheme for Postgres: {sanitize_database_url(stripped)}")


def resolve_database_url(database_url: str | None = None) -> str:
    """Resolve DATABASE_URL from an explicit argument, environment, or .env settings."""
    candidate = database_url if database_url is not None else Settings().database_url
    if candidate is None or not candidate.strip():
        raise DatabaseConfigError("DATABASE_URL is not configured")
    return candidate.strip()


def check_connection(database_url: str | None = None, *, timeout: float = 3.0) -> None:
    """Verify the Postgres server accepts connections and responds to SELECT 1."""
    dsn = resolve_database_url(database_url)
    connect_timeout = max(1, int(timeout))
    try:
        with psycopg.connect(dsn, connect_timeout=connect_timeout) as conn:
            conn.execute("SELECT 1")
    except (psycopg.Error, OSError) as exc:
        raise DatabaseUnavailableError(f"Database at {sanitize_database_url(dsn)} is unreachable: {exc}") from exc


def utc_session_options(dsn: str) -> str:
    """Return libpq `options` for dsn with the session TimeZone pinned to UTC, keeping any existing options."""
    existing = conninfo_to_dict(dsn).get("options")
    # Without this the session follows the server or host zone, and SQL like ::date shifts with it.
    pinned = "-c TimeZone=UTC"
    if existing is None or not str(existing).strip():
        return pinned
    return f"{existing} {pinned}"


def create_pool(
    database_url: str | None = None,
    *,
    min_size: int = 1,
    max_size: int = 10,
    timeout: float = 10.0,
    open_pool: bool = True,
) -> ConnectionPool[Connection[TupleRow]]:
    """Create a psycopg_pool ConnectionPool, optionally opening and waiting until ready."""
    if min_size < 0:
        raise ValueError("min_size must be >= 0")
    if max_size < 1 or max_size < min_size:
        raise ValueError("max_size must be >= 1 and >= min_size")
    dsn = resolve_database_url(database_url)
    pool: ConnectionPool[Connection[TupleRow]] = ConnectionPool(
        conninfo=dsn,
        kwargs={"options": utc_session_options(dsn)},
        min_size=min_size,
        max_size=max_size,
        timeout=timeout,
        open=False,
    )
    if open_pool:
        try:
            pool.open(wait=True, timeout=timeout)
        except (PoolTimeout, psycopg.Error, OSError) as exc:
            pool.close(timeout=1.0)
            raise DatabaseUnavailableError(
                f"Failed to open connection pool for {sanitize_database_url(dsn)}: {exc}"
            ) from exc
    return pool


def set_hnsw_search_params(
    conn: Connection[TupleRow],
    *,
    ef_search: int = 100,
    iterative_scan: HnswIterativeScan = "strict_order",
) -> None:
    """Set transaction-local HNSW search parameters for pgvector 0.8 and 1.0 parity."""
    if ef_search <= 0:
        raise ValueError("ef_search must be > 0")
    if iterative_scan not in _VALID_ITERATIVE_SCANS:
        raise ValueError(f"Unsupported iterative_scan mode: {iterative_scan}")
    # SET LOCAL does not support bind parameters; format validated literal values via psycopg.sql.
    conn.execute(sql.SQL("SET LOCAL hnsw.ef_search = {}").format(sql.Literal(ef_search)))
    conn.execute(sql.SQL("SET LOCAL hnsw.iterative_scan = {}").format(sql.Literal(iterative_scan)))
