"""Tests for database URL normalization, connection pooling, and HNSW parameters."""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path

import pytest
from psycopg import Connection
from psycopg.rows import TupleRow
from psycopg_pool import ConnectionPool

from jobmatch.db import (
    DatabaseConfigError,
    DatabaseUnavailableError,
    create_pool,
    normalize_sqlalchemy_url,
    resolve_database_url,
    sanitize_database_url,
    set_hnsw_search_params,
)


def test_normalize_sqlalchemy_url_preserves_unix_socket() -> None:
    raw = "postgresql://postgres@/jobmatch?host=/tmp/jm-test"
    assert normalize_sqlalchemy_url(raw) == "postgresql+psycopg://postgres@/jobmatch?host=/tmp/jm-test"
    assert (
        normalize_sqlalchemy_url("postgres://user:pass@localhost:5432/jobmatch")
        == "postgresql+psycopg://user:pass@localhost:5432/jobmatch"
    )
    assert (
        normalize_sqlalchemy_url("postgresql+psycopg://user@localhost/jobmatch")
        == "postgresql+psycopg://user@localhost/jobmatch"
    )


def test_normalize_sqlalchemy_url_rejects_invalid_scheme() -> None:
    with pytest.raises(DatabaseConfigError):
        normalize_sqlalchemy_url("")
    with pytest.raises(DatabaseConfigError):
        normalize_sqlalchemy_url("sqlite:///tmp/test.db")


def test_sanitize_database_url_redacts_password() -> None:
    assert (
        sanitize_database_url("postgresql://jobmatch:supersecret@localhost:5432/jobmatch")
        == "postgresql://jobmatch:***@localhost:5432/jobmatch"
    )
    assert (
        sanitize_database_url("postgresql://postgres@/jobmatch?host=/tmp/jm-T02")
        == "postgresql://postgres@/jobmatch?host=/tmp/jm-T02"
    )


def test_resolve_database_url_raises_when_missing(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv("DATABASE_URL", raising=False)
    # Settings also read ./.env; run from an empty folder so a developer's .env cannot supply the URL.
    monkeypatch.chdir(tmp_path)
    with pytest.raises(DatabaseConfigError):
        resolve_database_url()


def test_create_pool_raises_unavailable_for_bad_socket() -> None:
    with pytest.raises(DatabaseUnavailableError):
        create_pool(
            "postgresql://postgres@/jobmatch?host=/tmp/definitely-missing-pg-socket",
            min_size=1,
            max_size=2,
            timeout=0.5,
        )


def test_db_pool_executes_query(db_pool: ConnectionPool[Connection[TupleRow]]) -> None:
    with db_pool.connection() as conn:
        row = conn.execute("SELECT 1").fetchone()
        assert row == (1,)


def test_set_hnsw_search_params_sets_local_gucs(db_conn: Connection[TupleRow]) -> None:
    with db_conn.transaction():
        set_hnsw_search_params(db_conn, ef_search=80, iterative_scan="strict_order")
        ef_row = db_conn.execute("SHOW hnsw.ef_search").fetchone()
        scan_row = db_conn.execute("SHOW hnsw.iterative_scan").fetchone()
        assert ef_row == ("80",)
        assert scan_row == ("strict_order",)


def test_set_hnsw_search_params_validates_inputs(db_conn: Connection[TupleRow]) -> None:
    with pytest.raises(ValueError, match="ef_search"):
        set_hnsw_search_params(db_conn, ef_search=0)


def test_pool_sessions_use_utc(db_pool: ConnectionPool[Connection[TupleRow]]) -> None:
    with db_pool.connection() as conn:
        row = conn.execute("SELECT current_setting('TimeZone'), now()").fetchone()
    assert row is not None
    assert row[0] == "UTC"
    assert row[1].utcoffset() == timedelta(0)


def test_utc_session_options_keeps_existing_options() -> None:
    from jobmatch.db.pool import utc_session_options

    assert utc_session_options("postgresql://u@h/db") == "-c TimeZone=UTC"
    assert (
        utc_session_options("postgresql://u@h/db?options=-c%20search_path%3Dapp")
        == "-c search_path=app -c TimeZone=UTC"
    )
