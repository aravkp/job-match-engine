"""Global pytest fixtures: outbound network guard and Postgres test database isolation."""

from __future__ import annotations

import ipaddress
import os
import re
import socket
import uuid
from collections.abc import Callable, Iterator
from pathlib import Path

import psycopg
import pytest
from alembic import command as alembic_command
from alembic.config import Config as AlembicConfig
from psycopg import Connection, sql
from psycopg.rows import TupleRow
from psycopg_pool import ConnectionPool
from sqlalchemy.engine import make_url

from jobmatch.db.pool import create_pool, sanitize_database_url

PROJECT_ROOT = Path(__file__).resolve().parents[1]
_SAFE_DB_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


class NetworkBlockedError(RuntimeError):
    """Raised when a test attempts an outbound connection to a non-local address."""


def _is_allowed_address(family: int, address: object) -> bool:
    if family == socket.AF_UNIX:
        return True
    if family not in (socket.AF_INET, socket.AF_INET6):
        return False
    if not isinstance(address, tuple) or len(address) < 1 or not isinstance(address[0], str):
        return False

    host = address[0].strip().lower().split("%", 1)[0]
    if host == "localhost" or host.endswith(".localhost"):
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


@pytest.fixture(autouse=True)
def no_posting_age_limit(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    """Fixture postings have fixed dates, so the age limit would make unrelated tests fail as time passes.

    Tests of the limit itself opt back in with `@pytest.mark.posting_age_limit`.
    """
    if request.node.get_closest_marker("posting_age_limit") is None:
        monkeypatch.setattr("jobmatch.ingest.expire.posting_age_cutoff", lambda config, *, now: None)
        monkeypatch.setattr("jobmatch.ingest.runs.posting_age_cutoff", lambda config, *, now: None)


@pytest.fixture(autouse=True, scope="session")
def block_outbound_network() -> Iterator[None]:
    """Block all non-localhost, non-Unix outbound socket connections during tests."""
    orig_connect: Callable[[socket.socket, tuple[object, ...] | str | bytes], None] = socket.socket.connect
    orig_connect_ex: Callable[[socket.socket, tuple[object, ...] | str | bytes], int] = socket.socket.connect_ex
    orig_sendto = socket.socket.sendto

    def guarded_connect(self: socket.socket, address: tuple[object, ...] | str | bytes) -> None:
        if not _is_allowed_address(self.family, address):
            raise NetworkBlockedError(f"Outbound network connection blocked in tests: {address!r}")
        orig_connect(self, address)

    def guarded_connect_ex(self: socket.socket, address: tuple[object, ...] | str | bytes) -> int:
        if not _is_allowed_address(self.family, address):
            raise NetworkBlockedError(f"Outbound network connection blocked in tests: {address!r}")
        return orig_connect_ex(self, address)

    def guarded_sendto(
        self: socket.socket,
        data: bytes,
        address: tuple[object, ...] | str | bytes,
    ) -> int:
        if not _is_allowed_address(self.family, address):
            raise NetworkBlockedError(f"Outbound UDP send blocked in tests: {address!r}")
        return orig_sendto(self, data, address)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(socket.socket, "connect", guarded_connect)
        mp.setattr(socket.socket, "connect_ex", guarded_connect_ex)
        mp.setattr(socket.socket, "sendto", guarded_sendto)
        yield


def require_db_env() -> bool:
    """Return True when JOBMATCH_REQUIRE_DB=1 is set in the environment."""
    return os.environ.get("JOBMATCH_REQUIRE_DB") == "1"


def replace_database_name(database_url: str, db_name: str) -> str:
    """Return a copy of database_url targeting a different database name."""
    if not _SAFE_DB_NAME_RE.match(db_name):
        raise ValueError(f"Unsafe database identifier: {db_name!r}")
    return make_url(database_url).set(database=db_name).render_as_string(hide_password=False)


def _create_database(admin_url: str, db_name: str) -> str:
    if not _SAFE_DB_NAME_RE.match(db_name):
        raise ValueError(f"Unsafe database identifier: {db_name!r}")
    with psycopg.connect(admin_url, autocommit=True) as conn:
        conn.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(db_name)))
    return replace_database_name(admin_url, db_name)


def _drop_database(admin_url: str, db_name: str) -> None:
    if not _SAFE_DB_NAME_RE.match(db_name):
        raise ValueError(f"Unsafe database identifier: {db_name!r}")
    with psycopg.connect(admin_url, autocommit=True) as conn:
        conn.execute(
            "SELECT pg_terminate_backend(pid) FROM pg_stat_activity WHERE datname = %s AND pid <> pg_backend_pid()",
            (db_name,),
        )
        conn.execute(sql.SQL("DROP DATABASE IF EXISTS {}").format(sql.Identifier(db_name)))


def run_alembic_upgrade(target_url: str, revision: str = "head") -> None:
    """Run Alembic upgrade programmatically against target_url."""
    cfg = AlembicConfig(str(PROJECT_ROOT / "alembic.ini"))
    cfg.attributes["database_url"] = target_url
    alembic_command.upgrade(cfg, revision)


def run_alembic_downgrade(target_url: str, revision: str = "base") -> None:
    """Run Alembic downgrade programmatically against target_url."""
    cfg = AlembicConfig(str(PROJECT_ROOT / "alembic.ini"))
    cfg.attributes["database_url"] = target_url
    alembic_command.downgrade(cfg, revision)


@pytest.fixture(scope="session")
def db_base_url() -> str:
    """Resolve and verify reachability of DATABASE_URL; fail if JOBMATCH_REQUIRE_DB=1 else skip."""
    raw_url = os.environ.get("DATABASE_URL", "").strip()
    if not raw_url:
        msg = "DATABASE_URL is not set; database tests require a reachable Postgres instance."
        if require_db_env():
            pytest.fail(f"JOBMATCH_REQUIRE_DB=1 is set, but {msg}")
        pytest.skip(msg)

    try:
        with psycopg.connect(raw_url, connect_timeout=3) as conn:
            conn.execute("SELECT 1")
    except (psycopg.Error, OSError) as exc:
        safe_url = sanitize_database_url(raw_url)
        msg = f"Database at {safe_url} is unreachable: {exc}"
        if require_db_env():
            pytest.fail(f"JOBMATCH_REQUIRE_DB=1 is set, but {msg}")
        pytest.skip(msg)

    return raw_url


@pytest.fixture(scope="session")
def migrated_db_url(db_base_url: str) -> Iterator[str]:
    """Create a unique session-scoped database, migrate it to head, and drop it on teardown."""
    db_name = f"jm_test_{os.getpid()}_{uuid.uuid4().hex[:8]}"
    test_url = _create_database(db_base_url, db_name)
    try:
        run_alembic_upgrade(test_url, "head")
        yield test_url
    finally:
        _drop_database(db_base_url, db_name)


@pytest.fixture()
def db_conn(migrated_db_url: str) -> Iterator[Connection[TupleRow]]:
    """Provide an isolated database connection rolled back after each test."""
    conn = psycopg.connect(migrated_db_url, autocommit=False)
    try:
        yield conn
    finally:
        conn.rollback()
        conn.close()


def _truncate_public_tables(database_url: str) -> None:
    with psycopg.connect(database_url, autocommit=True) as conn:
        rows = conn.execute(
            """
            SELECT tablename
            FROM pg_tables
            WHERE schemaname = 'public' AND tablename <> 'alembic_version'
            ORDER BY tablename
            """
        ).fetchall()
        table_names = [row[0] for row in rows]
        if table_names:
            identifiers = sql.SQL(", ").join(sql.Identifier(name) for name in table_names)
            conn.execute(sql.SQL("TRUNCATE TABLE {} RESTART IDENTITY CASCADE").format(identifiers))


@pytest.fixture()
def db_pool(migrated_db_url: str) -> Iterator[ConnectionPool[Connection[TupleRow]]]:
    """Provide a connection pool against the migrated test DB, cleaning tables afterwards."""
    pool = create_pool(migrated_db_url, min_size=1, max_size=4, timeout=5.0)
    try:
        yield pool
    finally:
        pool.close(timeout=2.0)
        _truncate_public_tables(migrated_db_url)
