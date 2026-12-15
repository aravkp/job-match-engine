"""Tests comparing the Alembic migration against db/schema.sql and testing downgrade."""

from __future__ import annotations

import os
import uuid
from dataclasses import dataclass
from pathlib import Path

import psycopg

from tests.conftest import (
    _create_database,
    _drop_database,
    run_alembic_downgrade,
    run_alembic_upgrade,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCHEMA_SQL_PATH = PROJECT_ROOT / "db" / "schema.sql"


@dataclass(frozen=True)
class SchemaSnapshot:
    tables: tuple[str, ...]
    columns: tuple[tuple[str, str, str, bool, str | None, str], ...]
    indexes: tuple[tuple[str, str, bool, bool, str], ...]
    constraints: tuple[tuple[str, str, str, str], ...]
    functions: tuple[tuple[str, str, str, str, str, str, bool], ...]
    extensions: tuple[str, ...]


def _split_sql_statements(sql_text: str) -> list[str]:
    """Split a plain SQL script into individual statements, preserving $$ function bodies."""
    statements: list[str] = []
    buf: list[str] = []
    in_dollar_quote = False

    for line in sql_text.splitlines():
        stripped = line.strip()
        if not in_dollar_quote and (not stripped or stripped.startswith("--")):
            continue
        if "$$" in line:
            count = line.count("$$")
            if count % 2 == 1:
                in_dollar_quote = not in_dollar_quote
        buf.append(line)
        if not in_dollar_quote and ";" in line:
            # Strip trailing inline comments when checking statement terminator.
            code_part = line.split("--", 1)[0].rstrip()
            if code_part.endswith(";"):
                statements.append("\n".join(buf))
                buf = []

    if buf:
        leftover = "\n".join(buf).strip()
        if leftover:
            statements.append(leftover)
    return statements


def _snapshot_schema(database_url: str) -> SchemaSnapshot:
    with psycopg.connect(database_url) as conn:
        tables = tuple(
            row[0]
            for row in conn.execute(
                """
                SELECT c.relname
                FROM pg_class c
                JOIN pg_namespace n ON n.oid = c.relnamespace
                WHERE n.nspname = 'public'
                  AND c.relkind = 'r'
                  AND c.relname <> 'alembic_version'
                ORDER BY c.relname
                """
            ).fetchall()
        )

        columns = tuple(
            (str(r[0]), str(r[1]), str(r[2]), bool(r[3]), str(r[4]) if r[4] is not None else None, str(r[5]))
            for r in conn.execute(
                """
                SELECT c.relname,
                       a.attname,
                       format_type(a.atttypid, a.atttypmod),
                       a.attnotnull,
                       pg_get_expr(d.adbin, d.adrelid),
                       a.attgenerated::text
                FROM pg_attribute a
                JOIN pg_class c ON c.oid = a.attrelid
                JOIN pg_namespace n ON n.oid = c.relnamespace
                LEFT JOIN pg_attrdef d ON d.adrelid = a.attrelid AND d.adnum = a.attnum
                WHERE n.nspname = 'public'
                  AND c.relkind = 'r'
                  AND c.relname <> 'alembic_version'
                  AND a.attnum > 0
                  AND NOT a.attisdropped
                ORDER BY c.relname, a.attnum
                """
            ).fetchall()
        )

        indexes = tuple(
            (str(r[0]), str(r[1]), bool(r[2]), bool(r[3]), str(r[4]))
            for r in conn.execute(
                """
                SELECT t.relname,
                       idx.relname,
                       i.indisunique,
                       i.indisprimary,
                       pg_get_indexdef(i.indexrelid)
                FROM pg_index i
                JOIN pg_class idx ON idx.oid = i.indexrelid
                JOIN pg_class t ON t.oid = i.indrelid
                JOIN pg_namespace n ON n.oid = t.relnamespace
                WHERE n.nspname = 'public'
                  AND t.relname <> 'alembic_version'
                ORDER BY t.relname, idx.relname
                """
            ).fetchall()
        )

        constraints = tuple(
            (str(r[0]), str(r[1]), str(r[2]), str(r[3]))
            for r in conn.execute(
                """
                SELECT t.relname,
                       con.conname,
                       con.contype::text,
                       pg_get_constraintdef(con.oid)
                FROM pg_constraint con
                JOIN pg_class t ON t.oid = con.conrelid
                JOIN pg_namespace n ON n.oid = t.relnamespace
                WHERE n.nspname = 'public'
                  AND t.relname <> 'alembic_version'
                ORDER BY t.relname, con.conname
                """
            ).fetchall()
        )

        functions = tuple(
            (str(r[0]), str(r[1]), str(r[2]), str(r[3]), str(r[4]), str(r[5]), bool(r[6]))
            for r in conn.execute(
                """
                SELECT p.proname,
                       pg_get_function_identity_arguments(p.oid),
                       pg_get_function_result(p.oid),
                       p.prosrc,
                       p.provolatile::text,
                       p.proparallel::text,
                       p.proisstrict
                FROM pg_proc p
                JOIN pg_namespace n ON n.oid = p.pronamespace
                WHERE n.nspname = 'public'
                  AND NOT EXISTS (
                      SELECT 1
                      FROM pg_depend d
                      WHERE d.objid = p.oid
                        AND d.deptype = 'e'
                  )
                ORDER BY p.proname, pg_get_function_identity_arguments(p.oid)
                """
            ).fetchall()
        )

        extensions = tuple(
            row[0] for row in conn.execute("SELECT extname FROM pg_extension ORDER BY extname").fetchall()
        )

    return SchemaSnapshot(
        tables=tables,
        columns=columns,
        indexes=indexes,
        constraints=constraints,
        functions=functions,
        extensions=extensions,
    )


def test_migrated_schema_matches_schema_sql_exactly(db_base_url: str, migrated_db_url: str) -> None:
    ref_db_name = f"jm_ref_{os.getpid()}_{uuid.uuid4().hex[:8]}"
    ref_url = _create_database(db_base_url, ref_db_name)
    try:
        statements = _split_sql_statements(SCHEMA_SQL_PATH.read_text(encoding="utf-8"))
        with psycopg.connect(ref_url, autocommit=True) as conn:
            for stmt in statements:
                conn.execute(stmt)

        migrated = _snapshot_schema(migrated_db_url)
        reference = _snapshot_schema(ref_url)

        assert migrated.tables == reference.tables
        assert len(migrated.tables) == 17
        assert migrated.columns == reference.columns
        assert migrated.indexes == reference.indexes
        assert migrated.constraints == reference.constraints
        assert migrated.functions == reference.functions
        assert migrated.extensions == reference.extensions
    finally:
        _drop_database(db_base_url, ref_db_name)


def test_alembic_upgrade_downgrade_upgrade_drops_and_recreates_everything(db_base_url: str) -> None:
    cycle_db_name = f"jm_cycle_{os.getpid()}_{uuid.uuid4().hex[:8]}"
    cycle_url = _create_database(db_base_url, cycle_db_name)
    try:
        run_alembic_upgrade(cycle_url, "head")
        after_up = _snapshot_schema(cycle_url)
        assert len(after_up.tables) == 17
        assert "vector" in after_up.extensions
        assert len(after_up.functions) == 1

        run_alembic_downgrade(cycle_url, "base")
        after_down = _snapshot_schema(cycle_url)
        assert after_down.tables == ()
        assert after_down.columns == ()
        assert after_down.indexes == ()
        assert after_down.constraints == ()
        assert after_down.functions == ()
        assert "vector" not in after_down.extensions

        run_alembic_upgrade(cycle_url, "head")
        after_reup = _snapshot_schema(cycle_url)
        assert after_reup == after_up
    finally:
        _drop_database(db_base_url, cycle_db_name)
