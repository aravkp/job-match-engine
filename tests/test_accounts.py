"""Erasure (DELETE /v1/me), export (GET /v1/me/export), the inactivity purge, and the /privacy page."""

from __future__ import annotations

import html
import json
import re
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import pytest
from fastapi.testclient import TestClient
from psycopg import Connection, sql
from psycopg.rows import TupleRow
from psycopg_pool import ConnectionPool

from jobmatch.api.main import create_app
from jobmatch.config import AccountsConfig
from jobmatch.ingest.seed import DeterministicFakeEncoder
from jobmatch.privacy.accounts import USER_DATA_TABLES, purge_inactive_accounts
from jobmatch.queue.schedule import trigger_ingest
from tests.test_api_service import _make_config, _seed_postings

PRIVACY_DOC = Path(__file__).resolve().parents[1] / "docs" / "PRIVACY.md"
# Columns an export leaves out on purpose: the owner link (implied) and the key hash (a credential).
OMITTED = {"users": {"key_hash"}, "messages": {"conversation_id"}}


@pytest.fixture()
def app_client(db_pool: ConnectionPool[Connection[TupleRow]], tmp_path: Path) -> Iterator[tuple[TestClient, list[int]]]:
    cfg = _make_config(tmp_path)
    encoder = DeterministicFakeEncoder(cfg.limits.embedding)
    posting_ids = _seed_postings(db_pool, encoder)
    app = create_app(config=cfg, pool=db_pool, encoder=encoder)
    with TestClient(app) as client:
        yield client, posting_ids


def _signup(client: TestClient) -> tuple[dict[str, str], UUID]:
    resp = client.post("/v1/users", json={"is_adult": True, "consent_version": "2026-12"})
    assert resp.status_code == 201
    return {"Authorization": f"Bearer {resp.json()['api_key']}"}, UUID(resp.json()["user_id"])


def _tables_reachable_from_users(conn: Connection[TupleRow]) -> set[str]:
    rows = conn.execute(
        """
        WITH RECURSIVE reach(table_name) AS (
            SELECT 'users'::text
            UNION
            SELECT c.conrelid::regclass::text
            FROM pg_constraint c
            JOIN reach r ON c.confrelid::regclass::text = r.table_name
            WHERE c.contype = 'f'
        )
        SELECT table_name FROM reach
        """
    ).fetchall()
    return {str(r[0]) for r in rows}


def _columns(conn: Connection[TupleRow], table: str) -> set[str]:
    rows = conn.execute(
        "SELECT column_name FROM information_schema.columns WHERE table_schema = 'public' AND table_name = %s",
        (table,),
    ).fetchall()
    return {str(r[0]) for r in rows}


def _fill_every_user_table(
    conn: Connection[TupleRow], user_id: UUID, posting_id: int, client: TestClient, headers: dict[str, str]
) -> None:
    """Create a row in every table tied to a user: through the API where a route exists, by SQL otherwise."""
    assert (
        client.put("/v1/profile", json={"skills": ["python"], "years_experience": 2}, headers=headers).status_code
        == 200
    )
    search = client.post("/v1/search", json={"query": "python", "k": 3}, headers=headers)
    assert search.status_code == 200
    search_id = search.json()["search_id"]
    conn.execute(
        "INSERT INTO feedback_events (user_id, posting_id, search_id, kind, rank) VALUES (%s, %s, %s, 'save', 1)",
        (user_id, posting_id, search_id),
    )
    row = conn.execute("INSERT INTO conversations (user_id) VALUES (%s) RETURNING id", (user_id,)).fetchone()
    assert row is not None
    conn.execute(
        "INSERT INTO messages (conversation_id, turn, role, content) VALUES (%s, 1, 'user', %s)",
        (row[0], json.dumps({"text": "SYNTHETIC python jobs in Pune"})),
    )
    conn.execute(
        "INSERT INTO user_memory (user_id, preferences) VALUES (%s, %s)",
        (user_id, json.dumps({"cities": {"value": ["Pune"], "message_id": 1}})),
    )


def _rows_for(conn: Connection[TupleRow], user_id: UUID) -> dict[str, int]:
    counts: dict[str, int] = {}
    for table in USER_DATA_TABLES:
        query: sql.Composable
        if table == "users":
            query = sql.SQL("SELECT count(*) FROM users WHERE id = %s")
        elif table == "messages":
            query = sql.SQL(
                "SELECT count(*) FROM messages m JOIN conversations c ON c.id = m.conversation_id WHERE c.user_id = %s"
            )
        else:
            query = sql.SQL("SELECT count(*) FROM {} WHERE user_id = %s").format(sql.Identifier(table))
        row = conn.execute(query, (user_id,)).fetchone()
        counts[table] = int(row[0]) if row is not None else 0
    return counts


def test_the_list_of_user_tables_matches_every_table_reachable_from_users(
    db_pool: ConnectionPool[Connection[TupleRow]],
) -> None:
    with db_pool.connection() as conn:
        assert _tables_reachable_from_users(conn) == set(USER_DATA_TABLES)
        on_delete = conn.execute(
            """
            SELECT c.conrelid::regclass::text, c.confdeltype
            FROM pg_constraint c
            WHERE c.contype = 'f' AND c.confrelid::regclass::text IN ('users', 'conversations')
            """
        ).fetchall()
    assert on_delete and all(kind == "c" for _, kind in on_delete)  # every link to a user cascades


def test_delete_me_removes_every_row_tied_to_the_user_and_export_returns_all_of_it(
    app_client: tuple[TestClient, list[int]], db_pool: ConnectionPool[Connection[TupleRow]]
) -> None:
    client, posting_ids = app_client
    headers_a, user_a = _signup(client)
    headers_b, user_b = _signup(client)
    with db_pool.connection() as conn:
        _fill_every_user_table(conn, user_a, posting_ids[0], client, headers_a)
        _fill_every_user_table(conn, user_b, posting_ids[0], client, headers_b)
        conn.commit()
        assert all(n >= 1 for n in _rows_for(conn, user_a).values())

    exported = client.get("/v1/me/export", headers=headers_a)
    assert exported.status_code == 200 and exported.headers["cache-control"] == "no-store"
    data: dict[str, Any] = exported.json()
    with db_pool.connection() as conn:
        expected_keys = {t: _columns(conn, t) - {"user_id"} - OMITTED.get(t, set()) for t in USER_DATA_TABLES}
    assert set(data["account"]) == expected_keys["users"] and data["account"]["id"] == str(user_a)
    assert "key_hash" not in json.dumps(data)
    assert set(data["profile"]) == expected_keys["profiles"] and data["profile"]["data"]["skills"] == ["python"]
    assert len(data["searches"]) == 1 and set(data["searches"][0]) == expected_keys["search_logs"]
    assert len(data["feedback"]) == 1 and set(data["feedback"][0]) == expected_keys["feedback_events"]
    (conversation,) = data["conversations"]
    assert set(conversation) == expected_keys["conversations"] | {"messages"}
    assert set(conversation["messages"][0]) == expected_keys["messages"]
    assert conversation["messages"][0]["content"]["text"] == "SYNTHETIC python jobs in Pune"
    assert set(data["memory"]) == expected_keys["user_memory"]
    assert data["memory"]["preferences"]["cities"]["value"] == ["Pune"]

    deleted = client.delete("/v1/me", headers=headers_a)
    assert deleted.status_code == 204
    assert "jm_api_key" in deleted.headers.get("set-cookie", "")

    with db_pool.connection() as conn:
        assert _rows_for(conn, user_a) == dict.fromkeys(USER_DATA_TABLES, 0)
        assert all(n >= 1 for n in _rows_for(conn, user_b).values())
    assert client.get("/v1/profile", headers=headers_a).status_code == 401
    assert client.get("/v1/profile", headers=headers_b).json()["profile"]["skills"] == ["python"]


def test_web_account_delete_needs_the_confirm_word_and_export_downloads_json(
    app_client: tuple[TestClient, list[int]], db_pool: ConnectionPool[Connection[TupleRow]]
) -> None:
    client, _ = app_client
    headers, user_id = _signup(client)
    client.cookies.set("jm_api_key", headers["Authorization"].removeprefix("Bearer "))
    client.post("/profile", data={"skills": "python"})

    export = client.post("/account/export")
    assert export.status_code == 200 and export.headers["content-disposition"].startswith("attachment")
    assert export.json()["profile"]["data"]["skills"] == ["python"]

    refused = client.post("/account/delete", data={"confirm": "yes"})
    assert refused.status_code == 422 and "Nothing was deleted" in refused.text
    with db_pool.connection() as conn:
        assert _rows_for(conn, user_id)["users"] == 1

    done = client.post("/account/delete", data={"confirm": "Delete"})
    assert done.status_code == 200 and "Your account is deleted" in done.text
    with db_pool.connection() as conn:
        assert _rows_for(conn, user_id) == dict.fromkeys(USER_DATA_TABLES, 0)


def _make_user(conn: Connection[TupleRow], last_active: datetime) -> UUID:
    row = conn.execute(
        "INSERT INTO users (key_hash, consent_version, consent_at, is_adult, last_active_at)"
        " VALUES (%s, 'v1', %s, true, %s) RETURNING id",
        (uuid4().bytes, last_active, last_active),
    ).fetchone()
    assert row is not None
    conn.execute("INSERT INTO profiles (user_id, data) VALUES (%s, '{}')", (row[0],))
    return UUID(str(row[0]))


def _alive(conn: Connection[TupleRow], ids: list[UUID]) -> list[bool]:
    return [conn.execute("SELECT 1 FROM users WHERE id = %s", (i,)).fetchone() is not None for i in ids]


def test_inactivity_purge_uses_the_injected_clock_and_days_from_config(db_conn: Connection[TupleRow]) -> None:
    now = datetime(2026, 12, 21, 3, 0, tzinfo=UTC)
    ages = [181, 180, 179, 1]
    ids = [_make_user(db_conn, now - timedelta(days=d, seconds=1 if d == 180 else 0)) for d in ages]

    purged = purge_inactive_accounts(db_conn, now=now, config=AccountsConfig(inactive_purge_days=180))

    assert purged == 2
    assert _alive(db_conn, ids) == [False, False, True, True]
    assert db_conn.execute("SELECT count(*) FROM profiles WHERE user_id = ANY(%s)", (ids[:2],)).fetchone() == (0,)

    assert purge_inactive_accounts(db_conn, now=now, config=AccountsConfig(inactive_purge_days=30)) == 1
    assert _alive(db_conn, ids) == [False, False, False, True]


def test_inactivity_purge_works_through_batches(db_conn: Connection[TupleRow]) -> None:
    now = datetime(2026, 12, 21, tzinfo=UTC)
    ids = [_make_user(db_conn, now - timedelta(days=400)) for _ in range(5)]
    purged = purge_inactive_accounts(
        db_conn, now=now, config=AccountsConfig(inactive_purge_days=180, purge_batch_size=2)
    )
    assert purged == 5 and _alive(db_conn, ids) == [False] * 5


def test_default_purge_days_come_from_config_limits() -> None:
    from jobmatch.config import load_limits

    assert load_limits().accounts.inactive_purge_days == 180


def test_the_daily_worker_run_purges_inactive_accounts_with_its_clock(
    db_pool: ConnectionPool[Connection[TupleRow]],
) -> None:
    now = datetime(2027, 7, 1, 1, 17, tzinfo=UTC)
    with db_pool.connection() as conn:
        stale = _make_user(conn, now - timedelta(days=200))
        fresh = _make_user(conn, now - timedelta(days=10))
        conn.commit()

    result = trigger_ingest(db_pool, boards=[], clock=lambda: now)

    assert result.inactive_accounts_purged == 1
    with db_pool.connection() as conn:
        assert _alive(conn, [stale, fresh]) == [False, True]


# ---------- /privacy ----------


def _what_we_store_rows() -> list[list[str]]:
    text = PRIVACY_DOC.read_text(encoding="utf-8")
    section = text.split("## What we store", 1)[1].split("\n## ", 1)[0]
    rows = [line for line in section.splitlines() if line.startswith("|") and not line.startswith("|---")]
    return [[cell.strip().replace("**", "") for cell in row.strip("|").split("|")] for row in rows[1:]]


def test_privacy_page_matches_docs_privacy_md(app_client: tuple[TestClient, list[int]]) -> None:
    client, _ = app_client
    page = client.get("/privacy")
    assert page.status_code == 200
    text = " ".join(re.sub(r"<[^>]+>", " ", html.unescape(page.text)).split())

    rows = _what_we_store_rows()
    assert len(rows) == 6
    for row in rows:
        for cell in row:
            assert cell in text, cell

    doc = PRIVACY_DOC.read_text(encoding="utf-8")
    signup_text = doc.split("Sign-up:\n> ", 1)[1].split("\n", 1)[0]
    assistant_text = doc.split("Assistant opt-in (separate):\n> ", 1)[1].split("\n", 1)[0]
    assert signup_text in text
    assert assistant_text in text
    assert "There is no email or name, so a lost key cannot be recovered." in text
    assert "emails, phone numbers, web profile links, Aadhaar-like and PAN-like numbers" in text
    assert "pattern-based and will miss things such as names" in text  # the limits of redaction
    assert "Requests about your data" in text
    assert "Those searches are not stored" in text
    assert "github.com" not in text


def test_every_page_links_to_privacy(app_client: tuple[TestClient, list[int]]) -> None:
    client, _ = app_client
    for path in ("/", "/signup", "/signin", "/privacy"):
        assert 'href="/privacy"' in client.get(path).text
