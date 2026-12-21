"""Tests for agent/memory.py and GET/DELETE /v1/memory (T27)."""

from __future__ import annotations

import json
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path

from fastapi.testclient import TestClient
from psycopg import Connection
from psycopg.rows import TupleRow
from psycopg_pool import ConnectionPool

from jobmatch.agent.memory import (
    append_assistant_message,
    append_user_message,
    clear_user_memory,
    create_conversation,
    get_user_memory,
    load_recent_turns,
    turns_to_llm_contents,
)
from jobmatch.agent.tools import PostgresPreferencesStore
from jobmatch.api.main import create_app
from jobmatch.config import AgentConfig, Settings, load_limits
from jobmatch.ingest.seed import DeterministicFakeEncoder
from jobmatch.llm.fake import FakeLLMClient, make_fake_tool_call_response
from tests.test_api_service import _make_config, _seed_postings


def _create_user(conn: Connection[TupleRow], *, agent_enabled: bool = True) -> uuid.UUID:
    row = conn.execute(
        "INSERT INTO users (key_hash, consent_version, consent_at, is_adult, agent_enabled)"
        " VALUES (%s, 'v1', now(), true, %s) RETURNING id",
        (uuid.uuid4().bytes, agent_enabled),
    ).fetchone()
    assert row is not None
    return uuid.UUID(str(row[0]))


def test_memory_keeps_only_configured_history_turns_as_plain_text(db_conn: Connection[TupleRow]) -> None:
    user_id = _create_user(db_conn)
    conv_id = create_conversation(db_conn, user_id)
    base_time = datetime(2026, 12, 21, 5, 0, tzinfo=UTC)

    for turn in range(1, 6):
        t = base_time + timedelta(minutes=turn)
        append_user_message(
            db_conn,
            conversation_id=conv_id,
            turn=turn,
            message=f"SYNTHETIC user turn {turn}",
            now=t,
        )
        # Also insert a tool row to confirm tool calls are never replayed in plain-text history.
        db_conn.execute(
            "INSERT INTO messages (conversation_id, turn, role, content, created_at) VALUES (%s, %s, 'tool', %s, %s)",
            (conv_id, turn, json.dumps({"tool": "search_jobs"}), t),
        )
        append_assistant_message(
            db_conn,
            conversation_id=conv_id,
            turn=turn,
            text=f"SYNTHETIC reply {turn}",
            cited_job_ids=[10 + turn],
            now=t,
        )

    cfg = load_limits().agent.model_copy(update={"history_turns": 2})
    turns = load_recent_turns(db_conn, conv_id, config=cfg)
    assert [t.turn for t in turns] == [4, 5]

    contents = turns_to_llm_contents(turns)
    assert len(contents) == 4
    assert [c.role for c in contents] == ["user", "model", "user", "model"]
    assert contents[0].parts is not None and contents[0].parts[0].text == "SYNTHETIC user turn 4"
    assert contents[1].parts is not None and "[Cited job IDs: 14]" in (contents[1].parts[0].text or "")
    assert all(
        part.function_call is None and part.function_response is None
        for content in contents
        for part in (content.parts or [])
    )

    mem = get_user_memory(db_conn, user_id, config=cfg)
    assert [t.turn for t in mem.turns] == [4, 5]
    assert mem.history_turns_limit == 2


def test_preferences_point_to_source_message_and_get_delete_memory_endpoints(
    db_pool: ConnectionPool[Connection[TupleRow]], tmp_path: Path
) -> None:
    base_cfg = _make_config(tmp_path)
    limits = base_cfg.limits.model_copy(
        update={"agent": AgentConfig.model_validate({**base_cfg.limits.agent.model_dump(), "history_turns": 2})}
    )
    cfg = base_cfg.model_copy(update={"limits": limits})
    encoder = DeterministicFakeEncoder(cfg.limits.embedding)
    posting_ids = _seed_postings(db_pool, encoder)

    fake_llm = FakeLLMClient(
        [
            make_fake_tool_call_response(
                [
                    ("search_jobs", {"query": "python"}, "s1"),
                    (
                        "update_preferences",
                        {
                            "patch": {"cities": ["Bengaluru"], "remote_types": ["remote"]},
                            "evidence": "remote in Bengaluru",
                        },
                        "u1",
                    ),
                ]
            ),
            make_fake_tool_call_response(
                [("final_answer", {"text": "Examplecorp in Bengaluru.", "cited_job_ids": [posting_ids[0]]}, "f1")]
            ),
        ],
        limits=limits,
        settings=Settings(_env_file=None),
    )

    app = create_app(config=cfg, pool=db_pool, encoder=encoder, llm_client=fake_llm)
    with TestClient(app) as client:
        signup = client.post("/v1/users", json={"is_adult": True, "consent_version": "v1"})
        assert signup.status_code == 201
        headers = {"Authorization": f"Bearer {signup.json()['api_key']}"}
        assert (
            client.post(
                "/v1/agent/opt-in",
                json={"not_in_eea_ch_uk": True, "is_adult": True, "accepted": True},
                headers=headers,
            ).status_code
            == 200
        )

        chat = client.post(
            "/v1/agent/chat",
            json={"message": "SYNTHETIC: find me remote in Bengaluru python jobs"},
            headers=headers,
        )
        assert chat.status_code == 200
        assert chat.json()["status"] == "answered"

        mem_resp = client.get("/v1/memory", headers=headers)
        assert mem_resp.status_code == 200
        mem_data = mem_resp.json()
        assert mem_data["history_turns_limit"] == 2
        assert len(mem_data["turns"]) == 1
        user_msg_id = mem_data["turns"][0]["user_message_id"]
        assert mem_data["preferences"]["cities"] == {"value": ["Bengaluru"], "message_id": user_msg_id}
        assert mem_data["preferences"]["remote_types"] == {"value": ["remote"], "message_id": user_msg_id}

        del_resp = client.delete("/v1/memory", headers=headers)
        assert del_resp.status_code == 204

        mem_after = client.get("/v1/memory", headers=headers)
        assert mem_after.status_code == 200
        assert mem_after.json()["preferences"] == {}
        assert mem_after.json()["turns"] == []


def test_clear_user_memory_only_clears_target_user(db_conn: Connection[TupleRow]) -> None:
    u1 = _create_user(db_conn)
    u2 = _create_user(db_conn)
    c1 = create_conversation(db_conn, u1)
    c2 = create_conversation(db_conn, u2)
    m1, _ = append_user_message(db_conn, conversation_id=c1, turn=1, message="SYNTHETIC u1")
    m2, _ = append_user_message(db_conn, conversation_id=c2, turn=1, message="SYNTHETIC u2")
    store = PostgresPreferencesStore(db_conn)
    store.save(u1, {"cities": {"value": ["Pune"], "message_id": m1}})
    store.save(u2, {"cities": {"value": ["Mumbai"], "message_id": m2}})

    clear_user_memory(db_conn, u1)

    assert get_user_memory(db_conn, u1).preferences == {}
    assert get_user_memory(db_conn, u1).turns == []
    assert get_user_memory(db_conn, u2).preferences["cities"].value == ["Mumbai"]
    assert len(get_user_memory(db_conn, u2).turns) == 1
