"""The MCP server through the SDK's in-memory client, against the throwaway database."""

from __future__ import annotations

from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import pytest
from mcp import Client
from psycopg import Connection
from psycopg.rows import TupleRow
from psycopg_pool import ConnectionPool

from jobmatch.agent.tools import POSTING_DATA_CLOSE, POSTING_DATA_OPEN
from jobmatch.ingest.seed import DeterministicFakeEncoder
from jobmatch.mcp_server import EXPOSED_TOOLS, build_server, read_only_connections
from jobmatch.search.rerank import NoopReranker
from jobmatch.search.service import SearchService
from tests.test_api_service import _make_config, _seed_postings
from tests.test_profile_api import _row_counts

pytestmark = pytest.mark.anyio


@pytest.fixture()
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture()
def seeded(db_pool: ConnectionPool[Connection[TupleRow]], tmp_path: Path) -> tuple[list[int], SearchService]:
    cfg = _make_config(tmp_path)
    encoder = DeterministicFakeEncoder(cfg.limits.embedding)
    ids = _seed_postings(db_pool, encoder)
    return ids, SearchService(encoder=encoder, reranker=NoopReranker())


@pytest.fixture()
async def client(
    db_pool: ConnectionPool[Connection[TupleRow]], seeded: tuple[list[int], SearchService]
) -> AsyncIterator[Client]:
    server = build_server(read_only_connections(db_pool), seeded[1])
    async with Client(server) as c:
        yield c


def _structured(result: Any) -> dict[str, Any]:
    assert result.is_error is False, result.content
    data = result.structured_content
    assert isinstance(data, dict)
    return data.get("result", data) if set(data) == {"result"} else data


async def test_only_search_jobs_and_get_job_are_exposed_and_both_are_read_only(client: Client) -> None:
    tools = (await client.list_tools()).tools
    assert sorted(t.name for t in tools) == sorted(EXPOSED_TOOLS) == ["get_job", "search_jobs"]
    for tool in tools:
        assert tool.annotations is not None
        assert tool.annotations.read_only_hint is True
        assert tool.annotations.destructive_hint is False
        assert tool.annotations.open_world_hint is False
    search = next(t for t in tools if t.name == "search_jobs")
    assert set(search.input_schema["properties"]) == {"query", "filters", "k"}
    assert search.input_schema["required"] == ["query"]


async def test_search_jobs_returns_delimited_jobs_from_the_database(
    client: Client, seeded: tuple[list[int], SearchService], db_pool: ConnectionPool[Connection[TupleRow]]
) -> None:
    before = _row_counts(db_pool)
    data = _structured(await client.call_tool("search_jobs", {"query": "python fastapi engineer", "k": 3}))
    jobs = data["jobs"]
    assert 1 <= len(jobs) <= 3
    assert {job["id"] for job in jobs} <= set(seeded[0])
    for job in jobs:
        assert job["title"].startswith(POSTING_DATA_OPEN) and job["title"].endswith(POSTING_DATA_CLOSE)
        assert job["snippet"].startswith(POSTING_DATA_OPEN)
    filtered = _structured(
        await client.call_tool(
            "search_jobs", {"query": "engineer", "filters": {"countries": ["IN"], "include_unknown": False}}
        )
    )
    assert all(job["id"] in seeded[0] for job in filtered["jobs"])
    assert _row_counts(db_pool) == before  # nothing written, not even a search log


async def test_get_job_returns_one_posting_and_unknown_ids_are_tool_errors(
    client: Client, seeded: tuple[list[int], SearchService]
) -> None:
    first = seeded[0][0]
    data = _structured(await client.call_tool("get_job", {"id": first}))
    (job,) = data["jobs"]
    assert job["id"] == first and job["text"].startswith(POSTING_DATA_OPEN) and job["apply_url"]

    missing = await client.call_tool("get_job", {"id": 987654321})
    assert missing.is_error is True and "No active job" in str(missing.content)
    bad = await client.call_tool("search_jobs", {"query": ""})
    assert bad.is_error is True


async def test_tool_calls_run_on_a_read_only_connection(
    db_pool: ConnectionPool[Connection[TupleRow]],
    seeded: tuple[list[int], SearchService],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Even a tool that tried to write would be refused by Postgres."""

    def writing_search(self: SearchService, conn: Connection[TupleRow], **kwargs: Any) -> Any:
        conn.execute("INSERT INTO sources (kind, board_token, display_name) VALUES ('x', 'mcp-write', 'x')")
        raise AssertionError("the write should have been refused")

    monkeypatch.setattr(SearchService, "search", writing_search)
    server = build_server(read_only_connections(db_pool), seeded[1])
    async with Client(server) as c:
        result = await c.call_tool("search_jobs", {"query": "python"})
    assert result.is_error is True and "ReadOnlySqlTransaction" in str(result.content)
    with db_pool.connection() as conn:
        assert conn.execute("SELECT count(*) FROM sources WHERE board_token = 'mcp-write'").fetchone() == (0,)
        assert conn.read_only is False or conn.read_only is None  # the pooled connection is put back as it was
