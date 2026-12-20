"""Tests for bench/hnsw_recall.py and bench/rerank_sweep.py (T19 part 2), on the throwaway database."""

from __future__ import annotations

import json
import platform
from collections.abc import Sequence
from pathlib import Path

import pytest
from psycopg import Connection
from psycopg.rows import TupleRow
from psycopg_pool import ConnectionPool

from bench import hnsw_recall, rerank_sweep
from bench._common import BENCH_QUERIES
from jobmatch.config import load_limits
from jobmatch.ingest.seed import DeterministicFakeEncoder, seed_dev_database
from jobmatch.search.rerank import RerankCandidate, RerankOutput
from jobmatch.search.vector import explain_vector_search


def test_recall_at_k_against_a_hand_example() -> None:
    exact = [1, 2, 3, 4]
    assert hnsw_recall.recall_at_k([1, 2, 3, 9], exact, k=4) == 0.75
    assert hnsw_recall.recall_at_k([4, 3, 2, 1], exact, k=4) == 1.0  # order inside the top k does not matter
    assert hnsw_recall.recall_at_k([9, 8, 7, 6], exact, k=4) == 0.0
    assert hnsw_recall.recall_at_k([1, 1, 1, 2], exact, k=4) == 0.5  # duplicates count once
    assert hnsw_recall.recall_at_k([1, 2, 3, 4, 5], exact, k=2) == 1.0  # only the top k of each side
    assert hnsw_recall.recall_at_k([5, 1], [1, 2, 3], k=100) == pytest.approx(1 / 3)  # fewer matches than k
    assert hnsw_recall.recall_at_k([], [], k=100) == 1.0
    with pytest.raises(ValueError):
        hnsw_recall.recall_at_k([1], [1], k=0)


def _seed(pool: ConnectionPool[Connection[TupleRow]], n: int = 240) -> DeterministicFakeEncoder:
    encoder = DeterministicFakeEncoder(load_limits().embedding)
    seed_dev_database(pool, n=n, encoder=encoder)
    return encoder


def test_exact_baseline_never_uses_the_hnsw_index_and_the_sweep_forces_it(
    db_pool: ConnectionPool[Connection[TupleRow]],
) -> None:
    encoder = _seed(db_pool)
    vec = encoder.encode_query("python backend engineer")
    with db_pool.connection() as conn:
        conn.execute("SET enable_seqscan = off")  # make the index as attractive as possible to the planner
        exact_plan = "\n".join(explain_vector_search(conn, vec, limit=100, exact=True))
        conn.execute("RESET enable_seqscan")
        assert hnsw_recall.HNSW_INDEX_NAME not in exact_plan
        ids, used_index = hnsw_recall.hnsw_search_ids(conn, vec, filters=None, ef_search=40, limit=100)
        assert used_index
        assert ids


def test_hnsw_recall_script_writes_results_naming_database_rows_version_and_made_up_data(
    db_pool: ConnectionPool[Connection[TupleRow]],
    migrated_db_url: str,
    tmp_path: Path,
) -> None:
    encoder = _seed(db_pool)
    rc = hnsw_recall.main(["--database-url", migrated_db_url, "--out-dir", str(tmp_path)], encoder=encoder)
    assert rc == 0
    [json_path] = tmp_path.glob("hnsw_recall-*.json")
    [md_path] = tmp_path.glob("hnsw_recall-*.md")
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["data_origin"] == "made-up data (SYNTHETIC)"
    assert payload["database"]["rows_searched"] > 0
    assert payload["database"]["pgvector_version"]
    assert payload["database"]["name"]
    combos = {(r["ef_search"], r["filter"]) for r in payload["results"]}
    assert combos == {(ef, f) for ef in (40, 100, 200) for f in ("none", "~25%")}
    assert all(0.0 <= r["mean_recall_at_100"] <= 1.0 for r in payload["results"])
    assert 0.0 < payload["filter"]["fraction_of_rows"] < 1.0
    assert "made-up data" in md_path.read_text(encoding="utf-8")


def test_hnsw_recall_script_refuses_an_empty_database(migrated_db_url: str, tmp_path: Path) -> None:
    rc = hnsw_recall.main(
        ["--database-url", migrated_db_url, "--out-dir", str(tmp_path)], encoder=DeterministicFakeEncoder()
    )
    assert rc == 1
    assert not list(tmp_path.iterdir())


class _ConstantReranker:
    def rerank(
        self, query: str, candidates: Sequence[RerankCandidate], *, timeout_ms: int
    ) -> tuple[list[RerankOutput], list[str]]:
        del query, timeout_ms
        return [RerankOutput(posting_id=c.posting_id, score=1.0) for c in candidates], []


def test_rerank_sweep_writes_results_naming_host_and_data_without_the_hostname(
    db_pool: ConnectionPool[Connection[TupleRow]],
    migrated_db_url: str,
    tmp_path: Path,
) -> None:
    encoder = _seed(db_pool)
    rc = rerank_sweep.main(
        ["--database-url", migrated_db_url, "--out-dir", str(tmp_path), "--repeats", "1"],
        encoder=encoder,
        reranker=_ConstantReranker(),
    )
    assert rc == 0
    [json_path] = tmp_path.glob("rerank_sweep-*.json")
    text = json_path.read_text(encoding="utf-8")
    payload = json.loads(text)
    assert [r["depth"] for r in payload["results"]] == [10, 20, 40]
    assert payload["data_origin"] == "made-up data (SYNTHETIC)"
    assert payload["host"]["cpu_count"] and payload["host"]["machine"] and payload["host"]["label"]
    assert all(r["searches"] == len(BENCH_QUERIES) for r in payload["results"])
    hostname = platform.node().split(".")[0]
    if len(hostname) > 3:
        assert hostname not in text
