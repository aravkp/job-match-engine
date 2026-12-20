"""Tests for eval/pool.py, blind pooling, unjudged, judged@10, and temp-DB isolation."""

from __future__ import annotations

import csv
import hashlib
import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import psycopg
import pytest
from numpy.typing import NDArray
from psycopg import Connection
from psycopg.rows import TupleRow
from psycopg_pool import ConnectionPool
from typer.testing import CliRunner

from eval.pool import (
    DEFAULT_QUERIES_PATH,
    RETRIEVAL_SYSTEMS,
    Bm25Corpus,
    MissingQueriesError,
    build_pools,
    compute_judged_at_10,
    load_qrels,
    load_queries,
    read_pool_file,
    resolve_eval_reranker,
)
from eval.snapshot import load_snapshot, temporary_eval_database
from jobmatch.cli import app
from jobmatch.config import load_limits
from jobmatch.ingest.seed import DeterministicFakeEncoder
from jobmatch.models.profile import Profile
from jobmatch.models.search import Filters, SearchResponse
from jobmatch.search.rerank import NoopReranker
from jobmatch.search.service import SearchMode, SearchService
from tests.fixtures.eval_smoke.generate import SMOKE_DIR, build_smoke_snapshot

runner = CliRunner()


def test_eval_pool_stops_when_queries_yaml_missing(tmp_path: Path) -> None:
    if not DEFAULT_QUERIES_PATH.exists():
        cli_default = runner.invoke(app, ["eval", "pool"])
        assert cli_default.exit_code == 1
        assert "eval/queries.yaml is missing: the author writes the queries before seeing any results" in (
            cli_default.output
        )

    missing_custom = tmp_path / "queries.yaml"
    with pytest.raises(MissingQueriesError, match="the author writes the queries before seeing any results"):
        load_queries(missing_custom)


def test_smoke_corpus_pool_union_hybrid_sample_reproducible_and_blind(
    migrated_db_url: str,
    tmp_path: Path,
) -> None:
    snap_dir = tmp_path / "snap"
    parquet_path, manifest_path, _ = build_smoke_snapshot(snap_dir)

    pool_a = tmp_path / "pool_seed42_a.jsonl"
    pool_b = tmp_path / "pool_seed42_b.jsonl"
    pool_c = tmp_path / "pool_seed99.jsonl"

    res_a = runner.invoke(
        app,
        [
            "eval",
            "pool",
            "--queries",
            str(SMOKE_DIR / "queries.yaml"),
            "--snapshot",
            str(parquet_path),
            "--manifest",
            str(manifest_path),
            "--out",
            str(pool_a),
            "--seed",
            "42",
            "--split",
            "dev",
            "--database-url",
            migrated_db_url,
        ],
    )
    assert res_a.exit_code == 0, res_a.output

    summary_b = build_pools(
        server_database_url=migrated_db_url,
        queries_path=SMOKE_DIR / "queries.yaml",
        parquet_path=parquet_path,
        manifest_path=manifest_path,
        out_path=pool_b,
        seed=42,
        split="dev",
    )
    build_pools(
        server_database_url=migrated_db_url,
        queries_path=SMOKE_DIR / "queries.yaml",
        parquet_path=parquet_path,
        manifest_path=manifest_path,
        out_path=pool_c,
        seed=99,
        split="dev",
    )

    assert pool_a.read_bytes() == pool_b.read_bytes()
    assert pool_a.read_bytes() != pool_c.read_bytes()

    # Pool file must never record system names, ranks, or scores.
    raw_pool_text = pool_a.read_text(encoding="utf-8")
    for forbidden in (*RETRIEVAL_SYSTEMS, "fulltext", '"system"', '"rank"', '"score"', "SYNTHETIC"):
        assert forbidden not in raw_pool_text

    for line in raw_pool_text.splitlines():
        record = json.loads(line)
        assert set(record.keys()) == {"query_id", "posting_id"}

    # Independently verify each query's pool equals union(top10 across systems) + 3 hybrid ranks 11-50, deduplicated.
    entries_a = read_pool_file(pool_a)
    assert len(entries_a) == summary_b.total_pairs

    by_query: dict[str, list[int]] = {}
    for entry in entries_a:
        by_query.setdefault(entry.query_id, []).append(entry.posting_id)

    queries = load_queries(SMOKE_DIR / "queries.yaml", split="dev")
    snapshot = load_snapshot(parquet_path=parquet_path, manifest_path=manifest_path)
    bm25 = Bm25Corpus(snapshot.postings)
    service = SearchService(encoder=DeterministicFakeEncoder(load_limits().embedding), reranker=NoopReranker())
    rerank_service = SearchService(
        encoder=DeterministicFakeEncoder(load_limits().embedding), reranker=resolve_eval_reranker(snapshot)
    )

    shuffled_differs = False
    with temporary_eval_database(migrated_db_url, snapshot) as eval_db, eval_db.pool.connection() as conn:
        for query in queries:
            pool_list = by_query[query.id]
            assert len(pool_list) == len(set(pool_list)), f"Duplicate posting_id in pool for {query.id}"
            if pool_list != sorted(pool_list):
                shuffled_differs = True

            pool_set = set(pool_list)
            fts_top10 = [
                r.posting_id
                for r in service.search(
                    conn, query=query.query, profile=query.profile, filters=query.filters, k=10, mode="fulltext"
                ).results
            ]
            bm25_top10 = bm25.search(query.effective_query_text(), filters=query.filters, k=10)
            vec_top10 = [
                r.posting_id
                for r in service.search(
                    conn,
                    query=query.query,
                    profile=query.profile,
                    filters=query.filters,
                    k=10,
                    exact_vector=True,
                    mode="vector",
                ).results
            ]
            hybrid_top50 = [
                r.posting_id
                for r in service.search(
                    conn,
                    query=query.query,
                    profile=query.profile,
                    filters=query.filters,
                    k=50,
                    exact_vector=True,
                    mode="hybrid",
                ).results
            ]

            rerank_top10 = [
                r.posting_id
                for r in rerank_service.search(
                    conn,
                    query=query.query,
                    profile=query.profile,
                    filters=query.filters,
                    k=10,
                    exact_vector=True,
                    mode="hybrid",
                ).results
            ]

            top10_union = (
                set(fts_top10) | set(bm25_top10) | set(vec_top10) | set(hybrid_top50[:10]) | set(rerank_top10)
            )
            hybrid_11_50 = set(hybrid_top50[10:50])

            assert top10_union.issubset(pool_set)
            extra = pool_set - top10_union
            assert len(extra) == 3, f"Expected 3 sampled hybrid 11-50 postings for {query.id}, got {len(extra)}"
            assert extra.issubset(hybrid_11_50)

    assert shuffled_differs


def test_eval_ranks_through_search_service_on_temp_db_never_live(
    db_pool: ConnectionPool[Connection[TupleRow]],
    migrated_db_url: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Insert a live sentinel posting directly into migrated_db_url that is NOT in the snapshot.
    sentinel_title = "UniqueSentinelRole99999"
    with db_pool.connection() as live_conn, live_conn.transaction():
        src_row = live_conn.execute(
            "INSERT INTO sources (kind, board_token, display_name) "
            "VALUES ('greenhouse', 'live-only', 'Live') RETURNING id"
        ).fetchone()
        assert src_row is not None
        live_conn.execute(
            """
            INSERT INTO postings (
                source_id, external_id, url, title, company, company_norm,
                description, content_hash, status
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, 'active')
            """,
            (
                int(src_row[0]),
                "sentinel-99999",
                "https://example.invalid/sentinel",
                sentinel_title,
                "Examplecorp",
                "examplecorp",
                "SYNTHETIC python pytorch sql c++ sentinel posting that must never leak into eval.",
                hashlib.sha256(b"sentinel-99999").digest(),
            ),
        )

    snap_dir = tmp_path / "snap"
    parquet_path, manifest_path, _ = build_smoke_snapshot(snap_dir)

    seen_db_names: set[str] = set()
    seen_modes: set[str] = set()
    orig_search = SearchService.search

    def spy_search(
        self: SearchService,
        conn: Connection[TupleRow],
        *,
        query: str | None = None,
        profile: Profile | None = None,
        profile_text: str | None = None,
        filters: Filters | None = None,
        k: int = 10,
        debug: bool = False,
        exact_vector: bool = False,
        query_vector: Sequence[float] | NDArray[np.float32] | None = None,
        mode: SearchMode = "hybrid",
    ) -> SearchResponse:
        row = conn.execute("SELECT current_database(), count(*) FROM postings").fetchone()
        assert row is not None
        seen_db_names.add(str(row[0]))
        assert int(row[1]) == 200
        sentinel_hit = conn.execute("SELECT count(*) FROM postings WHERE title = %s", (sentinel_title,)).fetchone()
        assert sentinel_hit == (0,)
        seen_modes.add(mode)
        return orig_search(
            self,
            conn,
            query=query,
            profile=profile,
            profile_text=profile_text,
            filters=filters,
            k=k,
            debug=debug,
            exact_vector=exact_vector,
            query_vector=query_vector,
            mode=mode,
        )

    monkeypatch.setattr(SearchService, "search", spy_search)

    pool_path = tmp_path / "pool.jsonl"
    build_pools(
        server_database_url=migrated_db_url,
        queries_path=SMOKE_DIR / "queries.yaml",
        parquet_path=parquet_path,
        manifest_path=manifest_path,
        out_path=pool_path,
        seed=42,
        split="dev",
    )

    assert len(seen_db_names) == 1
    temp_db_name = next(iter(seen_db_names))
    assert temp_db_name.startswith("jm_eval_")
    assert seen_modes == {"fulltext", "vector", "hybrid"}

    # Confirm the temporary database was dropped cleanly.
    with psycopg.connect(migrated_db_url) as check_conn:
        exists = check_conn.execute("SELECT 1 FROM pg_database WHERE datname = %s", (temp_db_name,)).fetchone()
        assert exists is None


def test_eval_unjudged_and_judged_at_10_on_smoke_corpus(
    migrated_db_url: str,
    tmp_path: Path,
) -> None:
    snap_dir = tmp_path / "snap"
    parquet_path, manifest_path, _ = build_smoke_snapshot(snap_dir)

    reports = compute_judged_at_10(
        server_database_url=migrated_db_url,
        queries_path=SMOKE_DIR / "queries.yaml",
        qrels_path=SMOKE_DIR / "qrels.csv",
        parquet_path=parquet_path,
        manifest_path=manifest_path,
        split="dev",
    )
    assert set(reports.keys()) == set(RETRIEVAL_SYSTEMS)
    for sys_name, report in reports.items():
        assert report.query_count == 8
        assert report.total_top10 > 0
        assert 0.0 <= report.judged_at_10 <= 1.0
        expected_total_unjudged = sum(len(q.unjudged_posting_ids) for q in report.per_query)
        assert len(report.unjudged) == expected_total_unjudged
        assert report.total_judged + expected_total_unjudged == report.total_top10, sys_name

    # Remove one query's qrels so unjudged listings and --min-judged threshold failure are exercised deterministically.
    partial_qrels = tmp_path / "partial_qrels.csv"
    orig_qrels = load_qrels(SMOKE_DIR / "qrels.csv")
    kept_qrels = [row for row in orig_qrels if row.query_id != "sq_p01"]
    with partial_qrels.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["query_id", "posting_id", "grade", "labelled_at", "round", "grader"],
            lineterminator="\n",
        )
        writer.writeheader()
        for row in kept_qrels:
            writer.writerow(row.model_dump())

    unjudged_out = tmp_path / "unjudged.jsonl"
    cli_ok = runner.invoke(
        app,
        [
            "eval",
            "unjudged",
            "--system",
            "bm25",
            "--queries",
            str(SMOKE_DIR / "queries.yaml"),
            "--qrels",
            str(partial_qrels),
            "--snapshot",
            str(parquet_path),
            "--manifest",
            str(manifest_path),
            "--split",
            "dev",
            "--out",
            str(unjudged_out),
            "--database-url",
            migrated_db_url,
        ],
    )
    assert cli_ok.exit_code == 0, cli_ok.output
    assert "system=bm25" in cli_ok.output
    assert "judged@10=" in cli_ok.output
    assert "sq_p01\t" in cli_ok.output

    unjudged_entries = read_pool_file(unjudged_out)
    sq_p01_unjudged = [e for e in unjudged_entries if e.query_id == "sq_p01"]
    assert len(sq_p01_unjudged) == 10
    unjudged_raw = unjudged_out.read_text(encoding="utf-8")
    assert '"system"' not in unjudged_raw
    assert '"rank"' not in unjudged_raw
    assert '"score"' not in unjudged_raw

    cli_fail = runner.invoke(
        app,
        [
            "eval",
            "unjudged",
            "--system",
            "bm25",
            "--queries",
            str(SMOKE_DIR / "queries.yaml"),
            "--qrels",
            str(partial_qrels),
            "--snapshot",
            str(parquet_path),
            "--manifest",
            str(manifest_path),
            "--split",
            "dev",
            "--min-judged",
            "0.95",
            "--database-url",
            migrated_db_url,
        ],
    )
    assert cli_fail.exit_code == 1
    assert "label these postings" in cli_fail.output

    # Without --system, `jobmatch eval unjudged` reports judged@10 for every v0 system.
    cli_all = runner.invoke(
        app,
        [
            "eval",
            "unjudged",
            "--queries",
            str(SMOKE_DIR / "queries.yaml"),
            "--qrels",
            str(SMOKE_DIR / "qrels.csv"),
            "--snapshot",
            str(parquet_path),
            "--manifest",
            str(manifest_path),
            "--split",
            "dev",
            "--database-url",
            migrated_db_url,
        ],
    )
    assert cli_all.exit_code == 0, cli_all.output
    for sys_name in RETRIEVAL_SYSTEMS:
        assert f"system={sys_name} " in cli_all.output


def test_bm25_corpus_norm_tech_and_filters_on_smoke_snapshot(tmp_path: Path) -> None:
    parquet_path, manifest_path, _ = build_smoke_snapshot(tmp_path / "snap")
    snapshot = load_snapshot(parquet_path=parquet_path, manifest_path=manifest_path)
    bm25 = Bm25Corpus(snapshot.postings)

    cpp_hits = bm25.search("C++ systems engineer", k=5)
    csharp_hits = bm25.search("C# .NET microservices", k=5)
    fsharp_hits = bm25.search("F# functional backend", k=5)
    assert cpp_hits and csharp_hits and fsharp_hits
    assert set(cpp_hits).isdisjoint(set(csharp_hits))
    assert set(cpp_hits).isdisjoint(set(fsharp_hits))

    in_only = bm25.search(
        "Python PyTorch SQL ML engineer",
        filters=Filters(apply_from="IN", include_unknown=False),
        k=20,
    )
    postings_by_id = {p.posting_id: p for p in snapshot.postings}
    for pid in in_only:
        elig = postings_by_id[pid].eligible_countries or []
        assert "IN" in elig or "*" in elig
