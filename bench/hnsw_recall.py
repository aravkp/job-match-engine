"""HNSW recall@100 against exact search, at several ef_search values, with and without a ~25% filter.

The exact baseline orders by distance + 0.0, which no HNSW index can serve (see build_vector_search_sql), so it
scans every row. The approximate side forces the HNSW index (enable_seqscan and enable_sort off in its own
transaction): on a small table the planner would otherwise sort every row and the "HNSW" numbers would be exact
search measured twice. Every approximate query's plan is checked for the index, and the run fails if any plan
lacks it. Run against a seeded throwaway database; the real-corpus run is the author's (RELEASE-QUEUE.md).

    uv run python -m bench.hnsw_recall --database-url postgresql://...
"""

from __future__ import annotations

import argparse
import os
import statistics
import sys
from collections.abc import Sequence
from itertools import product
from pathlib import Path
from typing import Any, get_args

import numpy as np
import psycopg
from numpy.typing import NDArray
from psycopg import Connection, sql
from psycopg.rows import TupleRow

from bench._common import BENCH_QUERIES, DEFAULT_RESULTS_DIR, data_origin, host_description, write_results
from bench.explain.capture import collect_database_summary
from jobmatch.config import load_limits
from jobmatch.db.pool import set_hnsw_search_params
from jobmatch.embed.handler import format_halfvec_literal
from jobmatch.embed.onnx_encoder import TextEncoder
from jobmatch.ingest.seed import select_seed_encoder
from jobmatch.models.extraction import Seniority
from jobmatch.models.posting import RemoteType
from jobmatch.models.search import Filters
from jobmatch.search.filters import build_posting_filter_sql
from jobmatch.search.vector import build_vector_search_sql, vector_search

EF_SEARCH_VALUES: tuple[int, ...] = (40, 100, 200)
HNSW_INDEX_NAME = "posting_embeddings_m1_hnsw"
RECALL_K = 100
TARGET_FILTER_FRACTION = 0.25


class EmptyCorpusError(RuntimeError):
    """No active canonical postings with embeddings to measure against."""


class IndexNotUsedError(RuntimeError):
    """An approximate query ran without the HNSW index, so its recall would mean nothing."""


def hnsw_search_ids(
    conn: Connection[TupleRow],
    query_vector: Sequence[float] | NDArray[np.float32],
    *,
    filters: Filters | None,
    ef_search: int,
    limit: int,
) -> tuple[list[int], bool]:
    """Run the production vector query with the HNSW index forced; return ids and whether the plan used the index."""
    emb_cfg = load_limits().embedding
    query_sql, params = build_vector_search_sql(model_id=emb_cfg.model_id, dims=emb_cfg.dims, filters=filters)
    params = {**params, "qvec": format_halfvec_literal(query_vector), "n": limit}
    with conn.transaction():
        set_hnsw_search_params(conn, ef_search=ef_search, iterative_scan="strict_order")
        conn.execute("SET LOCAL enable_seqscan = off")
        conn.execute("SET LOCAL enable_sort = off")
        plan = "\n".join(str(r[0]) for r in conn.execute(sql.SQL("EXPLAIN ") + query_sql, params).fetchall())
        rows = conn.execute(query_sql, params).fetchall()
    return [int(r[0]) for r in rows], HNSW_INDEX_NAME in plan


def recall_at_k(approx: Sequence[int], exact: Sequence[int], k: int = RECALL_K) -> float:
    """Share of the exact top-k that the approximate top-k also returns.

    The denominator is the size of the exact top-k, which is smaller than k when fewer rows match.
    An empty exact list gives 1.0: there was nothing to find.
    """
    if k <= 0:
        raise ValueError("k must be > 0")
    truth = list(dict.fromkeys(exact))[:k]
    if not truth:
        return 1.0
    found = set(list(dict.fromkeys(approx))[:k])
    return sum(1 for pid in truth if pid in found) / len(truth)


def count_matching(conn: Connection[TupleRow], filters: Filters | None, *, model_id: int) -> int:
    clauses, params = build_posting_filter_sql(filters)
    where = sql.SQL(" AND ").join(
        [
            sql.SQL("e.model_id = {}").format(sql.Literal(model_id)),
            sql.SQL("p.status = 'active'"),
            sql.SQL("p.canonical_id IS NULL"),
            *clauses,
        ]
    )
    query = sql.SQL("SELECT count(*) FROM posting_embeddings e JOIN postings p ON p.id = e.posting_id WHERE {}").format(
        where
    )
    row = conn.execute(query, params).fetchone()
    return int(row[0]) if row is not None else 0


def candidate_filters() -> list[tuple[str, Filters]]:
    """Single-field filters a user could set; the sweep uses the one closest to 25% of the corpus."""
    out: list[tuple[str, Filters]] = []
    for remote, unknown in product(get_args(RemoteType), (False, True)):
        label = f"remote_types=[{remote}], include_unknown={unknown}"
        out.append((label, Filters(remote_types=[remote], include_unknown=unknown)))
    for level, unknown in product(get_args(Seniority), (False, True)):
        label = f"seniority=[{level}], include_unknown={unknown}"
        out.append((label, Filters(seniority=[level], include_unknown=unknown)))
    return out


def pick_quarter_filter(conn: Connection[TupleRow], *, model_id: int, total: int) -> tuple[str, Filters, float]:
    best: tuple[str, Filters, float] | None = None
    for label, flt in candidate_filters():
        fraction = count_matching(conn, flt, model_id=model_id) / total
        if fraction == 0.0:
            continue
        if best is None or abs(fraction - TARGET_FILTER_FRACTION) < abs(best[2] - TARGET_FILTER_FRACTION):
            best = (label, flt, fraction)
    if best is None:
        raise EmptyCorpusError("no single-field filter matches any posting")
    return best


def run_sweep(
    conn: Connection[TupleRow],
    *,
    encoder: TextEncoder,
    queries: Sequence[str] = BENCH_QUERIES,
    ef_values: Sequence[int] = EF_SEARCH_VALUES,
) -> dict[str, Any]:
    emb_cfg = load_limits().embedding
    summary = collect_database_summary(conn)
    conn.rollback()
    with conn.transaction():
        conn.execute("ANALYZE posting_embeddings")
        conn.execute("ANALYZE postings")
    total = count_matching(conn, None, model_id=emb_cfg.model_id)
    if total == 0:
        raise EmptyCorpusError(
            "No active postings with embeddings. Seed the throwaway database first: jobmatch dev seed --n 2000"
        )
    filter_label, quarter_filter, fraction = pick_quarter_filter(conn, model_id=emb_cfg.model_id, total=total)
    vectors = [encoder.encode_query(q) for q in queries]

    configs: list[dict[str, Any]] = []
    for filter_name, flt in (("none", None), ("~25%", quarter_filter)):
        exact_ids = [
            [h.posting_id for h in vector_search(conn, vec, filters=flt, limit=RECALL_K, exact=True).hits]
            for vec in vectors
        ]
        for ef in ef_values:
            recalls = []
            for vec, truth in zip(vectors, exact_ids, strict=True):
                approx, used_index = hnsw_search_ids(conn, vec, filters=flt, ef_search=ef, limit=RECALL_K)
                if not used_index:
                    raise IndexNotUsedError(f"ef_search={ef}, filter={filter_name}: plan did not use {HNSW_INDEX_NAME}")
                recalls.append(recall_at_k(approx, truth))
            configs.append(
                {
                    "ef_search": ef,
                    "filter": filter_name,
                    "mean_recall_at_100": round(statistics.fmean(recalls), 4),
                    "min_recall_at_100": round(min(recalls), 4),
                    "queries": len(recalls),
                }
            )

    return {
        "benchmark": "hnsw_recall",
        "data_origin": data_origin(summary.is_synthetic),
        "database": {
            "name": summary.database_name,
            "server_version": summary.server_version,
            "pgvector_version": summary.pgvector_version,
            "postings_total": summary.postings_total,
            "rows_searched": total,
        },
        "host": host_description(),
        "embedding_model_id": emb_cfg.model_id,
        "encoder": type(encoder).__name__,
        "k": RECALL_K,
        "iterative_scan": "strict_order",
        "approximate_side": f"production vector query with {HNSW_INDEX_NAME} forced "
        "(enable_seqscan, enable_sort = off); "
        "every plan checked for the index",
        "exact_baseline": "ORDER BY distance + 0.0 (no HNSW index can serve it; checked by EXPLAIN in tests)",
        "filter": {"label": filter_label, "fraction_of_rows": round(fraction, 4)},
        "query_count": len(vectors),
        "results": configs,
    }


def format_markdown(payload: dict[str, Any]) -> str:
    db = payload["database"]
    lines = [
        "# HNSW recall@100 against exact search",
        "",
        f"- Data: **{payload['data_origin']}**, {db['rows_searched']} searchable rows "
        f"({db['postings_total']} postings in total). Not a result about the real corpus.",
        f"- Database: {db['name']}, {db['server_version']}, pgvector {db['pgvector_version']}",
        f"- Host: {payload['host']['label']}",
        f"- Queries: {payload['query_count']} made-up searches, encoder {payload['encoder']}, "
        f"iterative_scan={payload['iterative_scan']}",
        f"- Filter: {payload['filter']['label']} (matches {payload['filter']['fraction_of_rows']:.0%} of rows)",
        f"- Approximate side: {payload['approximate_side']}",
        f"- Exact baseline: {payload['exact_baseline']}",
        "",
        "| ef_search | Filter | Mean recall@100 | Min recall@100 |",
        "|---:|---|---:|---:|",
    ]
    for row in payload["results"]:
        mean, low = row["mean_recall_at_100"], row["min_recall_at_100"]
        lines.append(f"| {row['ef_search']} | {row['filter']} | {mean:.4f} | {low:.4f} |")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None, *, encoder: TextEncoder | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--database-url", default=os.environ.get("DATABASE_URL", ""))
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    args = parser.parse_args(argv)
    if not str(args.database_url).strip():
        print("DATABASE_URL must be set or passed via --database-url", file=sys.stderr)
        return 2
    active_encoder = encoder if encoder is not None else select_seed_encoder(load_limits().embedding)[0]
    try:
        with psycopg.connect(args.database_url) as conn:
            payload = run_sweep(conn, encoder=active_encoder)
    except (EmptyCorpusError, IndexNotUsedError, psycopg.errors.UndefinedTable) as exc:
        print(f"Cannot run the HNSW recall sweep: {exc}", file=sys.stderr)
        return 1
    json_path, md_path = write_results(
        out_dir=args.out_dir, stem="hnsw_recall", payload=payload, markdown=format_markdown(payload)
    )
    print(format_markdown(payload))
    print(f"Wrote {json_path} and {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
