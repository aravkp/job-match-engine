"""Cross-encoder rerank depth against latency: depth 10, 20 and 40 through the real search service.

Runs hybrid search for made-up queries on a seeded throwaway database with the pinned ONNX reranker and records the
rerank stage and total latency (p50, p95) per depth. The result names the host (OS, chip, cores; never its
hostname) and the data. The real-host sweep on the deployment VM is the author's (RELEASE-QUEUE.md).

    uv run python -m bench.rerank_sweep --database-url postgresql://...
"""

from __future__ import annotations

import argparse
import os
import statistics
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import psycopg
from psycopg import Connection
from psycopg.rows import TupleRow

from bench._common import BENCH_QUERIES, DEFAULT_RESULTS_DIR, data_origin, host_description, write_results
from bench.explain.capture import collect_database_summary
from jobmatch.config import load_limits
from jobmatch.embed.fetch import ModelFilesMissingError, ModelIntegrityError
from jobmatch.embed.onnx_encoder import TextEncoder
from jobmatch.ingest.seed import select_seed_encoder
from jobmatch.search.rerank import OnnxReranker, Reranker
from jobmatch.search.service import SearchService

DEPTHS: tuple[int, ...] = (10, 20, 40)
DEFAULT_REPEATS = 3


def _p(values: Sequence[float], q: float) -> float:
    return round(float(np.percentile(np.asarray(values, dtype=np.float64), q)), 2)


def run_sweep(
    conn: Connection[TupleRow],
    *,
    encoder: TextEncoder,
    reranker: Reranker,
    reranker_label: str,
    queries: Sequence[str] = BENCH_QUERIES,
    depths: Sequence[int] = DEPTHS,
    repeats: int = DEFAULT_REPEATS,
    deployment_host: bool = False,
) -> dict[str, Any]:
    if repeats <= 0:
        raise ValueError("repeats must be > 0")
    limits = load_limits()
    summary = collect_database_summary(conn)
    conn.rollback()
    if summary.postings_active_canonical == 0:
        raise ValueError("No active postings. Seed the throwaway database first: jobmatch dev seed --n 2000")

    # Warm-up: the first ONNX call pays for graph setup, which a long-running server pays once.
    SearchService(encoder=encoder, reranker=reranker).search(conn, query=queries[0], k=10)

    rows: list[dict[str, Any]] = []
    for depth in depths:
        cfg = limits.retrieval.model_copy(update={"rerank_depth": depth})
        service = SearchService(encoder=encoder, reranker=reranker, retrieval_config=cfg)
        rerank_ms: list[float] = []
        total_ms: list[float] = []
        timeouts = 0
        for _ in range(repeats):
            for query in queries:
                resp = service.search(conn, query=query, k=10)
                rerank_ms.append(resp.stage_ms.get("rerank", 0.0))
                total_ms.append(resp.stage_ms.get("total", sum(resp.stage_ms.values())))
                timeouts += int("rerank_timeout" in resp.degraded)
        rows.append(
            {
                "depth": depth,
                "searches": len(rerank_ms),
                "rerank_p50_ms": _p(rerank_ms, 50),
                "rerank_p95_ms": _p(rerank_ms, 95),
                "total_p50_ms": _p(total_ms, 50),
                "total_p95_ms": _p(total_ms, 95),
                "rerank_mean_ms": round(statistics.fmean(rerank_ms), 2),
                "timeouts": timeouts,
            }
        )

    return {
        "benchmark": "rerank_sweep",
        "data_origin": data_origin(summary.is_synthetic),
        "host": host_description(),
        "deployment_host": deployment_host,
        "database": {
            "name": summary.database_name,
            "server_version": summary.server_version,
            "pgvector_version": summary.pgvector_version,
            "postings_active_canonical": summary.postings_active_canonical,
        },
        "reranker": reranker_label,
        "encoder": type(encoder).__name__,
        "rerank_doc_tokens": limits.retrieval.rerank_doc_tokens,
        "rerank_timeout_ms": limits.retrieval.rerank_timeout_ms,
        "query_count": len(queries),
        "repeats": repeats,
        "results": rows,
    }


def format_markdown(payload: dict[str, Any]) -> str:
    db = payload["database"]
    host_note = "The deployment VM." if payload["deployment_host"] else "Not the deployment VM."
    lines = [
        "# Rerank depth against latency",
        "",
        f"- Host: **{payload['host']['label']}** ({payload['host']['os']}). {host_note}",
        f"- Data: **{payload['data_origin']}**, {db['postings_active_canonical']} active postings; "
        f"{db['server_version']}, pgvector {db['pgvector_version']}",
        f"- Reranker: {payload['reranker']}, {payload['rerank_doc_tokens']} tokens per document, "
        f"budget {payload['rerank_timeout_ms']} ms; encoder {payload['encoder']}",
        f"- {payload['query_count']} made-up queries x {payload['repeats']} repeats per depth, "
        "after one warm-up search",
        "",
        "| Depth | Rerank p50 ms | Rerank p95 ms | Total p50 ms | Total p95 ms | Timeouts |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for r in payload["results"]:
        lines.append(
            f"| {r['depth']} | {r['rerank_p50_ms']} | {r['rerank_p95_ms']} | {r['total_p50_ms']} | "
            f"{r['total_p95_ms']} | {r['timeouts']} |"
        )
    return "\n".join(lines)


def main(
    argv: Sequence[str] | None = None,
    *,
    encoder: TextEncoder | None = None,
    reranker: Reranker | None = None,
) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--database-url", default=os.environ.get("DATABASE_URL", ""))
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--repeats", type=int, default=DEFAULT_REPEATS)
    parser.add_argument("--depths", type=int, nargs="+", default=list(DEPTHS))
    parser.add_argument("--deployment-host", action="store_true", help="say in the results that this is the live VM")
    args = parser.parse_args(argv)
    if not str(args.database_url).strip():
        print("DATABASE_URL must be set or passed via --database-url", file=sys.stderr)
        return 2
    limits = load_limits()
    if reranker is None:
        if limits.rerank is None:
            print("No rerank model in config/limits.yaml", file=sys.stderr)
            return 1
        try:
            reranker = OnnxReranker(limits.rerank, retrieval_config=limits.retrieval)
        except (ModelFilesMissingError, ModelIntegrityError) as exc:
            print(f"Reranker model files are missing or wrong ({exc}). Run: jobmatch models fetch", file=sys.stderr)
            return 1
        label = f"{limits.rerank.name} (ONNX, pinned revision {limits.rerank.revision[:12]})"
    else:
        label = f"injected {type(reranker).__name__}"
    active_encoder = encoder if encoder is not None else select_seed_encoder(limits.embedding)[0]
    try:
        with psycopg.connect(args.database_url) as conn:
            payload = run_sweep(
                conn,
                encoder=active_encoder,
                reranker=reranker,
                reranker_label=label,
                depths=args.depths,
                repeats=args.repeats,
                deployment_host=args.deployment_host,
            )
    except (ValueError, psycopg.errors.UndefinedTable) as exc:
        print(f"Cannot run the rerank sweep: {exc}", file=sys.stderr)
        return 1
    json_path, md_path = write_results(
        out_dir=args.out_dir, stem="rerank_sweep", payload=payload, markdown=format_markdown(payload)
    )
    print(format_markdown(payload))
    print(f"Wrote {json_path} and {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
