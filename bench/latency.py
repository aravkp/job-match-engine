"""Scale benchmark: first-stage latency (p50/p95), database and HNSW index sizes, and HNSW recall@100.

Keeps measured and extrapolated numbers in separate top-level fields (`measured` vs `extrapolated`).
When `--n` is passed (used by `make bench`), creates an isolated `jm_bench_*` throwaway database,
loads real postings when present plus made-up postings up to N, measures everything, writes results
to `bench/results/`, and drops the throwaway database.

    uv run python -m bench.latency --n 10000 --database-url postgresql://...
    uv run python -m bench.latency --database-url postgresql://...   # measure an already-loaded DB
"""

from __future__ import annotations

import argparse
import math
import statistics
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np
import psycopg
from psycopg import Connection
from psycopg.rows import TupleRow
from pydantic import BaseModel, ConfigDict, Field

from bench._common import BENCH_QUERIES, DEFAULT_RESULTS_DIR, data_origin, host_description, write_results
from bench.explain.capture import collect_database_summary
from bench.hnsw_recall import (
    HNSW_INDEX_NAME,
    RECALL_K,
    EmptyCorpusError,
    IndexNotUsedError,
    count_matching,
    hnsw_search_ids,
    pick_quarter_filter,
    recall_at_k,
)
from bench.load_synthetic import (
    DEFAULT_CLUSTER_SIGMA,
    DEFAULT_NUM_CLUSTERS,
    DEFAULT_SEED,
    LoadSummary,
    RealPostingRecord,
    discover_real_postings,
    load_synthetic_corpus,
    resolve_database_url,
    temporary_bench_database,
)
from eval.snapshot import DEFAULT_SNAPSHOT_MANIFEST_PATH, DEFAULT_SNAPSHOT_PARQUET_PATH
from jobmatch.config import load_limits
from jobmatch.embed.onnx_encoder import TextEncoder
from jobmatch.ingest.seed import select_seed_encoder
from jobmatch.search.rerank import NoopReranker
from jobmatch.search.service import SearchService
from jobmatch.search.vector import vector_search

DEFAULT_REPEATS = 3
DEFAULT_EXTRAPOLATION_TARGETS: tuple[int, ...] = (100_000, 1_000_000)
BYTES_PER_KB = 1024.0
BYTES_PER_MB = 1024.0 * 1024.0


class LatencyPercentiles(BaseModel):
    """Latency summary in milliseconds for a single stage or path."""

    model_config = ConfigDict(extra="forbid")

    count: int = Field(gt=0)
    p50_ms: float = Field(ge=0.0)
    p95_ms: float = Field(ge=0.0)
    mean_ms: float = Field(ge=0.0)
    min_ms: float = Field(ge=0.0)
    max_ms: float = Field(ge=0.0)


class RawStorageBytes(BaseModel):
    """Raw byte counts read from Postgres system size functions."""

    model_config = ConfigDict(extra="forbid")

    database_bytes: int = Field(ge=0)
    postings_table_bytes: int = Field(ge=0)
    fts_index_bytes: int = Field(ge=0)
    skills_index_bytes: int = Field(ge=0)
    embeddings_table_and_pkey_bytes: int = Field(ge=0)
    hnsw_index_bytes: int = Field(ge=0)


class StorageMetrics(BaseModel):
    """Measured storage sizes in bytes and MiB, plus per-posting unit sizes."""

    model_config = ConfigDict(extra="forbid")

    posting_count: int = Field(ge=0)
    embedded_count: int = Field(ge=0)
    database_bytes: int = Field(ge=0)
    database_mb: float = Field(ge=0.0)
    postings_table_bytes: int = Field(ge=0)
    postings_table_mb: float = Field(ge=0.0)
    fts_and_skills_gin_bytes: int = Field(ge=0)
    fts_and_skills_gin_mb: float = Field(ge=0.0)
    embeddings_table_and_pkey_bytes: int = Field(ge=0)
    embeddings_table_and_pkey_mb: float = Field(ge=0.0)
    hnsw_index_bytes: int = Field(ge=0)
    hnsw_index_mb: float = Field(ge=0.0)
    bytes_per_posting: float = Field(ge=0.0)
    kb_per_posting: float = Field(ge=0.0)
    hnsw_bytes_per_posting: float = Field(ge=0.0)


class ExtrapolatedTarget(BaseModel):
    """Linearly extrapolated storage footprint at a larger posting count (not measured)."""

    model_config = ConfigDict(extra="forbid")

    target_postings: int = Field(gt=0)
    estimated_database_bytes: int = Field(ge=0)
    estimated_database_mb: float = Field(ge=0.0)
    estimated_hnsw_index_bytes: int = Field(ge=0)
    estimated_hnsw_index_mb: float = Field(ge=0.0)
    note: str


class ExtrapolatedSection(BaseModel):
    """Container for extrapolated (not measured) scale estimates."""

    model_config = ConfigDict(extra="forbid")

    method: str
    targets: list[ExtrapolatedTarget]


class CorpusBreakdown(BaseModel):
    """Real vs synthetic posting counts measured directly from Postgres."""

    model_config = ConfigDict(extra="forbid")

    total_postings: int = Field(ge=0)
    real_postings: int = Field(ge=0)
    synthetic_postings: int = Field(ge=0)
    active_canonical: int = Field(ge=0)
    embedded_postings: int = Field(ge=0)
    avg_description_chars: float = Field(ge=0.0)


def compute_percentile(values: Sequence[float], percentile: float) -> float:
    """Compute a finite linear-interpolated percentile over non-empty finite values."""
    if not values:
        raise ValueError("values must not be empty")
    if not (0.0 <= percentile <= 100.0) or not math.isfinite(percentile):
        raise ValueError(f"percentile must be finite and in [0, 100], got {percentile!r}")
    arr = np.asarray(values, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        raise ValueError("values must all be finite")
    return float(np.percentile(arr, percentile))


def summarize_latencies_ms(values: Sequence[float]) -> LatencyPercentiles:
    """Summarize latency observations in milliseconds with p50, p95, mean, min, and max."""
    p50 = compute_percentile(values, 50.0)
    p95 = compute_percentile(values, 95.0)
    return LatencyPercentiles(
        count=len(values),
        p50_ms=round(p50, 3),
        p95_ms=round(p95, 3),
        mean_ms=round(statistics.fmean(values), 3),
        min_ms=round(min(values), 3),
        max_ms=round(max(values), 3),
    )


def bytes_to_mb(num_bytes: int) -> float:
    """Convert non-negative byte count to MiB (1024 * 1024 bytes)."""
    if num_bytes < 0:
        raise ValueError(f"num_bytes must be >= 0, got {num_bytes}")
    return round(num_bytes / BYTES_PER_MB, 2)


def compute_storage_metrics(
    raw: RawStorageBytes,
    *,
    posting_count: int,
    embedded_count: int,
) -> StorageMetrics:
    """Convert raw Postgres byte measurements into MiB and per-posting storage metrics."""
    if posting_count < 0 or embedded_count < 0:
        raise ValueError("posting_count and embedded_count must be >= 0")

    gin_bytes = raw.fts_index_bytes + raw.skills_index_bytes
    bytes_per_posting = round(raw.database_bytes / posting_count, 2) if posting_count > 0 else 0.0
    kb_per_posting = round(bytes_per_posting / BYTES_PER_KB, 3)
    hnsw_bytes_per_posting = round(raw.hnsw_index_bytes / embedded_count, 2) if embedded_count > 0 else 0.0

    return StorageMetrics(
        posting_count=posting_count,
        embedded_count=embedded_count,
        database_bytes=raw.database_bytes,
        database_mb=bytes_to_mb(raw.database_bytes),
        postings_table_bytes=raw.postings_table_bytes,
        postings_table_mb=bytes_to_mb(raw.postings_table_bytes),
        fts_and_skills_gin_bytes=gin_bytes,
        fts_and_skills_gin_mb=bytes_to_mb(gin_bytes),
        embeddings_table_and_pkey_bytes=raw.embeddings_table_and_pkey_bytes,
        embeddings_table_and_pkey_mb=bytes_to_mb(raw.embeddings_table_and_pkey_bytes),
        hnsw_index_bytes=raw.hnsw_index_bytes,
        hnsw_index_mb=bytes_to_mb(raw.hnsw_index_bytes),
        bytes_per_posting=bytes_per_posting,
        kb_per_posting=kb_per_posting,
        hnsw_bytes_per_posting=hnsw_bytes_per_posting,
    )


def extrapolate_scale(
    storage: StorageMetrics,
    *,
    measured_postings: int,
    target_counts: Sequence[int] = DEFAULT_EXTRAPOLATION_TARGETS,
) -> ExtrapolatedSection:
    """Produce linear byte-size extrapolations strictly above `measured_postings`."""
    candidates = [t for t in target_counts if t > measured_postings]
    if not candidates and measured_postings > 0:
        candidates = [measured_postings * 10]

    targets: list[ExtrapolatedTarget] = []
    for target in candidates:
        est_db_bytes = round(storage.bytes_per_posting * target)
        est_hnsw_bytes = round(storage.hnsw_bytes_per_posting * target)
        targets.append(
            ExtrapolatedTarget(
                target_postings=target,
                estimated_database_bytes=est_db_bytes,
                estimated_database_mb=bytes_to_mb(est_db_bytes),
                estimated_hnsw_index_bytes=est_hnsw_bytes,
                estimated_hnsw_index_mb=bytes_to_mb(est_hnsw_bytes),
                note=(
                    f"Linear byte scaling from {measured_postings:,} measured postings; "
                    "does not account for shared_buffers fit vs disk I/O at larger RAM footprints."
                ),
            )
        )

    return ExtrapolatedSection(
        method=(
            "Linear byte scaling from measured bytes_per_posting and hnsw_bytes_per_posting. "
            "Latency and recall are NOT linearly extrapolated because HNSW and GIN search scale "
            "sub-linearly while memory working-set spills cause non-linear tail latency jumps."
        ),
        targets=targets,
    )


def collect_corpus_counts(conn: Connection[TupleRow], *, model_id: int) -> CorpusBreakdown:
    """Count real vs synthetic postings, active canonical rows, embeddings, and mean text length."""
    row = conn.execute(
        """
        SELECT
            count(*)::bigint AS total_postings,
            count(*) FILTER (WHERE s.kind <> 'synthetic')::bigint AS real_postings,
            count(*) FILTER (WHERE s.kind = 'synthetic')::bigint AS synthetic_postings,
            count(*) FILTER (WHERE p.status = 'active' AND p.canonical_id IS NULL)::bigint AS active_canonical,
            COALESCE(avg(char_length(p.description)), 0)::double precision AS avg_desc_chars
        FROM postings p
        JOIN sources s ON s.id = p.source_id
        """
    ).fetchone()
    emb_row = conn.execute(
        "SELECT count(*)::bigint FROM posting_embeddings WHERE model_id = %(model_id)s",
        {"model_id": model_id},
    ).fetchone()
    if row is None:
        return CorpusBreakdown(
            total_postings=0,
            real_postings=0,
            synthetic_postings=0,
            active_canonical=0,
            embedded_postings=0,
            avg_description_chars=0.0,
        )
    return CorpusBreakdown(
        total_postings=int(row[0]),
        real_postings=int(row[1]),
        synthetic_postings=int(row[2]),
        active_canonical=int(row[3]),
        embedded_postings=int(emb_row[0]) if emb_row is not None else 0,
        avg_description_chars=round(float(row[4]), 1),
    )


def collect_storage_bytes(conn: Connection[TupleRow]) -> RawStorageBytes:
    """Measure Postgres database, table, GIN, and HNSW index byte sizes via pg_* size functions."""
    row = conn.execute(
        """
        SELECT
            pg_database_size(current_database())::bigint AS database_bytes,
            pg_table_size('postings')::bigint AS postings_table_bytes,
            COALESCE(pg_relation_size(to_regclass('postings_fts_idx')), 0)::bigint AS fts_index_bytes,
            COALESCE(pg_relation_size(to_regclass('postings_skills_idx')), 0)::bigint AS skills_index_bytes,
            (
                pg_total_relation_size('posting_embeddings')
                - COALESCE(pg_relation_size(to_regclass('posting_embeddings_m1_hnsw')), 0)
            )::bigint AS embeddings_table_and_pkey_bytes,
            COALESCE(pg_relation_size(to_regclass('posting_embeddings_m1_hnsw')), 0)::bigint AS hnsw_index_bytes
        """
    ).fetchone()
    if row is None:
        raise RuntimeError("Failed to query Postgres storage sizes")
    return RawStorageBytes(
        database_bytes=int(row[0]),
        postings_table_bytes=int(row[1]),
        fts_index_bytes=int(row[2]),
        skills_index_bytes=int(row[3]),
        embeddings_table_and_pkey_bytes=int(row[4]),
        hnsw_index_bytes=int(row[5]),
    )


def _describe_vectors(
    corpus: CorpusBreakdown,
    load_summary: LoadSummary | None,
) -> tuple[str, dict[str, Any]]:
    if load_summary is not None:
        if load_summary.vector_method == "clustered_random_unit_vectors":
            basis_label = (
                "seeded from track summaries via query encoder"
                if load_summary.cluster_basis == "encoder_track_seeds"
                else "random normal cluster centers"
            )
            desc = (
                f"clustered random unit vectors ({load_summary.cluster_count} clusters, "
                f"{basis_label}, sigma={load_summary.cluster_sigma}, seed={load_summary.seed})"
            )
        elif load_summary.vector_method == "real_embeddings":
            desc = f"real corpus embeddings ({load_summary.real_vectors} postings)"
        else:
            desc = (
                f"mixed: {load_summary.real_vectors} real embeddings + "
                f"{load_summary.synthetic_vectors} clustered random unit vectors "
                f"({load_summary.cluster_count} clusters, sigma={load_summary.cluster_sigma}, seed={load_summary.seed})"
            )
        details: dict[str, Any] = {
            "vector_method": load_summary.vector_method,
            "real_vectors": load_summary.real_vectors,
            "synthetic_vectors": load_summary.synthetic_vectors,
            "cluster_count": load_summary.cluster_count,
            "cluster_sigma": load_summary.cluster_sigma,
            "cluster_basis": load_summary.cluster_basis,
            "seed": load_summary.seed,
            "real_source": load_summary.real_source,
        }
        return desc, details

    if corpus.synthetic_postings == 0 and corpus.real_postings > 0:
        desc = f"pre-loaded real database embeddings ({corpus.embedded_postings} vectors)"
        method = "preloaded_real_database"
    elif corpus.real_postings == 0:
        desc = f"pre-loaded synthetic database vectors ({corpus.embedded_postings} vectors)"
        method = "preloaded_synthetic_database"
    else:
        desc = f"pre-loaded mixed database vectors ({corpus.embedded_postings} vectors)"
        method = "preloaded_mixed_database"
    return desc, {"vector_method": method}


def run_latency_benchmark(
    conn: Connection[TupleRow],
    *,
    encoder: TextEncoder,
    queries: Sequence[str] = BENCH_QUERIES,
    repeats: int = DEFAULT_REPEATS,
    load_summary: LoadSummary | None = None,
) -> dict[str, Any]:
    """Measure first-stage latency, DB/HNSW sizes, and HNSW recall@100 on `conn`."""
    if repeats <= 0:
        raise ValueError("repeats must be > 0")
    if not queries:
        raise ValueError("queries must not be empty")

    limits = load_limits()
    emb_cfg = limits.embedding
    retrieval_cfg = limits.retrieval

    summary = collect_database_summary(conn)
    corpus = collect_corpus_counts(conn, model_id=emb_cfg.model_id)
    if corpus.active_canonical == 0 or corpus.embedded_postings == 0:
        raise EmptyCorpusError(
            "No active canonical postings with embeddings to benchmark. "
            "Load synthetic or real postings first via bench/load_synthetic.py."
        )

    conn.rollback()
    with conn.transaction():
        conn.execute("ANALYZE postings")
        conn.execute("ANALYZE posting_embeddings")
        conn.execute("ANALYZE lexeme_df")

    searchable_rows = count_matching(conn, None, model_id=emb_cfg.model_id)
    filter_label, quarter_filter, quarter_fraction = pick_quarter_filter(
        conn, model_id=emb_cfg.model_id, total=searchable_rows
    )

    service = SearchService(encoder=encoder, reranker=NoopReranker())
    # Warm-up query so ONNX graph setup and PG catalog caches do not skew p50/p95.
    service.search(conn, query=queries[0], k=10)

    first_stage_unfiltered: list[float] = []
    end_to_end_unfiltered: list[float] = []
    fulltext_ms: list[float] = []
    vector_ms: list[float] = []
    fusion_ms: list[float] = []
    first_stage_filtered: list[float] = []

    for _ in range(repeats):
        for q in queries:
            resp = service.search(conn, query=q, k=10)
            fts_t = resp.stage_ms.get("fulltext", 0.0)
            vec_t = resp.stage_ms.get("vector", 0.0)
            fus_t = resp.stage_ms.get("fusion", 0.0)
            fulltext_ms.append(fts_t)
            vector_ms.append(vec_t)
            fusion_ms.append(fus_t)
            first_stage_unfiltered.append(fts_t + vec_t + fus_t)
            end_to_end_unfiltered.append(resp.stage_ms.get("total", fts_t + vec_t + fus_t))

            resp_f = service.search(conn, query=q, filters=quarter_filter, k=10)
            first_stage_filtered.append(
                resp_f.stage_ms.get("fulltext", 0.0)
                + resp_f.stage_ms.get("vector", 0.0)
                + resp_f.stage_ms.get("fusion", 0.0)
            )

    raw_storage = collect_storage_bytes(conn)
    storage = compute_storage_metrics(
        raw_storage,
        posting_count=corpus.total_postings,
        embedded_count=corpus.embedded_postings,
    )
    extrapolated = extrapolate_scale(storage, measured_postings=corpus.total_postings)

    # HNSW recall@100 against exact search at configured ef_search, unfiltered and ~25% filtered.
    query_vectors = [encoder.encode_query(q) for q in queries]
    recall_by_filter: dict[str, list[float]] = {}
    for filter_name, flt in (("none", None), ("quarter", quarter_filter)):
        exact_lists = [
            [h.posting_id for h in vector_search(conn, qv, filters=flt, limit=RECALL_K, exact=True).hits]
            for qv in query_vectors
        ]
        scores: list[float] = []
        for qv, truth in zip(query_vectors, exact_lists, strict=True):
            approx_ids, used_index = hnsw_search_ids(
                conn,
                qv,
                filters=flt,
                ef_search=retrieval_cfg.ef_search,
                limit=RECALL_K,
            )
            if not used_index:
                raise IndexNotUsedError(
                    f"ef_search={retrieval_cfg.ef_search}, filter={filter_name}: plan did not use {HNSW_INDEX_NAME}"
                )
            scores.append(recall_at_k(approx_ids, truth, k=RECALL_K))
        recall_by_filter[filter_name] = scores

    vector_desc, vector_details = _describe_vectors(corpus, load_summary)
    is_synthetic = corpus.synthetic_postings > 0 or summary.is_synthetic
    if corpus.real_postings > 0 and corpus.synthetic_postings > 0:
        origin = (
            f"mixed real and made-up data (SYNTHETIC: {corpus.real_postings} real, {corpus.synthetic_postings} made-up)"
        )
    else:
        origin = data_origin(is_synthetic)

    what_measured = (
        f"First-stage hybrid retrieval (Postgres full-text + HNSW vector + RRF, no rerank), "
        f"Postgres database and HNSW index byte sizes, and HNSW recall@{RECALL_K} against exact search "
        f"on {corpus.total_postings:,} postings ({corpus.real_postings:,} real, {corpus.synthetic_postings:,} made-up) "
        f"using {vector_desc} and {type(encoder).__name__} query vectors."
    )

    return {
        "benchmark": "scale_latency",
        "data_origin": origin,
        "what_was_measured": what_measured,
        "corpus": {
            "total_postings": corpus.total_postings,
            "real_postings": corpus.real_postings,
            "synthetic_postings": corpus.synthetic_postings,
            "active_canonical": corpus.active_canonical,
            "embedded_postings": corpus.embedded_postings,
            "avg_description_chars": corpus.avg_description_chars,
            "vector_description": vector_desc,
            **vector_details,
            "query_encoder": type(encoder).__name__,
            "embedding_model": emb_cfg.name,
            "embedding_model_id": emb_cfg.model_id,
            "embedding_dims": emb_cfg.dims,
        },
        "host": host_description(),
        "database": {
            "name": summary.database_name,
            "server_version": summary.server_version,
            "pgvector_version": summary.pgvector_version,
        },
        "config": {
            "ef_search": retrieval_cfg.ef_search,
            "iterative_scan": "strict_order",
            "candidates_per_retriever": retrieval_cfg.candidates_per_retriever,
            "rrf_k": retrieval_cfg.rrf_k,
            "fts_max_df_ratio": retrieval_cfg.fts_max_df_ratio,
            "query_count": len(queries),
            "repeats": repeats,
            "filter_label": filter_label,
            "filter_fraction": round(quarter_fraction, 4),
        },
        "measured": {
            "posting_count": corpus.total_postings,
            "load_seconds": load_summary.load_seconds if load_summary is not None else None,
            "first_stage_unfiltered": summarize_latencies_ms(first_stage_unfiltered).model_dump(mode="json"),
            "first_stage_filtered_quarter": summarize_latencies_ms(first_stage_filtered).model_dump(mode="json"),
            "end_to_end_no_rerank": summarize_latencies_ms(end_to_end_unfiltered).model_dump(mode="json"),
            "stages_unfiltered": {
                "fulltext": summarize_latencies_ms(fulltext_ms).model_dump(mode="json"),
                "vector": summarize_latencies_ms(vector_ms).model_dump(mode="json"),
                "fusion": summarize_latencies_ms(fusion_ms).model_dump(mode="json"),
            },
            "storage": storage.model_dump(mode="json"),
            "hnsw_recall_at_100": {
                "ef_search": retrieval_cfg.ef_search,
                "unfiltered_mean": round(statistics.fmean(recall_by_filter["none"]), 4),
                "unfiltered_min": round(min(recall_by_filter["none"]), 4),
                "filtered_quarter_mean": round(statistics.fmean(recall_by_filter["quarter"]), 4),
                "filtered_quarter_min": round(min(recall_by_filter["quarter"]), 4),
                "queries": len(queries),
            },
        },
        "extrapolated": extrapolated.model_dump(mode="json"),
    }


def format_markdown(payload: dict[str, Any]) -> str:
    """Render a human-readable Markdown summary separating measured from extrapolated numbers."""
    corpus = payload["corpus"]
    db = payload["database"]
    cfg = payload["config"]
    measured = payload["measured"]
    ext = payload["extrapolated"]
    fs = measured["first_stage_unfiltered"]
    fs_f = measured["first_stage_filtered_quarter"]
    st = measured["storage"]
    rec = measured["hnsw_recall_at_100"]

    lines = [
        "# Scale benchmark: first-stage latency, storage sizes, and HNSW recall@100",
        "",
        f"- **What was measured:** {payload['what_was_measured']}",
        f"- **Data origin:** {payload['data_origin']}",
        (
            f"- **Corpus:** {corpus['total_postings']:,} postings "
            f"({corpus['real_postings']:,} real, {corpus['synthetic_postings']:,} made-up), "
            f"avg description {corpus['avg_description_chars']} chars"
        ),
        f"- **Vectors:** {corpus['vector_description']} "
        f"(query encoder: {corpus['query_encoder']}, model: {corpus['embedding_model']})",
        f"- **Host:** {payload['host']['label']} ({payload['host']['os']})",
        f"- **Database:** {db['name']}, {db['server_version']}, pgvector {db['pgvector_version']}",
        f"- **Config:** {cfg['query_count']} made-up queries x {cfg['repeats']} repeats, "
        f"ef_search={cfg['ef_search']}, iterative_scan={cfg['iterative_scan']}, "
        f"filter={cfg['filter_label']} ({cfg['filter_fraction']:.1%})",
        "",
        "## Measured",
        "",
        "| Metric | Measured value |",
        "|---|---:|",
        f"| First-stage search p50 / p95 (unfiltered) | {fs['p50_ms']:.2f} ms / {fs['p95_ms']:.2f} ms |",
        f"| First-stage search p50 / p95 (~25% filter) | {fs_f['p50_ms']:.2f} ms / {fs_f['p95_ms']:.2f} ms |",
        (
            f"| Postgres full-text stage p50 / p95 | "
            f"{measured['stages_unfiltered']['fulltext']['p50_ms']:.2f} ms / "
            f"{measured['stages_unfiltered']['fulltext']['p95_ms']:.2f} ms |"
        ),
        (
            f"| Vector stage (query encode + HNSW) p50 / p95 | "
            f"{measured['stages_unfiltered']['vector']['p50_ms']:.2f} ms / "
            f"{measured['stages_unfiltered']['vector']['p95_ms']:.2f} ms |"
        ),
        f"| Whole database size | {st['database_mb']:.2f} MiB ({st['kb_per_posting']:.2f} KiB/posting) |",
        f"| Postings table (heap + TOAST) | {st['postings_table_mb']:.2f} MiB |",
        f"| Full-text + skills GIN indexes | {st['fts_and_skills_gin_mb']:.2f} MiB |",
        f"| Embeddings table + primary key | {st['embeddings_table_and_pkey_mb']:.2f} MiB |",
        f"| HNSW index ({HNSW_INDEX_NAME}) | {st['hnsw_index_mb']:.2f} MiB |",
        f"| HNSW recall@100 (unfiltered, mean / min) | {rec['unfiltered_mean']:.4f} / {rec['unfiltered_min']:.4f} |",
        (
            f"| HNSW recall@100 (~25% filter, mean / min) | "
            f"{rec['filtered_quarter_mean']:.4f} / {rec['filtered_quarter_min']:.4f} |"
        ),
        "",
        "## Extrapolated (not measured)",
        "",
        f"Method: {ext['method']}",
        "",
        "| Target postings | Estimated database size | Estimated HNSW index size | Notes |",
        "|---:|---:|---:|---|",
    ]
    for t in ext["targets"]:
        lines.append(
            f"| {t['target_postings']:,} | {t['estimated_database_mb']:.1f} MiB | "
            f"{t['estimated_hnsw_index_mb']:.1f} MiB | {t['note']} |"
        )
    return "\n".join(lines)


def main(
    argv: Sequence[str] | None = None,
    *,
    encoder: TextEncoder | None = None,
) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--database-url", default="")
    parser.add_argument("--source-database-url", default="")
    parser.add_argument("--snapshot-parquet", type=Path, default=DEFAULT_SNAPSHOT_PARQUET_PATH)
    parser.add_argument("--snapshot-manifest", type=Path, default=DEFAULT_SNAPSHOT_MANIFEST_PATH)
    parser.add_argument(
        "--n",
        type=int,
        default=None,
        help="When set, create a throwaway DB, load real + synthetic postings up to N, measure, and drop the DB.",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--clusters", type=int, default=DEFAULT_NUM_CLUSTERS)
    parser.add_argument("--sigma", type=float, default=DEFAULT_CLUSTER_SIGMA)
    parser.add_argument("--repeats", type=int, default=DEFAULT_REPEATS)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--stem", default="latency")
    parser.add_argument("--no-real", action="store_true", help="Ignore real postings and load 100% made-up data.")
    args = parser.parse_args(argv)

    db_url = resolve_database_url(args.database_url)
    if not db_url:
        print("DATABASE_URL must be set or passed via --database-url", file=sys.stderr)
        return 2

    limits = load_limits()
    active_encoder = encoder if encoder is not None else select_seed_encoder(limits.embedding)[0]

    try:
        if args.n is not None:
            if args.n <= 0:
                print("--n must be > 0", file=sys.stderr)
                return 2
            source_url = args.source_database_url.strip() or db_url
            if args.no_real:
                real_postings: list[RealPostingRecord] = []
                real_source: Literal["none", "database", "snapshot"] = "none"
            else:
                real_postings, real_source = discover_real_postings(
                    limit=args.n,
                    model_id=limits.embedding.model_id,
                    source_database_url=source_url,
                    snapshot_parquet=args.snapshot_parquet,
                    snapshot_manifest=args.snapshot_manifest,
                )

            with temporary_bench_database(db_url) as bench_db, bench_db.pool.connection() as conn:
                load_summary = load_synthetic_corpus(
                    conn,
                    target_n=args.n,
                    real_postings=real_postings,
                    real_source=real_source,
                    encoder=active_encoder,
                    seed=args.seed,
                    num_clusters=args.clusters,
                    cluster_sigma=args.sigma,
                )
                payload = run_latency_benchmark(
                    conn,
                    encoder=active_encoder,
                    repeats=args.repeats,
                    load_summary=load_summary,
                )
        else:
            with psycopg.connect(db_url) as conn:
                payload = run_latency_benchmark(
                    conn,
                    encoder=active_encoder,
                    repeats=args.repeats,
                )
    except (EmptyCorpusError, IndexNotUsedError, ValueError, psycopg.Error) as exc:
        print(f"Cannot run scale latency benchmark: {exc}", file=sys.stderr)
        return 1

    json_path, md_path = write_results(
        out_dir=args.out_dir,
        stem=args.stem,
        payload=payload,
        markdown=format_markdown(payload),
    )
    print(format_markdown(payload))
    print(f"Wrote {json_path} and {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
