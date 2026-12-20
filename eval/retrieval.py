"""Retrieval evaluation harness: full-text, BM25, exact vector, and hybrid RRF with ranx metrics."""

from __future__ import annotations

import ipaddress
import os
import socket
import sys
import tempfile
import time
import warnings
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from psycopg import Connection
from psycopg.rows import TupleRow
from pydantic import BaseModel, ConfigDict, Field

# Ensure ranx / ir_datasets / matplotlib write caches only to a writable temp directory.
os.environ.setdefault("IR_DATASETS_HOME", str(Path(tempfile.gettempdir()) / "jobmatch-ir_datasets"))
os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "jobmatch-matplotlib"))

with warnings.catch_warnings():
    warnings.simplefilter("ignore", SyntaxWarning)
    import ranx

from eval.pool import (  # noqa: E402
    DEFAULT_QRELS_PATH,
    DEFAULT_QUERIES_PATH,
    RETRIEVAL_SYSTEMS,
    Bm25Corpus,
    DeterministicFakeReranker,
    EvalQuery,
    EvalSplit,
    QrelEntry,
    canonicalize_system_name,
    judged_pairs_from_qrels,
    load_qrels,
    load_queries,
    resolve_eval_encoder,
    resolve_eval_reranker,
)
from eval.snapshot import (  # noqa: E402
    DEFAULT_SNAPSHOT_MANIFEST_PATH,
    DEFAULT_SNAPSHOT_PARQUET_PATH,
    LoadedSnapshot,
    current_git_commit,
    load_snapshot,
    temporary_eval_database,
)
from eval.stats import (  # noqa: E402
    DEFAULT_ALPHA,
    DEFAULT_N_RESAMPLES,
    DEFAULT_PLANNED_COMPARISONS,
    DEFAULT_STATS_SEED,
    ComparisonStats,
    compare_systems,
)
from jobmatch.config import load_limits  # noqa: E402
from jobmatch.embed.onnx_encoder import TextEncoder  # noqa: E402
from jobmatch.search.rerank import NoopReranker, Reranker  # noqa: E402
from jobmatch.search.service import SearchMode, SearchService  # noqa: E402

RANX_METRICS: tuple[str, ...] = (
    "ndcg_burges@10",
    "mrr@10-l2",
    "precision@10-l2",
    "recall@100-l2",
)
RECALL_K = 100
TOP_K = 10

SYSTEM_DISPLAY_NAMES: dict[str, str] = {
    "postgres_fulltext": "Postgres full-text",
    "bm25": "BM25",
    "vector": "Vector",
    "hybrid": "Hybrid",
    "hybrid_cross_encoder": "Hybrid + cross-encoder",
}

_FORBIDDEN_LLM_PREFIXES: tuple[str, ...] = (
    "jobmatch.llm",
    "jobmatch.agent",
    "google.genai",
)

RECALL_TABLE_NOTE = (
    "Recall@100 is measured against judged relevant postings (grade >= 2) only; true corpus recall is unknown."
)


class EvalNetworkBlockedError(RuntimeError):
    """Raised when evaluation attempts a non-local socket connection."""


class LlmImportForbiddenError(RuntimeError):
    """Raised if an LLM or agent module was imported during retrieval evaluation."""


class StageLatencySummary(BaseModel):
    """p50 and p95 latency in milliseconds for one retrieval stage."""

    model_config = ConfigDict(extra="forbid")

    stage: str
    p50_ms: float = Field(ge=0.0)
    p95_ms: float = Field(ge=0.0)


class SystemEvalResult(BaseModel):
    """Aggregate metrics, per-query scores, and stage latencies for one evaluated system."""

    model_config = ConfigDict(extra="forbid")

    system: str
    display_name: str
    ndcg_at_10: float = Field(ge=0.0, le=1.0)
    mrr_at_10: float = Field(ge=0.0, le=1.0)
    p_at_10: float = Field(ge=0.0, le=1.0)
    recall_at_100: float = Field(ge=0.0, le=1.0)
    judged_at_10: float = Field(ge=0.0, le=1.0)
    total_top10: int = Field(ge=0)
    total_judged_top10: int = Field(ge=0)
    stage_latencies: list[StageLatencySummary] = Field(default_factory=list)
    per_query_ndcg_at_10: dict[str, float] = Field(default_factory=dict)
    per_query_mrr_at_10: dict[str, float] = Field(default_factory=dict)
    per_query_p_at_10: dict[str, float] = Field(default_factory=dict)
    per_query_recall_at_100: dict[str, float] = Field(default_factory=dict)
    per_query_judged_at_10: dict[str, float] = Field(default_factory=dict)
    unjudged_top10_ids: dict[str, list[int]] = Field(default_factory=dict)


class RetrievalEvalResult(BaseModel):
    """Full structured output of a retrieval evaluation run."""

    model_config = ConfigDict(extra="forbid")

    schema_version: int = 1
    created_at: datetime
    git_commit: str
    split: EvalSplit
    is_synthetic: bool
    corpus_label: str
    snapshot_sha256: str
    posting_count: int = Field(ge=0)
    query_count: int = Field(ge=1)
    query_ids: list[str]
    baseline_system: str
    stats_seed: int
    n_resamples: int = Field(ge=1)
    alpha: float = Field(gt=0.0, lt=1.0)
    recall_note: str = RECALL_TABLE_NOTE
    reranker_label: str | None = None
    systems: list[SystemEvalResult]
    comparisons: list[ComparisonStats]


TimedSystemRanker = Callable[[Connection[TupleRow], EvalQuery, int], tuple[list[int], dict[str, float]]]


def _is_local_socket_address(family: int, address: object) -> bool:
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


@contextmanager
def block_nonlocal_sockets() -> Iterator[None]:
    """Block outbound non-loopback, non-Unix socket connections during eval runs."""
    orig_connect = socket.socket.connect
    orig_connect_ex = socket.socket.connect_ex
    orig_sendto = socket.socket.sendto

    def guarded_connect(self: socket.socket, address: Any) -> None:
        if not _is_local_socket_address(self.family, address):
            raise EvalNetworkBlockedError(f"Outbound network connection blocked during eval: {address!r}")
        orig_connect(self, address)

    def guarded_connect_ex(self: socket.socket, address: Any) -> int:
        if not _is_local_socket_address(self.family, address):
            raise EvalNetworkBlockedError(f"Outbound network connection blocked during eval: {address!r}")
        return orig_connect_ex(self, address)

    def guarded_sendto(self: socket.socket, data: Any, address: Any) -> int:
        if not _is_local_socket_address(self.family, address):
            raise EvalNetworkBlockedError(f"Outbound UDP send blocked during eval: {address!r}")
        return orig_sendto(self, data, address)

    socket_cls: Any = socket.socket
    socket_cls.connect = guarded_connect
    socket_cls.connect_ex = guarded_connect_ex
    socket_cls.sendto = guarded_sendto
    try:
        yield
    finally:
        socket_cls.connect = orig_connect
        socket_cls.connect_ex = orig_connect_ex
        socket_cls.sendto = orig_sendto


def assert_no_llm_imported() -> None:
    """Verify no LLM or agent module has been imported in the current process."""
    loaded = [
        name
        for name in sys.modules
        if any(name == prefix or name.startswith(f"{prefix}.") for prefix in _FORBIDDEN_LLM_PREFIXES)
    ]
    if loaded:
        raise LlmImportForbiddenError(f"LLM/agent modules must not be imported during retrieval eval: {sorted(loaded)}")


def system_display_name(system: str) -> str:
    """Return the human-readable system name for tables (never calls Postgres full-text BM25)."""
    canonical = canonicalize_system_name(system)
    return SYSTEM_DISPLAY_NAMES.get(canonical, canonical)


def build_qrels_map(
    qrels: Sequence[QrelEntry],
    *,
    query_ids: Sequence[str],
) -> dict[str, dict[str, int]]:
    """Build `{query_id: {str(posting_id): grade}}`, preferring round 1 when regrades exist."""
    best_by_pair: dict[tuple[str, int], tuple[int, int]] = {}
    allowed_qids = set(query_ids)

    for entry in qrels:
        if entry.query_id not in allowed_qids:
            continue
        key = (entry.query_id, entry.posting_id)
        existing = best_by_pair.get(key)
        if existing is None:
            best_by_pair[key] = (entry.round, entry.grade)
        else:
            prev_round, _ = existing
            # Round 1 is the primary ground truth; otherwise keep the earliest round.
            if (entry.round == 1 and prev_round != 1) or (entry.round < prev_round and prev_round != 1):
                best_by_pair[key] = (entry.round, entry.grade)

    qrels_map: dict[str, dict[str, int]] = {qid: {} for qid in query_ids}
    for (qid, pid), (_, grade) in best_by_pair.items():
        qrels_map[qid][str(pid)] = grade
    return qrels_map


def evaluate_ranx_metrics(
    qrels_map: Mapping[str, Mapping[str, int]],
    ranked_ids_by_query: Mapping[str, Sequence[int]],
    *,
    query_ids: Sequence[str],
) -> dict[str, dict[str, float]]:
    """Compute nDCG@10 (gains 0/1/3/7), MRR@10 (grade>=2), P@10 (grade>=2), and Recall@100 (grade>=2) via ranx."""
    if not query_ids:
        raise ValueError("query_ids must be non-empty")

    # ranx.Qrels fails if every query dict is empty, and treats a missing query via make_comparable;
    # inserting synthetic doc '0' with grade 0 for unjudged queries keeps ranx happy without affecting metrics.
    safe_qrels: dict[str, dict[str, int]] = {}
    for qid in query_ids:
        docs = dict(qrels_map.get(qid, {}))
        if not docs:
            docs = {"0": 0}
        safe_qrels[qid] = docs

    safe_run: dict[str, dict[str, float]] = {}
    any_retrieved = False
    for qid in query_ids:
        ids = list(ranked_ids_by_query.get(qid, ()))[:RECALL_K]
        if ids:
            any_retrieved = True
            safe_run[qid] = {str(pid): float(len(ids) - idx) for idx, pid in enumerate(ids)}
        else:
            safe_run[qid] = {}

    if not any_retrieved:
        zeros = {qid: 0.0 for qid in query_ids}
        return {metric: dict(zeros) for metric in RANX_METRICS}

    qrels_obj = ranx.Qrels(safe_qrels)
    run_obj = ranx.Run(safe_run)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ranx.evaluate(
            qrels_obj,
            run_obj,
            list(RANX_METRICS),
            return_mean=False,
            make_comparable=True,
        )

    # ranx.Qrels and ranx.Run sort query IDs lexicographically internally, so raw array
    # positions follow run_obj.get_query_ids() rather than the caller's query_ids order.
    out: dict[str, dict[str, float]] = {}
    for metric in RANX_METRICS:
        scores_by_qid = run_obj.scores[metric]
        out[metric] = {qid: float(scores_by_qid[qid]) for qid in query_ids}
    return out


def _rank_system_timed(
    conn: Connection[TupleRow],
    *,
    service: SearchService,
    rerank_service: SearchService | None = None,
    bm25_corpus: Bm25Corpus | None,
    query: EvalQuery,
    system: str,
    k: int = RECALL_K,
    extra_systems: Mapping[str, TimedSystemRanker] | None = None,
) -> tuple[list[int], dict[str, float]]:
    canonical = canonicalize_system_name(system)
    if extra_systems and canonical in extra_systems:
        ids, stage_ms = extra_systems[canonical](conn, query, k)
        return list(ids)[:k], dict(stage_ms)
    if extra_systems and system in extra_systems:
        ids, stage_ms = extra_systems[system](conn, query, k)
        return list(ids)[:k], dict(stage_ms)

    if canonical == "bm25":
        if bm25_corpus is None:
            raise ValueError("bm25_corpus is required to rank system 'bm25'")
        t0 = time.perf_counter()
        ids = bm25_corpus.search(query.effective_query_text(), filters=query.filters, k=k)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return ids, {"bm25": elapsed_ms, "total": elapsed_ms}

    if canonical == "hybrid_cross_encoder":
        active_rerank_service = service if rerank_service is None else rerank_service
        resp = active_rerank_service.search(
            conn,
            query=query.query,
            profile=query.profile,
            filters=query.filters,
            k=k,
            exact_vector=True,
            mode="hybrid",
        )
        return [r.posting_id for r in resp.results], dict(resp.stage_ms)

    mode_map: dict[str, SearchMode] = {
        "postgres_fulltext": "fulltext",
        "vector": "vector",
        "hybrid": "hybrid",
    }
    mode = mode_map.get(canonical)
    if mode is None:
        raise ValueError(f"Unknown eval system: {system!r}")

    resp = service.search(
        conn,
        query=query.query,
        profile=query.profile,
        filters=query.filters,
        k=k,
        exact_vector=True,
        mode=mode,
    )
    return [r.posting_id for r in resp.results], dict(resp.stage_ms)


def _summarize_stage_latencies(stage_samples: Sequence[Mapping[str, float]]) -> list[StageLatencySummary]:
    if not stage_samples:
        return []
    ordered_stages: list[str] = []
    seen: set[str] = set()
    preferred = ("fulltext", "bm25", "vector", "fusion", "rerank", "features", "total")
    for name in preferred:
        if any(name in sample for sample in stage_samples):
            ordered_stages.append(name)
            seen.add(name)
    for sample in stage_samples:
        for name in sample:
            if name not in seen:
                ordered_stages.append(name)
                seen.add(name)

    summaries: list[StageLatencySummary] = []
    for stage in ordered_stages:
        vals = [float(sample[stage]) for sample in stage_samples if stage in sample]
        if vals:
            summaries.append(
                StageLatencySummary(
                    stage=stage,
                    p50_ms=round(float(np.percentile(vals, 50)), 3),
                    p95_ms=round(float(np.percentile(vals, 95)), 3),
                )
            )
    return summaries


def evaluate_on_snapshot_db(
    conn: Connection[TupleRow],
    *,
    snapshot: LoadedSnapshot,
    queries: Sequence[EvalQuery],
    qrels: Sequence[QrelEntry],
    split: EvalSplit,
    systems: Sequence[str] = RETRIEVAL_SYSTEMS,
    extra_systems: Mapping[str, TimedSystemRanker] | None = None,
    encoder: TextEncoder | None = None,
    reranker: Reranker | None = None,
    n_resamples: int = DEFAULT_N_RESAMPLES,
    alpha: float = DEFAULT_ALPHA,
    stats_seed: int = DEFAULT_STATS_SEED,
    planned_comparisons: Sequence[tuple[str, str]] = DEFAULT_PLANNED_COMPARISONS,
    enforce_no_llm: bool = False,
) -> RetrievalEvalResult:
    """Evaluate retrieval systems on an already-loaded snapshot database connection."""
    if enforce_no_llm:
        assert_no_llm_imported()

    filtered_queries = [q for q in queries if q.split == split]
    if not filtered_queries:
        raise ValueError(f"No queries found for split={split!r}")

    canonical_systems = [canonicalize_system_name(s) for s in systems]
    if not canonical_systems:
        raise ValueError("At least one system is required")

    query_ids = [q.id for q in filtered_queries]
    qrels_map = build_qrels_map(qrels, query_ids=query_ids)
    judged_pairs = judged_pairs_from_qrels(qrels)

    active_encoder = resolve_eval_encoder(snapshot, encoder=encoder)
    service = SearchService(encoder=active_encoder, reranker=NoopReranker())
    rerank_service: SearchService | None = None
    reranker_label: str | None = None
    if "hybrid_cross_encoder" in canonical_systems:
        active_reranker = resolve_eval_reranker(snapshot, reranker=reranker)
        rerank_service = SearchService(encoder=active_encoder, reranker=active_reranker)
        if isinstance(active_reranker, DeterministicFakeReranker):
            reranker_label = "fake lexical-overlap reranker (made-up smoke corpus, no model): tests the plumbing only"
        elif reranker is None:
            limits = load_limits()
            rerank_cfg = limits.rerank
            reranker_label = f"{rerank_cfg.name} (ONNX), top {limits.retrieval.rerank_depth}" if rerank_cfg else None
        else:
            reranker_label = f"injected reranker ({type(active_reranker).__name__})"
    bm25_corpus = Bm25Corpus(snapshot.postings) if "bm25" in canonical_systems else None

    system_results: list[SystemEvalResult] = []
    ndcg_by_system: dict[str, dict[str, float]] = {}

    for sys_name in canonical_systems:
        ranked_by_query: dict[str, list[int]] = {}
        stage_samples: list[dict[str, float]] = []
        judged_per_query: dict[str, float] = {}
        unjudged_top10_ids: dict[str, list[int]] = {}
        total_top10 = 0
        total_judged_top10 = 0

        for query in filtered_queries:
            ranked_ids, stage_ms = _rank_system_timed(
                conn,
                service=service,
                rerank_service=rerank_service,
                bm25_corpus=bm25_corpus,
                query=query,
                system=sys_name,
                k=RECALL_K,
                extra_systems=extra_systems,
            )
            ranked_by_query[query.id] = ranked_ids
            stage_samples.append(stage_ms)

            top10 = ranked_ids[:TOP_K]
            missing_ids = [pid for pid in top10 if (query.id, pid) not in judged_pairs]
            judged_count = len(top10) - len(missing_ids)
            total_top10 += len(top10)
            total_judged_top10 += judged_count
            judged_per_query[query.id] = (judged_count / len(top10)) if top10 else 0.0
            if missing_ids:
                unjudged_top10_ids[query.id] = missing_ids

        if enforce_no_llm:
            assert_no_llm_imported()
        metric_scores = evaluate_ranx_metrics(qrels_map, ranked_by_query, query_ids=query_ids)

        ndcg_scores = metric_scores["ndcg_burges@10"]
        mrr_scores = metric_scores["mrr@10-l2"]
        p_scores = metric_scores["precision@10-l2"]
        recall_scores = metric_scores["recall@100-l2"]

        ndcg_by_system[sys_name] = ndcg_scores
        system_results.append(
            SystemEvalResult(
                system=sys_name,
                display_name=system_display_name(sys_name),
                ndcg_at_10=float(np.mean([ndcg_scores[qid] for qid in query_ids])),
                mrr_at_10=float(np.mean([mrr_scores[qid] for qid in query_ids])),
                p_at_10=float(np.mean([p_scores[qid] for qid in query_ids])),
                recall_at_100=float(np.mean([recall_scores[qid] for qid in query_ids])),
                judged_at_10=float(np.mean([judged_per_query[qid] for qid in query_ids])),
                total_top10=total_top10,
                total_judged_top10=total_judged_top10,
                stage_latencies=_summarize_stage_latencies(stage_samples),
                per_query_ndcg_at_10=ndcg_scores,
                per_query_mrr_at_10=mrr_scores,
                per_query_p_at_10=p_scores,
                per_query_recall_at_100=recall_scores,
                per_query_judged_at_10=judged_per_query,
                unjudged_top10_ids=unjudged_top10_ids,
            )
        )

    baseline_sys = "postgres_fulltext" if "postgres_fulltext" in canonical_systems else canonical_systems[0]
    active_planned = [
        (base, cand)
        for base, cand in planned_comparisons
        if base in ndcg_by_system and cand in ndcg_by_system and base != cand
    ]
    planned_set = set(active_planned)
    exploratory = [
        (baseline_sys, sys_name)
        for sys_name in canonical_systems
        if sys_name != baseline_sys and (baseline_sys, sys_name) not in planned_set
    ]
    comparisons = compare_systems(
        ndcg_by_system,
        query_ids=query_ids,
        planned_comparisons=active_planned,
        exploratory_comparisons=exploratory,
        metric="nDCG@10",
        n_resamples=n_resamples,
        alpha=alpha,
        seed=stats_seed,
    )

    if enforce_no_llm:
        assert_no_llm_imported()
    return RetrievalEvalResult(
        created_at=datetime.now(UTC),
        git_commit=current_git_commit(),
        split=split,
        is_synthetic=snapshot.manifest.is_synthetic,
        corpus_label="SYNTHETIC" if snapshot.manifest.is_synthetic else "real",
        snapshot_sha256=snapshot.manifest.parquet_sha256,
        posting_count=snapshot.manifest.posting_count,
        query_count=len(filtered_queries),
        query_ids=query_ids,
        baseline_system=baseline_sys,
        stats_seed=stats_seed,
        n_resamples=n_resamples,
        alpha=alpha,
        reranker_label=reranker_label,
        systems=system_results,
        comparisons=comparisons,
    )


def run_retrieval_eval(
    *,
    server_database_url: str,
    queries_path: Path = DEFAULT_QUERIES_PATH,
    qrels_path: Path = DEFAULT_QRELS_PATH,
    parquet_path: Path = DEFAULT_SNAPSHOT_PARQUET_PATH,
    manifest_path: Path = DEFAULT_SNAPSHOT_MANIFEST_PATH,
    split: EvalSplit = "dev",
    systems: Sequence[str] = RETRIEVAL_SYSTEMS,
    extra_systems: Mapping[str, TimedSystemRanker] | None = None,
    encoder: TextEncoder | None = None,
    reranker: Reranker | None = None,
    n_resamples: int = DEFAULT_N_RESAMPLES,
    alpha: float = DEFAULT_ALPHA,
    stats_seed: int = DEFAULT_STATS_SEED,
    planned_comparisons: Sequence[tuple[str, str]] = DEFAULT_PLANNED_COMPARISONS,
    block_network: bool = True,
    enforce_no_llm: bool = False,
) -> RetrievalEvalResult:
    """Validate queries/qrels/snapshot, load an isolated temporary eval DB, and evaluate `split`."""
    if enforce_no_llm:
        assert_no_llm_imported()
    queries = load_queries(queries_path, split=split)
    qrels = load_qrels(qrels_path)
    snapshot = load_snapshot(parquet_path=parquet_path, manifest_path=manifest_path)

    if block_network:
        with (
            block_nonlocal_sockets(),
            temporary_eval_database(server_database_url, snapshot) as eval_db,
            eval_db.pool.connection() as conn,
        ):
            return evaluate_on_snapshot_db(
                conn,
                snapshot=snapshot,
                queries=queries,
                qrels=qrels,
                split=split,
                systems=systems,
                extra_systems=extra_systems,
                encoder=encoder,
                reranker=reranker,
                n_resamples=n_resamples,
                alpha=alpha,
                stats_seed=stats_seed,
                planned_comparisons=planned_comparisons,
                enforce_no_llm=enforce_no_llm,
            )

    with temporary_eval_database(server_database_url, snapshot) as eval_db, eval_db.pool.connection() as conn:
        return evaluate_on_snapshot_db(
            conn,
            snapshot=snapshot,
            queries=queries,
            qrels=qrels,
            split=split,
            systems=systems,
            extra_systems=extra_systems,
            encoder=encoder,
            reranker=reranker,
            n_resamples=n_resamples,
            alpha=alpha,
            stats_seed=stats_seed,
            planned_comparisons=planned_comparisons,
            enforce_no_llm=enforce_no_llm,
        )
