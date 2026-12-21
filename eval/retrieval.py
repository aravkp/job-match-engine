"""Retrieval evaluation harness: full-text, BM25, exact vector, and hybrid RRF with ranx metrics."""

from __future__ import annotations

import hashlib
import ipaddress
import json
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
from typing import Any, Literal

import numpy as np
import psycopg
from numpy.typing import NDArray
from psycopg import Connection
from psycopg.rows import TupleRow
from pydantic import BaseModel, ConfigDict, Field, ValidationError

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
    SnapshotPosting,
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
    RoundAgreementResult,
    compare_systems,
    compute_regrade_kappa,
)
from jobmatch.config import FxConfig, LimitsConfig, LlmFieldsEnabled, load_fx, load_limits  # noqa: E402
from jobmatch.db.sql import get_query  # noqa: E402
from jobmatch.embed.onnx_encoder import TextEncoder  # noqa: E402
from jobmatch.extraction.llm import (  # noqa: E402
    PROMPT_VERSION,
    LlmPostingExtraction,
    verify_and_convert_extraction,
)
from jobmatch.extraction.merge import merge_fields  # noqa: E402
from jobmatch.extraction.rules import extract_rules  # noqa: E402
from jobmatch.models.extraction import ExtractedFields  # noqa: E402
from jobmatch.models.posting import NormalizedPosting, SourceKind  # noqa: E402
from jobmatch.models.search import Filters  # noqa: E402
from jobmatch.profile.feedback import compute_adjusted_embedding  # noqa: E402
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

FILTER_SYSTEM_DISPLAY_NAMES: dict[str, str] = {
    "no_filter": "No filter",
    "rules_filters": "Rules filters",
    "llm_filters": "LLM filters",
}

_ALL_LLM_FIELDS_ENABLED = LlmFieldsEnabled(
    title_norm=True,
    role_family=True,
    seniority=True,
    min_years=True,
    remote_type=True,
    countries=True,
    cities=True,
    eligible_countries=True,
    salary=True,
    visa_sponsorship=True,
    skills=True,
)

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


class FilterEvalResult(BaseModel):
    """Hard-constraint filter comparison (no filter vs rules filters vs LLM filters)."""

    model_config = ConfigDict(extra="forbid")

    query_count: int = Field(ge=1)
    query_ids: list[str]
    base_system: str
    llm_source: str
    llm_cached_postings: int = Field(default=0, ge=0)
    systems: list[SystemEvalResult]
    comparisons: list[ComparisonStats]
    note: str | None = None


class ColdStartSliceResult(BaseModel):
    """Retrieval metrics for one cold-start slice (query-only, form profile, or profile + feedback)."""

    model_config = ConfigDict(extra="forbid")

    slice_name: Literal["query_only", "profile_without_feedback", "profile_with_feedback"]
    display_name: str
    query_count: int = Field(ge=0)
    query_ids: list[str]
    evaluation_scope: str
    ndcg_at_10: float = Field(ge=0.0, le=1.0)
    mrr_at_10: float = Field(ge=0.0, le=1.0)
    p_at_10: float = Field(ge=0.0, le=1.0)
    recall_at_100: float = Field(ge=0.0, le=1.0)
    judged_at_10: float = Field(ge=0.0, le=1.0)
    stage_latencies: list[StageLatencySummary] = Field(default_factory=list)


class SimulatedFeedbackResult(BaseModel):
    """Offline simulation comparing profile ranking with vs without feedback shift on remaining items."""

    model_config = ConfigDict(extra="forbid")

    is_simulation: Literal[True] = True
    label: str = "Simulated feedback (offline simulation)"
    query_count: int = Field(ge=1)
    query_ids: list[str]
    base_system: str
    page_1_size: int = Field(ge=1)
    positive_weight: float = Field(ge=0.0)
    negative_weight: float = Field(ge=0.0)
    total_shown_removed: int = Field(ge=0)
    total_saved_events: int = Field(ge=0)
    total_dismissed_events: int = Field(ge=0)
    systems: list[SystemEvalResult]
    comparisons: list[ComparisonStats]
    note: str


class FeedbackWeightCandidate(BaseModel):
    """One dev-split grid point from `tune_feedback_weights`."""

    model_config = ConfigDict(extra="forbid")

    positive_weight: float = Field(ge=0.0)
    negative_weight: float = Field(ge=0.0)
    ndcg_at_10: float = Field(ge=0.0, le=1.0)
    mrr_at_10: float = Field(ge=0.0, le=1.0)
    delta_ndcg_at_10: float


class FeedbackWeightTuningResult(BaseModel):
    """Result of dev-only simulated-feedback weight tuning."""

    model_config = ConfigDict(extra="forbid")

    split: Literal["dev"] = "dev"
    is_simulation: Literal[True] = True
    best_positive_weight: float = Field(ge=0.0)
    best_negative_weight: float = Field(ge=0.0)
    candidates: list[FeedbackWeightCandidate]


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
    filter_eval: FilterEvalResult | None = None
    cold_start_slices: list[ColdStartSliceResult] = Field(default_factory=list)
    simulated_feedback: SimulatedFeedbackResult | None = None
    regrade_agreement: RoundAgreementResult | None = None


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


class _RollbackFilterUpdate(Exception):
    """Sentinel used to roll back temporary filter-column overrides inside a savepoint."""


def extract_hard_filters(query: EvalQuery) -> Filters | None:
    """Resolve explicit `Filters` or hard constraints from a persona `Profile` for filter eval."""
    if query.filters is not None:
        f = query.filters
        has_active = any(
            (
                bool(f.remote_types),
                bool(f.countries),
                bool(f.cities),
                bool(f.seniority),
                f.min_salary_inr is not None,
                f.apply_from is not None,
                f.include_unknown is False,
                f.include_unknown_remote_type is False,
                f.include_unknown_countries is False,
                f.include_unknown_cities is False,
                f.include_unknown_seniority is False,
                f.include_unknown_salary is False,
                f.include_unknown_apply_from is False,
            )
        )
        return f if has_active else None

    if query.profile is None:
        return None

    prof = query.profile
    seniority = list(prof.seniority) if prof.seniority else None
    min_salary_inr = prof.min_salary_inr
    apply_from = prof.apply_from
    countries = list(prof.locations.countries) if (prof.locations.countries and not prof.locations.remote_ok) else None
    cities = list(prof.locations.cities) if (prof.locations.cities and not prof.locations.remote_ok) else None
    if not any((seniority, min_salary_inr is not None, apply_from is not None, countries, cities)):
        return None
    return Filters(
        countries=countries,
        cities=cities,
        seniority=seniority,
        min_salary_inr=min_salary_inr,
        apply_from=apply_from,
    )


def _snapshot_posting_to_normalized(posting: SnapshotPosting) -> NormalizedPosting:
    source_kind: SourceKind | None = (
        posting.source_kind if posting.source_kind in {"greenhouse", "ashby", "lever", "hn"} else None  # type: ignore[assignment]
    )
    return NormalizedPosting(
        external_id=posting.external_id,
        url=posting.url,
        apply_url=posting.apply_url,
        title=posting.title,
        company=posting.company,
        company_norm=posting.company_norm,
        location_raw=posting.location_raw,
        description=posting.description,
        pay=None,
        posted_at=posting.posted_at,
        source_kind=source_kind,
        remote_type=posting.remote_type,
        content_hash=posting.content_hash,
    )


def _llm_cache_key_for_posting(*, model: str, prompt_version: str, content_hash: bytes) -> bytes:
    """Compute the `llm_cache.key` digest without importing `jobmatch.llm`."""
    canonical_schema = json.dumps(LlmPostingExtraction.model_json_schema(), sort_keys=True, separators=(",", ":"))
    envelope = json.dumps(
        [model.strip(), prompt_version.strip(), canonical_schema, content_hash.hex()],
        separators=(",", ":"),
    )
    return hashlib.sha256(envelope.encode("utf-8")).digest()


def load_cached_llm_fields_from_db(
    database_url: str,
    postings: Sequence[SnapshotPosting],
    *,
    fx: FxConfig | None = None,
    limits: LimitsConfig | None = None,
    prompt_version: str = PROMPT_VERSION,
) -> dict[int, ExtractedFields]:
    """Read cached `LlmPostingExtraction` rows from `llm_cache` without importing `jobmatch.llm`."""
    if not postings:
        return {}
    active_limits = load_limits() if limits is None else limits
    active_fx = load_fx() if fx is None else fx
    model = active_limits.llm.default_model

    posting_by_key: dict[bytes, SnapshotPosting] = {}
    for posting in postings:
        key = _llm_cache_key_for_posting(
            model=model,
            prompt_version=prompt_version,
            content_hash=posting.content_hash,
        )
        posting_by_key[key] = posting

    try:
        with psycopg.connect(database_url) as conn:
            rows = conn.execute(
                "SELECT key, response FROM llm_cache WHERE key = ANY(%(keys)s)",
                {"keys": list(posting_by_key.keys())},
            ).fetchall()
    except psycopg.Error:
        return {}

    extracted: dict[int, ExtractedFields] = {}
    for raw_key, raw_response in rows:
        snap_posting = posting_by_key.get(bytes(raw_key))
        if snap_posting is None:
            continue
        try:
            parsed = (
                LlmPostingExtraction.model_validate_json(raw_response)
                if isinstance(raw_response, str)
                else LlmPostingExtraction.model_validate(raw_response)
            )
        except (ValidationError, ValueError):
            continue
        extracted[snap_posting.posting_id] = verify_and_convert_extraction(
            parsed,
            _snapshot_posting_to_normalized(snap_posting),
            fx=active_fx,
            extraction_config=active_limits.extraction,
        )
    return extracted


def _apply_filter_columns_in_tx(
    conn: Connection[TupleRow],
    fields_by_posting_id: Mapping[int, ExtractedFields],
) -> None:
    update_sql = get_query("update_posting_filter_columns", "extraction.sql")
    for posting_id, fields in fields_by_posting_id.items():
        conn.execute(
            update_sql,
            {
                "posting_id": posting_id,
                "title_norm": fields.title_norm,
                "role_family": fields.role_family,
                "seniority": fields.seniority,
                "min_years": fields.min_years,
                "remote_type": fields.remote_type,
                "countries": fields.countries,
                "cities": fields.cities,
                "eligible_countries": fields.eligible_countries,
                "salary_min_inr": fields.salary_min_inr,
                "salary_max_inr": fields.salary_max_inr,
                "visa_sponsorship": fields.visa_sponsorship,
                "skills": fields.skills,
            },
        )


def _score_filter_system(
    conn: Connection[TupleRow],
    *,
    service: SearchService,
    hard_queries: Sequence[tuple[EvalQuery, Filters]],
    apply_filters: bool,
    system_name: str,
    qrels_map: Mapping[str, Mapping[str, int]],
    judged_pairs: set[tuple[str, int]],
) -> SystemEvalResult:
    query_ids = [q.id for q, _ in hard_queries]
    ranked_by_query: dict[str, list[int]] = {}
    stage_samples: list[dict[str, float]] = []
    judged_per_query: dict[str, float] = {}
    unjudged_top10_ids: dict[str, list[int]] = {}
    total_top10 = 0
    total_judged_top10 = 0

    for query, hard_filters in hard_queries:
        resp = service.search(
            conn,
            query=query.query,
            profile=query.profile,
            filters=hard_filters if apply_filters else None,
            k=RECALL_K,
            exact_vector=True,
            mode="hybrid",
        )
        ranked_ids = [r.posting_id for r in resp.results]
        ranked_by_query[query.id] = ranked_ids
        stage_samples.append(dict(resp.stage_ms))

        top10 = ranked_ids[:TOP_K]
        missing_ids = [pid for pid in top10 if (query.id, pid) not in judged_pairs]
        judged_count = len(top10) - len(missing_ids)
        total_top10 += len(top10)
        total_judged_top10 += judged_count
        judged_per_query[query.id] = (judged_count / len(top10)) if top10 else 0.0
        if missing_ids:
            unjudged_top10_ids[query.id] = missing_ids

    metric_scores = evaluate_ranx_metrics(qrels_map, ranked_by_query, query_ids=query_ids)
    ndcg_scores = metric_scores["ndcg_burges@10"]
    mrr_scores = metric_scores["mrr@10-l2"]
    p_scores = metric_scores["precision@10-l2"]
    recall_scores = metric_scores["recall@100-l2"]

    return SystemEvalResult(
        system=system_name,
        display_name=FILTER_SYSTEM_DISPLAY_NAMES.get(system_name, system_name),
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


def evaluate_filter_systems(
    conn: Connection[TupleRow],
    *,
    snapshot: LoadedSnapshot,
    queries: Sequence[EvalQuery],
    qrels: Sequence[QrelEntry],
    service: SearchService,
    base_system: str,
    llm_fields_by_posting_id: Mapping[int, ExtractedFields] | None = None,
    fx: FxConfig | None = None,
    n_resamples: int = DEFAULT_N_RESAMPLES,
    alpha: float = DEFAULT_ALPHA,
    stats_seed: int = DEFAULT_STATS_SEED,
) -> FilterEvalResult | None:
    """Compare no filter, rules filters, and LLM filters on queries with hard constraints."""
    hard_queries: list[tuple[EvalQuery, Filters]] = []
    for query in queries:
        hard_filters = extract_hard_filters(query)
        if hard_filters is not None:
            hard_queries.append((query, hard_filters))
    if not hard_queries:
        return None

    query_ids = [q.id for q, _ in hard_queries]
    qrels_map = build_qrels_map(qrels, query_ids=query_ids)
    judged_pairs = judged_pairs_from_qrels(qrels)
    active_fx = load_fx() if fx is None else fx

    # 1. No filter
    no_filter_res = _score_filter_system(
        conn,
        service=service,
        hard_queries=hard_queries,
        apply_filters=False,
        system_name="no_filter",
        qrels_map=qrels_map,
        judged_pairs=judged_pairs,
    )

    # 2. Rules-based filters (applied inside a rolled-back savepoint)
    rules_by_id: dict[int, ExtractedFields] = {
        p.posting_id: extract_rules(
            title=p.title,
            description=p.description,
            location_raw=p.location_raw,
            pay=None,
            fx=active_fx,
        )
        for p in snapshot.postings
    }
    rules_res: SystemEvalResult | None = None
    try:
        with conn.transaction():
            _apply_filter_columns_in_tx(conn, rules_by_id)
            rules_res = _score_filter_system(
                conn,
                service=service,
                hard_queries=hard_queries,
                apply_filters=True,
                system_name="rules_filters",
                qrels_map=qrels_map,
                judged_pairs=judged_pairs,
            )
            raise _RollbackFilterUpdate()
    except _RollbackFilterUpdate:
        pass
    if rules_res is None:
        raise RuntimeError("Rules filter evaluation did not produce a result")

    system_results: list[SystemEvalResult] = [no_filter_res, rules_res]

    # 3. LLM-extracted filters (from cached LLM outputs, or synthetic snapshot columns on smoke corpus)
    llm_source = "none"
    llm_cached_postings = len(llm_fields_by_posting_id) if llm_fields_by_posting_id else 0
    note: str | None = None

    if llm_fields_by_posting_id:
        llm_source = "llm_cache"
        merged_by_id: dict[int, ExtractedFields] = {}
        for p in snapshot.postings:
            rules_fields = rules_by_id[p.posting_id]
            llm_fields = llm_fields_by_posting_id.get(p.posting_id)
            merged_by_id[p.posting_id] = merge_fields(
                source=None,
                llm=llm_fields,
                rules=rules_fields,
                llm_fields_enabled=_ALL_LLM_FIELDS_ENABLED,
            ).fields
        llm_res: SystemEvalResult | None = None
        try:
            with conn.transaction():
                _apply_filter_columns_in_tx(conn, merged_by_id)
                llm_res = _score_filter_system(
                    conn,
                    service=service,
                    hard_queries=hard_queries,
                    apply_filters=True,
                    system_name="llm_filters",
                    qrels_map=qrels_map,
                    judged_pairs=judged_pairs,
                )
                raise _RollbackFilterUpdate()
        except _RollbackFilterUpdate:
            pass
        if llm_res is None:
            raise RuntimeError("LLM filter evaluation did not produce a result")
        system_results.append(llm_res)
    elif snapshot.manifest.is_synthetic:
        llm_source = "synthetic_snapshot"
        llm_cached_postings = len(snapshot.postings)
        note = (
            "SYNTHETIC smoke corpus: LLM filters row uses the synthetic snapshot's constructed fields (no LLM calls)."
        )
        llm_res_syn = _score_filter_system(
            conn,
            service=service,
            hard_queries=hard_queries,
            apply_filters=True,
            system_name="llm_filters",
            qrels_map=qrels_map,
            judged_pairs=judged_pairs,
        )
        system_results.append(llm_res_syn)
    else:
        note = "LLM filters not evaluated: no cached LLM extraction output found in llm_cache."

    ndcg_by_sys = {s.system: s.per_query_ndcg_at_10 for s in system_results}
    exploratory: list[tuple[str, str]] = [("no_filter", "rules_filters")]
    if "llm_filters" in ndcg_by_sys:
        exploratory.append(("no_filter", "llm_filters"))
        exploratory.append(("rules_filters", "llm_filters"))

    comparisons = compare_systems(
        ndcg_by_sys,
        query_ids=query_ids,
        planned_comparisons=(),
        exploratory_comparisons=exploratory,
        metric="nDCG@10",
        n_resamples=n_resamples,
        alpha=alpha,
        seed=stats_seed,
    )

    return FilterEvalResult(
        query_count=len(hard_queries),
        query_ids=query_ids,
        base_system=base_system,
        llm_source=llm_source,
        llm_cached_postings=llm_cached_postings,
        systems=system_results,
        comparisons=comparisons,
        note=note,
    )


def _score_query_batch(
    conn: Connection[TupleRow],
    *,
    service: SearchService,
    queries: Sequence[EvalQuery],
    qrels_map: Mapping[str, Mapping[str, int]],
    judged_pairs: set[tuple[str, int]],
    system_name: str,
    display_name: str,
    query_vectors: Mapping[str, Sequence[float] | NDArray[np.float32]] | None = None,
    exclude_ids_by_query: Mapping[str, Sequence[int]] | None = None,
) -> tuple[SystemEvalResult, dict[str, list[int]]]:
    query_ids = [q.id for q in queries]
    ranked_by_query: dict[str, list[int]] = {}
    stage_samples: list[dict[str, float]] = []
    judged_per_query: dict[str, float] = {}
    unjudged_top10_ids: dict[str, list[int]] = {}
    total_top10 = 0
    total_judged_top10 = 0

    for query in queries:
        qvec = query_vectors.get(query.id) if query_vectors is not None else None
        excluded = exclude_ids_by_query.get(query.id) if exclude_ids_by_query is not None else None
        resp = service.search(
            conn,
            query=query.query,
            profile=query.profile,
            filters=query.filters,
            k=RECALL_K,
            exact_vector=True,
            query_vector=qvec,
            mode="hybrid",
            exclude_posting_ids=excluded,
        )
        ranked_ids = [r.posting_id for r in resp.results]
        ranked_by_query[query.id] = ranked_ids
        stage_samples.append(dict(resp.stage_ms))

        top10 = ranked_ids[:TOP_K]
        missing_ids = [pid for pid in top10 if (query.id, pid) not in judged_pairs]
        judged_count = len(top10) - len(missing_ids)
        total_top10 += len(top10)
        total_judged_top10 += judged_count
        judged_per_query[query.id] = (judged_count / len(top10)) if top10 else 0.0
        if missing_ids:
            unjudged_top10_ids[query.id] = missing_ids

    metric_scores = evaluate_ranx_metrics(qrels_map, ranked_by_query, query_ids=query_ids)
    ndcg_scores = metric_scores["ndcg_burges@10"]
    mrr_scores = metric_scores["mrr@10-l2"]
    p_scores = metric_scores["precision@10-l2"]
    recall_scores = metric_scores["recall@100-l2"]

    result = SystemEvalResult(
        system=system_name,
        display_name=display_name,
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
    return result, ranked_by_query


def evaluate_personalisation(
    conn: Connection[TupleRow],
    *,
    snapshot: LoadedSnapshot,
    queries: Sequence[EvalQuery],
    qrels: Sequence[QrelEntry],
    service: SearchService,
    encoder: TextEncoder,
    base_system: str,
    positive_weight: float | None = None,
    negative_weight: float | None = None,
    page_1_size: int = TOP_K,
    n_resamples: int = DEFAULT_N_RESAMPLES,
    alpha: float = DEFAULT_ALPHA,
    stats_seed: int = DEFAULT_STATS_SEED,
) -> tuple[list[ColdStartSliceResult], SimulatedFeedbackResult | None]:
    """Evaluate the three cold-start slices and the offline simulated-feedback comparison."""
    fb_cfg = load_limits().feedback
    pos_w = fb_cfg.positive_weight if positive_weight is None else positive_weight
    neg_w = fb_cfg.negative_weight if negative_weight is None else negative_weight

    all_qids = [q.id for q in queries]
    qrels_map = build_qrels_map(qrels, query_ids=all_qids)
    judged_pairs = judged_pairs_from_qrels(qrels)
    emb_by_id: dict[int, list[float]] = {
        p.posting_id: p.embedding for p in snapshot.postings if p.embedding is not None
    }

    query_only_queries = [q for q in queries if q.profile is None]
    profile_queries = [q for q in queries if q.profile is not None]

    slices: list[ColdStartSliceResult] = []
    if query_only_queries:
        qo_res, _ = _score_query_batch(
            conn,
            service=service,
            queries=query_only_queries,
            qrels_map=qrels_map,
            judged_pairs=judged_pairs,
            system_name="query_only",
            display_name="Query only (no profile)",
        )
        slices.append(
            ColdStartSliceResult(
                slice_name="query_only",
                display_name="Query only (no profile)",
                query_count=len(query_only_queries),
                query_ids=[q.id for q in query_only_queries],
                evaluation_scope="full snapshot",
                ndcg_at_10=qo_res.ndcg_at_10,
                mrr_at_10=qo_res.mrr_at_10,
                p_at_10=qo_res.p_at_10,
                recall_at_100=qo_res.recall_at_100,
                judged_at_10=qo_res.judged_at_10,
                stage_latencies=qo_res.stage_latencies,
            )
        )

    sim_result: SimulatedFeedbackResult | None = None
    if profile_queries:
        base_vectors: dict[str, Sequence[float] | NDArray[np.float32]] = {
            q.id: encoder.encode_query(q.effective_query_text()) for q in profile_queries
        }
        prof_no_fb_res, page1_ranked = _score_query_batch(
            conn,
            service=service,
            queries=profile_queries,
            qrels_map=qrels_map,
            judged_pairs=judged_pairs,
            system_name="profile_without_feedback",
            display_name="Form profile (no feedback)",
            query_vectors=base_vectors,
        )
        slices.append(
            ColdStartSliceResult(
                slice_name="profile_without_feedback",
                display_name="Form profile (no feedback)",
                query_count=len(profile_queries),
                query_ids=[q.id for q in profile_queries],
                evaluation_scope="full snapshot",
                ndcg_at_10=prof_no_fb_res.ndcg_at_10,
                mrr_at_10=prof_no_fb_res.mrr_at_10,
                p_at_10=prof_no_fb_res.p_at_10,
                recall_at_100=prof_no_fb_res.recall_at_100,
                judged_at_10=prof_no_fb_res.judged_at_10,
                stage_latencies=prof_no_fb_res.stage_latencies,
            )
        )

        # Simulated feedback: save grade-3 and dismiss grade-0 items on page 1,
        # remove all page-1 items in BOTH arms, and compare without_shift vs with_shift.
        shown_by_query: dict[str, list[int]] = {}
        remaining_qrels: dict[str, dict[str, int]] = {}
        shifted_vectors: dict[str, Sequence[float] | NDArray[np.float32]] = {}
        total_shown_removed = 0
        total_saved = 0
        total_dismissed = 0

        for q in profile_queries:
            page_1 = page1_ranked[q.id][:page_1_size]
            shown_by_query[q.id] = page_1
            total_shown_removed += len(page_1)
            shown_set = set(page_1)

            qrel_for_q = qrels_map.get(q.id, {})
            saved_ids = [pid for pid in page_1 if qrel_for_q.get(str(pid)) == 3]
            dismissed_ids = [pid for pid in page_1 if qrel_for_q.get(str(pid)) == 0]
            total_saved += len(saved_ids)
            total_dismissed += len(dismissed_ids)

            pos_vecs = [emb_by_id[pid] for pid in saved_ids if pid in emb_by_id]
            neg_vecs = [emb_by_id[pid] for pid in dismissed_ids if pid in emb_by_id]
            shifted_vectors[q.id] = compute_adjusted_embedding(
                base_vectors[q.id],
                positive_embeddings=pos_vecs,
                negative_embeddings=neg_vecs,
                positive_weight=pos_w,
                negative_weight=neg_w,
            )
            remaining_qrels[q.id] = {
                pid_str: grade for pid_str, grade in qrel_for_q.items() if int(pid_str) not in shown_set
            }

        without_shift_res, _ = _score_query_batch(
            conn,
            service=service,
            queries=profile_queries,
            qrels_map=remaining_qrels,
            judged_pairs=judged_pairs,
            system_name="without_shift",
            display_name="Without shift (simulation)",
            query_vectors=base_vectors,
            exclude_ids_by_query=shown_by_query,
        )
        with_shift_res, _ = _score_query_batch(
            conn,
            service=service,
            queries=profile_queries,
            qrels_map=remaining_qrels,
            judged_pairs=judged_pairs,
            system_name="with_shift",
            display_name="With feedback shift (simulation)",
            query_vectors=shifted_vectors,
            exclude_ids_by_query=shown_by_query,
        )

        slices.append(
            ColdStartSliceResult(
                slice_name="profile_with_feedback",
                display_name="Profile + feedback (simulation)",
                query_count=len(profile_queries),
                query_ids=[q.id for q in profile_queries],
                evaluation_scope="remaining postings (page 1 removed)",
                ndcg_at_10=with_shift_res.ndcg_at_10,
                mrr_at_10=with_shift_res.mrr_at_10,
                p_at_10=with_shift_res.p_at_10,
                recall_at_100=with_shift_res.recall_at_100,
                judged_at_10=with_shift_res.judged_at_10,
                stage_latencies=with_shift_res.stage_latencies,
            )
        )

        profile_qids = [q.id for q in profile_queries]
        sim_comparisons = compare_systems(
            {
                "without_shift": without_shift_res.per_query_ndcg_at_10,
                "with_shift": with_shift_res.per_query_ndcg_at_10,
            },
            query_ids=profile_qids,
            planned_comparisons=(),
            exploratory_comparisons=[("without_shift", "with_shift")],
            metric="nDCG@10",
            n_resamples=n_resamples,
            alpha=alpha,
            seed=stats_seed,
        )
        sim_note = (
            "Offline simulation: page-1 grade-3 items saved and grade-0 items dismissed; "
            f"all {total_shown_removed} already-shown page-1 postings removed in both arms "
            f"(weights pos={pos_w:.2f}, neg={neg_w:.2f}). Not an online user test."
        )
        sim_result = SimulatedFeedbackResult(
            query_count=len(profile_queries),
            query_ids=profile_qids,
            base_system=base_system,
            page_1_size=page_1_size,
            positive_weight=pos_w,
            negative_weight=neg_w,
            total_shown_removed=total_shown_removed,
            total_saved_events=total_saved,
            total_dismissed_events=total_dismissed,
            systems=[without_shift_res, with_shift_res],
            comparisons=sim_comparisons,
            note=sim_note,
        )

    return slices, sim_result


def tune_feedback_weights(
    conn: Connection[TupleRow],
    *,
    snapshot: LoadedSnapshot,
    queries: Sequence[EvalQuery],
    qrels: Sequence[QrelEntry],
    service: SearchService,
    encoder: TextEncoder,
    split: EvalSplit = "dev",
    base_system: str = "hybrid_cross_encoder",
    positive_candidates: Sequence[float] = (0.25, 0.5, 0.75, 1.0),
    negative_candidates: Sequence[float] = (0.0, 0.15, 0.3),
    n_resamples: int = 1_000,
    alpha: float = DEFAULT_ALPHA,
    stats_seed: int = DEFAULT_STATS_SEED,
) -> FeedbackWeightTuningResult:
    """Tune feedback shift weights on the dev split only using the offline simulation."""
    if split != "dev":
        raise ValueError(f"Feedback weights may only be tuned on the 'dev' split (got {split!r})")

    dev_queries = [q for q in queries if q.split == "dev"]
    candidates: list[FeedbackWeightCandidate] = []
    for pos_w in positive_candidates:
        for neg_w in negative_candidates:
            _, sim = evaluate_personalisation(
                conn,
                snapshot=snapshot,
                queries=dev_queries,
                qrels=qrels,
                service=service,
                encoder=encoder,
                base_system=base_system,
                positive_weight=float(pos_w),
                negative_weight=float(neg_w),
                n_resamples=n_resamples,
                alpha=alpha,
                stats_seed=stats_seed,
            )
            if sim is None:
                raise ValueError("Cannot tune feedback weights: no persona queries in dev split")
            without_res, with_res = sim.systems[0], sim.systems[1]
            candidates.append(
                FeedbackWeightCandidate(
                    positive_weight=float(pos_w),
                    negative_weight=float(neg_w),
                    ndcg_at_10=with_res.ndcg_at_10,
                    mrr_at_10=with_res.mrr_at_10,
                    delta_ndcg_at_10=with_res.ndcg_at_10 - without_res.ndcg_at_10,
                )
            )

    best = max(
        candidates,
        key=lambda c: (
            round(c.ndcg_at_10, 9),
            round(c.mrr_at_10, 9),
            -abs(c.positive_weight - 0.75) - abs(c.negative_weight - 0.15),
        ),
    )
    return FeedbackWeightTuningResult(
        best_positive_weight=best.positive_weight,
        best_negative_weight=best.negative_weight,
        candidates=candidates,
    )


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
    llm_fields_by_posting_id: Mapping[int, ExtractedFields] | None = None,
    include_filter_eval: bool = True,
    include_personalisation_eval: bool = True,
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

    filter_eval: FilterEvalResult | None = None
    if include_filter_eval:
        filter_service = rerank_service if rerank_service is not None else service
        filter_base_system = "hybrid_cross_encoder" if rerank_service is not None else "hybrid"
        filter_eval = evaluate_filter_systems(
            conn,
            snapshot=snapshot,
            queries=filtered_queries,
            qrels=qrels,
            service=filter_service,
            base_system=filter_base_system,
            llm_fields_by_posting_id=llm_fields_by_posting_id,
            n_resamples=n_resamples,
            alpha=alpha,
            stats_seed=stats_seed,
        )

    cold_start_slices: list[ColdStartSliceResult] = []
    simulated_feedback: SimulatedFeedbackResult | None = None
    if include_personalisation_eval:
        pers_service = rerank_service if rerank_service is not None else service
        pers_base_system = "hybrid_cross_encoder" if rerank_service is not None else "hybrid"
        cold_start_slices, simulated_feedback = evaluate_personalisation(
            conn,
            snapshot=snapshot,
            queries=filtered_queries,
            qrels=qrels,
            service=pers_service,
            encoder=active_encoder,
            base_system=pers_base_system,
            n_resamples=n_resamples,
            alpha=alpha,
            stats_seed=stats_seed,
        )

    regrade_agreement = compute_regrade_kappa(qrels, query_ids=set(query_ids))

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
        filter_eval=filter_eval,
        cold_start_slices=cold_start_slices,
        simulated_feedback=simulated_feedback,
        regrade_agreement=regrade_agreement,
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
    llm_fields_by_posting_id: Mapping[int, ExtractedFields] | None = None,
    include_filter_eval: bool = True,
    include_personalisation_eval: bool = True,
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

    resolved_llm_fields = llm_fields_by_posting_id
    if include_filter_eval and resolved_llm_fields is None and not snapshot.manifest.is_synthetic:
        resolved_llm_fields = load_cached_llm_fields_from_db(server_database_url, snapshot.postings)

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
                llm_fields_by_posting_id=resolved_llm_fields,
                include_filter_eval=include_filter_eval,
                include_personalisation_eval=include_personalisation_eval,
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
            llm_fields_by_posting_id=resolved_llm_fields,
            include_filter_eval=include_filter_eval,
            include_personalisation_eval=include_personalisation_eval,
            n_resamples=n_resamples,
            alpha=alpha,
            stats_seed=stats_seed,
            planned_comparisons=planned_comparisons,
            enforce_no_llm=enforce_no_llm,
        )
