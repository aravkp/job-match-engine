"""Single entry point for hybrid job search, ranking, feature extraction, and reasons (no LLM)."""

from __future__ import annotations

import threading
import time
from collections.abc import Sequence
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from psycopg import Connection
from psycopg.rows import TupleRow

from jobmatch.config import EmbeddingConfig, RerankModelConfig, RetrievalConfig, load_limits
from jobmatch.db.sql import get_query
from jobmatch.embed.fetch import ModelFilesMissingError, ModelIntegrityError
from jobmatch.embed.onnx_encoder import OnnxEncoder, TextEncoder
from jobmatch.extraction.skills import extract_skills
from jobmatch.logging import log_event
from jobmatch.models.extraction import Seniority
from jobmatch.models.posting import RemoteType
from jobmatch.models.profile import Profile
from jobmatch.models.search import (
    Filters,
    RetrieverHit,
    SearchResponse,
    SearchResult,
    StageScores,
)
from jobmatch.profile.to_query import profile_to_query
from jobmatch.search.features import PostingRecord, build_reasons, compute_match_features
from jobmatch.search.fulltext import fulltext_search
from jobmatch.search.fusion import FusedCandidate, rrf_fuse
from jobmatch.search.rerank import (
    RERANK_UNAVAILABLE_FLAG,
    NoopReranker,
    OnnxReranker,
    RerankCandidate,
    Reranker,
    RerankOutput,
    format_rerank_document_text,
)
from jobmatch.search.vector import vector_search

_DEFAULT_K = 10
SearchMode = Literal["hybrid", "fulltext", "vector"]

_ENCODER_CACHE_LOCK = threading.Lock()
_ENCODER_CACHE: dict[tuple[int, str, str], OnnxEncoder] = {}
_RERANKER_CACHE_LOCK = threading.Lock()
_RERANKER_CACHE: dict[tuple[str, str, str, int, int], OnnxReranker] = {}
# Keys whose model failed to load: not retried per request (hashing the 91 MB model costs real time).
_RERANKER_FAILED: set[tuple[str, str, str, int, int]] = set()


class RerankerUnavailableError(RuntimeError):
    """The pinned reranker could not be loaded (missing or mismatched files)."""


def _get_default_encoder(embedding_config: EmbeddingConfig) -> OnnxEncoder:
    cache_key = (
        embedding_config.model_id,
        embedding_config.local_dir,
        embedding_config.files.model.sha256,
    )
    with _ENCODER_CACHE_LOCK:
        cached = _ENCODER_CACHE.get(cache_key)
        if cached is not None:
            return cached
        encoder = OnnxEncoder(embedding_config)
        _ENCODER_CACHE[cache_key] = encoder
        return encoder


def _get_default_reranker(
    rerank_config: RerankModelConfig,
    retrieval_config: RetrievalConfig,
) -> OnnxReranker:
    # Files are SHA-256 verified once, when OnnxReranker is first built; a cache hit skips the hash.
    cache_key = (
        rerank_config.local_dir,
        rerank_config.files.model.sha256,
        rerank_config.files.tokenizer.sha256,
        retrieval_config.rerank_doc_tokens,
        rerank_config.batch_size,
    )
    with _RERANKER_CACHE_LOCK:
        cached = _RERANKER_CACHE.get(cache_key)
        if cached is not None:
            return cached
        if cache_key in _RERANKER_FAILED:
            raise RerankerUnavailableError("reranker model failed to load earlier in this process")
        try:
            reranker = OnnxReranker(rerank_config, retrieval_config=retrieval_config)
        except (ModelFilesMissingError, ModelIntegrityError, OSError, RuntimeError, ValueError) as exc:
            _RERANKER_FAILED.add(cache_key)
            log_event("search.rerank.unavailable", error_type=type(exc).__name__)
            raise RerankerUnavailableError(type(exc).__name__) from exc
        _RERANKER_CACHE[cache_key] = reranker
        return reranker


def _resolve_effective_query(
    *,
    query: str | None,
    profile: Profile | None,
    profile_text: str | None,
) -> str:
    query_clean = query.strip() if query is not None else ""
    profile_part = ""
    if profile is not None:
        profile_part = profile_to_query(profile)
    elif profile_text is not None:
        profile_part = profile_text.strip()

    if query_clean and profile_part:
        return f"{query_clean} {profile_part}"
    if query_clean:
        return query_clean
    if profile_part:
        return profile_part
    raise ValueError("At least one of query, profile, or profile_text must be non-empty")


def load_postings_map(conn: Connection[TupleRow], posting_ids: Sequence[int]) -> dict[int, PostingRecord]:
    if not posting_ids:
        return {}
    rows = conn.execute(
        get_query("get_postings_by_ids", "search.sql"),
        {"posting_ids": list(posting_ids)},
    ).fetchall()
    records: dict[int, PostingRecord] = {}
    for row in rows:
        posting_id = int(row[0])
        remote_raw: RemoteType | None = row[6]
        seniority_raw: Seniority | None = row[10]
        records[posting_id] = PostingRecord(
            posting_id=posting_id,
            title=str(row[1]),
            company=str(row[2]),
            location=str(row[3]) if row[3] is not None else None,
            source_url=str(row[4]),
            apply_url=str(row[5]) if row[5] is not None else None,
            remote_type=remote_raw,
            countries=[str(x) for x in row[7]] if row[7] is not None else None,
            cities=[str(x) for x in row[8]] if row[8] is not None else None,
            eligible_countries=[str(x) for x in row[9]] if row[9] is not None else None,
            seniority=seniority_raw,
            min_years=int(row[11]) if row[11] is not None else None,
            salary_min_inr=int(row[12]) if row[12] is not None else None,
            salary_max_inr=int(row[13]) if row[13] is not None else None,
            skills=[str(x) for x in row[14]] if row[14] is not None else [],
            posted_at=row[15],
        )
    return records


def _load_rerank_doc_map(
    conn: Connection[TupleRow],
    posting_ids: Sequence[int],
    *,
    max_tokens: int,
) -> dict[int, str]:
    if not posting_ids:
        return {}
    rows = conn.execute(
        get_query("get_rerank_texts_by_ids", "search.sql"),
        {"posting_ids": list(posting_ids)},
    ).fetchall()
    docs: dict[int, str] = {}
    for row in rows:
        posting_id = int(row[0])
        skills = [str(x) for x in row[4]] if row[4] is not None else []
        docs[posting_id] = format_rerank_document_text(
            title=str(row[1]),
            company=str(row[2]),
            location=str(row[3]) if row[3] is not None else None,
            skills=skills,
            description=str(row[5]),
            max_tokens=max_tokens,
        )
    return docs


def _apply_rerank(
    conn: Connection[TupleRow],
    *,
    effective_query: str,
    fused: list[FusedCandidate],
    reranker: Reranker,
    rerank_depth: int,
    rerank_doc_tokens: int,
    timeout_ms: int,
) -> tuple[list[tuple[FusedCandidate, float | None, int | None]], list[str]]:
    head = fused[:rerank_depth]
    tail = fused[rerank_depth:]
    if not head:
        return [], []

    doc_texts = (
        {}
        if isinstance(reranker, NoopReranker)
        else _load_rerank_doc_map(
            conn,
            [c.posting_id for c in head],
            max_tokens=rerank_doc_tokens,
        )
    )
    rerank_inputs = [
        RerankCandidate(
            posting_id=c.posting_id,
            rrf_score=c.rrf_score,
            rrf_rank=c.rrf_rank,
            doc_text=doc_texts.get(c.posting_id, ""),
        )
        for c in head
    ]
    try:
        outputs, rerank_degraded = reranker.rerank(effective_query, rerank_inputs, timeout_ms=timeout_ms)
    except Exception as exc:  # a broken reranker must never fail the search: keep the fused order
        log_event("search.rerank.failed", error_type=type(exc).__name__)
        outputs = [RerankOutput(posting_id=c.posting_id, score=None) for c in rerank_inputs]
        rerank_degraded = [RERANK_UNAVAILABLE_FLAG]

    head_by_id = {c.posting_id: c for c in head}
    ordered_head: list[tuple[FusedCandidate, float | None, int | None]] = []
    seen_ids: set[int] = set()
    for out in outputs:
        candidate = head_by_id.get(out.posting_id)
        if candidate is None or out.posting_id in seen_ids:
            continue
        seen_ids.add(out.posting_id)
        rerank_rank = (len(ordered_head) + 1) if out.score is not None else None
        ordered_head.append((candidate, out.score, rerank_rank))

    for candidate in head:
        if candidate.posting_id not in seen_ids:
            ordered_head.append((candidate, None, None))

    ordered_tail = [(candidate, None, None) for candidate in tail]
    return [*ordered_head, *ordered_tail], list(rerank_degraded)


class SearchService:
    """Configurable search service orchestrating full-text, vector, RRF, rerank, and feature reasons."""

    def __init__(
        self,
        *,
        encoder: TextEncoder | None = None,
        reranker: Reranker | None = None,
        retrieval_config: RetrievalConfig | None = None,
        embedding_config: EmbeddingConfig | None = None,
        rerank_config: RerankModelConfig | None = None,
    ) -> None:
        limits = load_limits()
        self._encoder = encoder
        self._reranker = reranker
        self._retrieval_config = limits.retrieval if retrieval_config is None else retrieval_config
        self._embedding_config = limits.embedding if embedding_config is None else embedding_config
        self._rerank_config = limits.rerank if rerank_config is None else rerank_config

    def _resolve_reranker(self, *, mode: SearchMode) -> tuple[Reranker, list[str]]:
        if mode != "hybrid":
            return NoopReranker(), []
        if self._reranker is not None:
            return self._reranker, []
        if self._rerank_config is None:
            return NoopReranker(), []
        try:
            return _get_default_reranker(self._rerank_config, self._retrieval_config), []
        except RerankerUnavailableError:
            return NoopReranker(), [RERANK_UNAVAILABLE_FLAG]

    def search(
        self,
        conn: Connection[TupleRow],
        *,
        query: str | None = None,
        profile: Profile | None = None,
        profile_text: str | None = None,
        filters: Filters | None = None,
        k: int = _DEFAULT_K,
        debug: bool = False,
        exact_vector: bool = False,
        query_vector: Sequence[float] | NDArray[np.float32] | None = None,
        mode: SearchMode = "hybrid",
        exclude_posting_ids: Sequence[int] | None = None,
    ) -> SearchResponse:
        """Execute hybrid (or single-retriever) search and return ranked results with feature-based reasons."""
        if k <= 0:
            raise ValueError("k must be > 0")
        if mode not in {"hybrid", "fulltext", "vector"}:
            raise ValueError(f"Unsupported search mode: {mode!r}")

        t_total_start = time.perf_counter()
        effective_query = _resolve_effective_query(
            query=query,
            profile=profile,
            profile_text=profile_text,
        )

        degraded: list[str] = []
        stage_ms: dict[str, float] = {}
        retriever_limit = max(self._retrieval_config.candidates_per_retriever, k)

        # Stage 1a: Full-text retrieval
        fts_hits: list[RetrieverHit] = []
        if mode in {"hybrid", "fulltext"}:
            t_fts = time.perf_counter()
            fts_res = fulltext_search(
                conn,
                effective_query,
                filters=filters,
                limit=retriever_limit,
                max_df_ratio=self._retrieval_config.fts_max_df_ratio,
                exclude_posting_ids=exclude_posting_ids,
            )
            fts_hits = fts_res.hits
            stage_ms["fulltext"] = round((time.perf_counter() - t_fts) * 1000.0, 3)
        else:
            stage_ms["fulltext"] = 0.0

        # Stage 1b: Vector retrieval (falls back gracefully to full-text only when embedding model unavailable)
        vec_hits: list[RetrieverHit] = []
        if mode in {"hybrid", "vector"}:
            t_vec = time.perf_counter()
            encoded_query_vec: Sequence[float] | NDArray[np.float32] | None = query_vector
            if encoded_query_vec is None:
                try:
                    active_encoder = (
                        self._encoder if self._encoder is not None else _get_default_encoder(self._embedding_config)
                    )
                    encoded_query_vec = active_encoder.encode_query(effective_query)
                except (ModelFilesMissingError, ModelIntegrityError, OSError, RuntimeError):
                    degraded.append("embedding_unavailable")
                    encoded_query_vec = None

            if encoded_query_vec is not None:
                vec_res = vector_search(
                    conn,
                    encoded_query_vec,
                    filters=filters,
                    limit=retriever_limit,
                    ef_search=self._retrieval_config.ef_search,
                    embedding_config=self._embedding_config,
                    exact=exact_vector,
                    exclude_posting_ids=exclude_posting_ids,
                )
                vec_hits = vec_res.hits
            stage_ms["vector"] = round((time.perf_counter() - t_vec) * 1000.0, 3)
        else:
            stage_ms["vector"] = 0.0

        # Stage 2: RRF fusion
        t_fuse = time.perf_counter()
        fused = rrf_fuse(
            fulltext_hits=fts_hits,
            vector_hits=vec_hits,
            rrf_k=self._retrieval_config.rrf_k,
        )
        stage_ms["fusion"] = round((time.perf_counter() - t_fuse) * 1000.0, 3)

        # Stage 3: Cross-encoder rerank (hybrid mode only; falls back cleanly on timeout/missing weights)
        t_rerank = time.perf_counter()
        active_reranker, rerank_init_degraded = self._resolve_reranker(mode=mode)
        for flag in rerank_init_degraded:
            if flag not in degraded:
                degraded.append(flag)
        reranked, rerank_degraded = _apply_rerank(
            conn,
            effective_query=effective_query,
            fused=fused,
            reranker=active_reranker,
            rerank_depth=self._retrieval_config.rerank_depth,
            rerank_doc_tokens=self._retrieval_config.rerank_doc_tokens,
            timeout_ms=self._retrieval_config.rerank_timeout_ms,
        )
        for flag in rerank_degraded:
            if flag not in degraded:
                degraded.append(flag)
        stage_ms["rerank"] = round((time.perf_counter() - t_rerank) * 1000.0, 3)

        # Stage 4: Hydrate top-k and compute deterministic features & reasons
        t_feat = time.perf_counter()
        top_candidates = reranked[:k]
        postings_by_id = load_postings_map(conn, [c.posting_id for c, _, _ in top_candidates])
        query_skills = extract_skills(effective_query)

        results: list[SearchResult] = []
        for candidate, rerank_score, rerank_rank in top_candidates:
            posting = postings_by_id.get(candidate.posting_id)
            if posting is None:
                continue
            features = compute_match_features(
                posting,
                query_skills=query_skills,
                profile=profile,
                filters=filters,
            )
            reasons = build_reasons(features, filters=filters, profile=profile)
            scores = (
                StageScores(
                    fulltext_score=candidate.fulltext_score,
                    fulltext_rank=candidate.fulltext_rank,
                    vector_score=candidate.vector_score,
                    vector_rank=candidate.vector_rank,
                    rrf_score=candidate.rrf_score,
                    rrf_rank=candidate.rrf_rank,
                    rerank_score=rerank_score,
                    rerank_rank=rerank_rank,
                )
                if debug
                else None
            )
            results.append(
                SearchResult(
                    posting_id=posting.posting_id,
                    title=posting.title,
                    company=posting.company,
                    location=posting.location,
                    source_url=posting.source_url,
                    apply_url=posting.apply_url,
                    remote_type=posting.remote_type,
                    seniority=posting.seniority,
                    min_years=posting.min_years,
                    salary_min_inr=posting.salary_min_inr,
                    salary_max_inr=posting.salary_max_inr,
                    skills=posting.skills,
                    posted_at=posting.posted_at,
                    not_stated=list(features.not_stated),
                    reasons=reasons,
                    features=features,
                    stage_scores=scores,
                )
            )
        stage_ms["features"] = round((time.perf_counter() - t_feat) * 1000.0, 3)
        stage_ms["total"] = round((time.perf_counter() - t_total_start) * 1000.0, 3)

        log_event(
            "search.completed",
            mode=mode,
            result_count=len(results),
            fts_hits=len(fts_hits),
            vector_hits=len(vec_hits),
            exact_vector=exact_vector,
            degraded=",".join(degraded) if degraded else None,
            total_ms=stage_ms["total"],
        )

        return SearchResponse(
            results=results,
            degraded=degraded,
            stage_ms=stage_ms,
            effective_query=effective_query,
        )


def search(
    conn: Connection[TupleRow],
    *,
    query: str | None = None,
    profile: Profile | None = None,
    profile_text: str | None = None,
    filters: Filters | None = None,
    k: int = _DEFAULT_K,
    debug: bool = False,
    exact_vector: bool = False,
    encoder: TextEncoder | None = None,
    reranker: Reranker | None = None,
    retrieval_config: RetrievalConfig | None = None,
    embedding_config: EmbeddingConfig | None = None,
    rerank_config: RerankModelConfig | None = None,
    query_vector: Sequence[float] | NDArray[np.float32] | None = None,
    mode: SearchMode = "hybrid",
    exclude_posting_ids: Sequence[int] | None = None,
) -> SearchResponse:
    """Single entry point for hybrid search, ranking, and feature-based reasons."""
    service = SearchService(
        encoder=encoder,
        reranker=reranker,
        retrieval_config=retrieval_config,
        embedding_config=embedding_config,
        rerank_config=rerank_config,
    )
    return service.search(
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
        exclude_posting_ids=exclude_posting_ids,
    )
