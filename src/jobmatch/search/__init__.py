"""Hybrid search, RRF fusion, filtering, and feature-based match reasons."""

from jobmatch.search.features import PostingRecord, build_reasons, compute_match_features
from jobmatch.search.filters import build_posting_filter_sql
from jobmatch.search.fulltext import FulltextSearchResult, build_fulltext_search_sql, fulltext_search
from jobmatch.search.fusion import FusedCandidate, rrf_fuse
from jobmatch.search.rerank import (
    RERANK_BUSY_FLAG,
    RERANK_TIMEOUT_FLAG,
    RERANK_UNAVAILABLE_FLAG,
    NoopReranker,
    OnnxReranker,
    PairScorer,
    RerankCandidate,
    Reranker,
    RerankOutput,
    format_rerank_document_text,
)
from jobmatch.search.service import SearchService, search
from jobmatch.search.vector import VectorSearchResult, build_vector_search_sql, explain_vector_search, vector_search

__all__ = [
    "FulltextSearchResult",
    "FusedCandidate",
    "NoopReranker",
    "OnnxReranker",
    "PairScorer",
    "PostingRecord",
    "RERANK_BUSY_FLAG",
    "RERANK_TIMEOUT_FLAG",
    "RERANK_UNAVAILABLE_FLAG",
    "RerankCandidate",
    "RerankOutput",
    "Reranker",
    "SearchService",
    "VectorSearchResult",
    "build_fulltext_search_sql",
    "build_posting_filter_sql",
    "build_reasons",
    "build_vector_search_sql",
    "compute_match_features",
    "explain_vector_search",
    "format_rerank_document_text",
    "fulltext_search",
    "rrf_fuse",
    "search",
    "vector_search",
]
