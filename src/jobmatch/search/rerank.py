"""Reranker protocol and no-op hook used until cross-encoder reranking is wired in."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

from pydantic import BaseModel, ConfigDict, Field


class RerankCandidate(BaseModel):
    """Input candidate passed from RRF fusion to the rerank stage."""

    model_config = ConfigDict(extra="forbid")

    posting_id: int = Field(gt=0)
    rrf_score: float
    rrf_rank: int = Field(ge=1)


class RerankOutput(BaseModel):
    """Single candidate returned by a Reranker implementation."""

    model_config = ConfigDict(extra="forbid")

    posting_id: int = Field(gt=0)
    score: float | None = None


class Reranker(Protocol):
    """Protocol implemented by rerankers (no-op in Phase 2, cross-encoder in Phase 4)."""

    def rerank(
        self,
        query: str,
        candidates: Sequence[RerankCandidate],
        *,
        timeout_ms: int,
    ) -> tuple[list[RerankOutput], list[str]]: ...


class NoopReranker:
    """Default no-op reranker preserving fused order with no degraded flags."""

    def rerank(
        self,
        query: str,
        candidates: Sequence[RerankCandidate],
        *,
        timeout_ms: int,
    ) -> tuple[list[RerankOutput], list[str]]:
        del query, timeout_ms
        return (
            [RerankOutput(posting_id=c.posting_id, score=None) for c in candidates],
            [],
        )
