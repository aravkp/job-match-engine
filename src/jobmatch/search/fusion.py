"""Reciprocal Rank Fusion (RRF) with deterministic tie-breaking on posting id."""

from __future__ import annotations

from collections.abc import Sequence

from pydantic import BaseModel, ConfigDict, Field

from jobmatch.config import load_limits
from jobmatch.models.search import RetrieverHit


class FusedCandidate(BaseModel):
    """Fused candidate retaining per-retriever scores and ranks."""

    model_config = ConfigDict(extra="forbid")

    posting_id: int = Field(gt=0)
    rrf_score: float
    rrf_rank: int = Field(ge=1)
    fulltext_score: float | None = None
    fulltext_rank: int | None = Field(default=None, ge=1)
    vector_score: float | None = None
    vector_rank: int | None = Field(default=None, ge=1)


def rrf_fuse(
    *,
    fulltext_hits: Sequence[RetrieverHit] = (),
    vector_hits: Sequence[RetrieverHit] = (),
    rrf_k: int | None = None,
) -> list[FusedCandidate]:
    """Fuse full-text and vector hit lists using `sum(1 / (k + rank))`, breaking ties on posting_id."""
    effective_k = load_limits().retrieval.rrf_k if rrf_k is None else rrf_k
    if effective_k <= 0:
        raise ValueError("rrf_k must be > 0")

    by_id: dict[int, dict[str, float | int | None]] = {}

    for hit in fulltext_hits:
        entry = by_id.setdefault(
            hit.posting_id,
            {
                "rrf_score": 0.0,
                "fulltext_score": None,
                "fulltext_rank": None,
                "vector_score": None,
                "vector_rank": None,
            },
        )
        if entry["fulltext_rank"] is None:
            entry["fulltext_rank"] = hit.rank
            entry["fulltext_score"] = hit.score
            entry["rrf_score"] = float(entry["rrf_score"] or 0.0) + (1.0 / (effective_k + hit.rank))

    for hit in vector_hits:
        entry = by_id.setdefault(
            hit.posting_id,
            {
                "rrf_score": 0.0,
                "fulltext_score": None,
                "fulltext_rank": None,
                "vector_score": None,
                "vector_rank": None,
            },
        )
        if entry["vector_rank"] is None:
            entry["vector_rank"] = hit.rank
            entry["vector_score"] = hit.score
            entry["rrf_score"] = float(entry["rrf_score"] or 0.0) + (1.0 / (effective_k + hit.rank))

    ordered = sorted(
        by_id.items(),
        key=lambda item: (-float(item[1]["rrf_score"] or 0.0), item[0]),
    )
    return [
        FusedCandidate(
            posting_id=posting_id,
            rrf_score=float(data["rrf_score"] or 0.0),
            rrf_rank=idx + 1,
            fulltext_score=float(data["fulltext_score"]) if data["fulltext_score"] is not None else None,
            fulltext_rank=int(data["fulltext_rank"]) if data["fulltext_rank"] is not None else None,
            vector_score=float(data["vector_score"]) if data["vector_score"] is not None else None,
            vector_rank=int(data["vector_rank"]) if data["vector_rank"] is not None else None,
        )
        for idx, (posting_id, data) in enumerate(ordered)
    ]
