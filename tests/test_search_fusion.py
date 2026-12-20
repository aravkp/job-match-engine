"""Hand-verified unit tests for Reciprocal Rank Fusion (RRF)."""

from __future__ import annotations

import pytest

from jobmatch.models.search import RetrieverHit
from jobmatch.search.fusion import rrf_fuse


def test_rrf_hand_computed_example_with_id_tie_break() -> None:
    """Verify RRF scores by hand for k=60, including an exact tie broken by posting_id."""
    # Hand calculation for k = 60:
    # - posting 10: rank 1 in FTS (1/61), rank 2 in Vector (1/62) => 1/61 + 1/62 = 123 / 3782
    # - posting 5:  rank 2 in FTS (1/62), rank 1 in Vector (1/61) => 1/62 + 1/61 = 123 / 3782 (exact tie with 10!)
    # - posting 20: rank 3 in FTS (1/63), absent in Vector          => 1/63
    # - posting 30: absent in FTS, rank 3 in Vector (1/63)         => 1/63 (exact tie with 20!)
    # - posting 40: rank 4 in FTS (1/64), rank 4 in Vector (1/64)  => 2/64 = 1/32
    # Order check:
    #   1/32 = 0.03125
    #   1/61 + 1/62 = 0.01639344262295082 + 0.016129032258064516 = 0.032522474881015336
    #   1/63 = 0.015873015873015872
    # Expected ranking: [5, 10, 40, 20, 30]
    fts_hits = [
        RetrieverHit(posting_id=10, score=0.9, rank=1),
        RetrieverHit(posting_id=5, score=0.8, rank=2),
        RetrieverHit(posting_id=20, score=0.5, rank=3),
        RetrieverHit(posting_id=40, score=0.4, rank=4),
    ]
    vector_hits = [
        RetrieverHit(posting_id=5, score=0.95, rank=1),
        RetrieverHit(posting_id=10, score=0.92, rank=2),
        RetrieverHit(posting_id=30, score=0.80, rank=3),
        RetrieverHit(posting_id=40, score=0.70, rank=4),
    ]

    fused = rrf_fuse(fulltext_hits=fts_hits, vector_hits=vector_hits, rrf_k=60)
    assert [c.posting_id for c in fused] == [5, 10, 40, 20, 30]
    assert [c.rrf_rank for c in fused] == [1, 2, 3, 4, 5]

    expected_5_10 = (1.0 / 61.0) + (1.0 / 62.0)
    expected_40 = (1.0 / 64.0) + (1.0 / 64.0)
    expected_20_30 = 1.0 / 63.0

    assert fused[0].rrf_score == pytest.approx(expected_5_10, rel=0, abs=1e-15)
    assert fused[1].rrf_score == pytest.approx(expected_5_10, rel=0, abs=1e-15)
    assert fused[0].rrf_score == fused[1].rrf_score
    assert fused[2].rrf_score == pytest.approx(expected_40, rel=0, abs=1e-15)
    assert fused[3].rrf_score == pytest.approx(expected_20_30, rel=0, abs=1e-15)
    assert fused[4].rrf_score == pytest.approx(expected_20_30, rel=0, abs=1e-15)

    assert fused[0].fulltext_rank == 2
    assert fused[0].vector_rank == 1
    assert fused[3].vector_rank is None
    assert fused[4].fulltext_rank is None


def test_rrf_rejects_non_positive_k_and_handles_empty_inputs() -> None:
    assert rrf_fuse(fulltext_hits=[], vector_hits=[], rrf_k=60) == []
    with pytest.raises(ValueError, match="rrf_k"):
        rrf_fuse(rrf_k=0)
