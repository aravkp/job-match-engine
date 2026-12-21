"""Unit tests for eval/stats.py: paired bootstrap, randomisation test, and Holm correction."""

from __future__ import annotations

import pytest

from eval.pool import QrelEntry
from eval.stats import (
    compare_systems,
    compute_regrade_kappa,
    holm_correction,
    linear_weighted_kappa,
    paired_bootstrap_ci,
    paired_randomisation_test,
)


def test_paired_bootstrap_and_randomisation_seeded_and_reproducible() -> None:
    baseline = [0.20, 0.15, 0.30, 0.25, 0.10, 0.35, 0.22, 0.18, 0.28, 0.12]
    improved = [0.65, 0.62, 0.72, 0.68, 0.55, 0.79, 0.64, 0.60, 0.70, 0.58]

    ci_a = paired_bootstrap_ci(baseline, improved, n_resamples=10_000, seed=1234)
    ci_b = paired_bootstrap_ci(baseline, improved, n_resamples=10_000, seed=1234)
    assert ci_a == ci_b
    assert ci_a.diff == pytest.approx(0.438, abs=1e-9)
    # Large known difference must exclude 0 cleanly.
    assert ci_a.ci_low > 0.35
    assert ci_a.ci_high > ci_a.ci_low

    p_a = paired_randomisation_test(baseline, improved, n_resamples=10_000, seed=1234)
    p_b = paired_randomisation_test(baseline, improved, n_resamples=10_000, seed=1234)
    assert p_a == p_b
    assert p_a < 0.01


def test_identical_systems_give_zero_diff_and_p_near_one() -> None:
    scores = [0.42, 0.18, 0.77, 0.0, 0.91, 0.55, 0.33, 0.64]
    ci = paired_bootstrap_ci(scores, scores, n_resamples=10_000, seed=42)
    p_val = paired_randomisation_test(scores, scores, n_resamples=10_000, seed=42)

    assert ci.diff == 0.0
    assert ci.ci_low == 0.0
    assert ci.ci_high == 0.0
    assert p_val == pytest.approx(1.0, abs=1e-6)


def test_holm_correction_matches_hand_example() -> None:
    # Hand calculation for m = 4 with p = [0.01, 0.04, 0.03, 0.005]:
    # Sorted: (idx 3: 0.005), (idx 0: 0.01), (idx 2: 0.03), (idx 1: 0.04)
    # j=0: 4 * 0.005 = 0.020 -> 0.020
    # j=1: 3 * 0.010 = 0.030 -> max(0.020, 0.030) = 0.030
    # j=2: 2 * 0.030 = 0.060 -> max(0.030, 0.060) = 0.060
    # j=3: 1 * 0.040 = 0.040 -> max(0.060, 0.040) = 0.060 (monotonicity step-down)
    raw = [0.01, 0.04, 0.03, 0.005]
    adjusted = holm_correction(raw)
    assert adjusted == pytest.approx([0.030, 0.060, 0.060, 0.020], abs=1e-12)

    assert holm_correction([]) == []
    assert holm_correction([0.5, 0.6]) == pytest.approx([1.0, 1.0], abs=1e-12)


def test_compare_systems_separates_planned_and_exploratory_and_wording() -> None:
    qids = [f"q{i}" for i in range(12)]
    scores = {
        "postgres_fulltext": {qid: 0.20 for qid in qids},
        "bm25": {qid: 0.20 for qid in qids},
        "hybrid": {qid: 0.70 for qid in qids},
        "vector": {qid: 0.50 for qid in qids},
    }
    results = compare_systems(
        scores,
        query_ids=qids,
        planned_comparisons=[("postgres_fulltext", "bm25"), ("postgres_fulltext", "hybrid")],
        exploratory_comparisons=[("postgres_fulltext", "vector")],
        n_resamples=10_000,
        seed=42,
    )

    by_pair = {(r.baseline, r.system): r for r in results}
    bm25_cmp = by_pair[("postgres_fulltext", "bm25")]
    assert bm25_cmp.planned is True
    assert bm25_cmp.significant is False
    assert bm25_cmp.p_holm is not None
    assert "no detectable difference" in bm25_cmp.summary
    assert "no difference" not in bm25_cmp.summary

    hyb_cmp = by_pair[("postgres_fulltext", "hybrid")]
    assert hyb_cmp.planned is True
    assert hyb_cmp.significant is True
    assert hyb_cmp.p_holm is not None and hyb_cmp.p_holm < 0.05

    vec_cmp = by_pair[("postgres_fulltext", "vector")]
    assert vec_cmp.planned is False
    assert vec_cmp.p_holm is None
    assert "exploratory" in vec_cmp.summary


def test_linear_weighted_kappa_matches_hand_example() -> None:
    # Hand calculation for N = 10 over grades {0, 1, 2, 3} (divisor 3):
    # Pairs: (0,0)x2, (1,1)x2, (2,2)x2, (3,3)x2, (2,3)x1, (3,2)x1
    # Observed weighted disagreement sum = 2 * (1/3) = 2/3 => D_obs = 2/30 = 20/300
    # Marginals: r = c = [2, 2, 3, 3]
    # sum_{i,j} |i-j| * r_i * c_j = 34 + 22 + 27 + 39 = 122 => D_exp = 122/300
    # kappa = 1 - 20/122 = 102/122 = 51/61
    r1 = [0, 0, 1, 1, 2, 2, 3, 3, 2, 3]
    r2 = [0, 0, 1, 1, 2, 2, 3, 3, 3, 2]
    assert linear_weighted_kappa(r1, r2) == pytest.approx(51.0 / 61.0, abs=1e-12)
    assert linear_weighted_kappa([0, 1, 2, 3], [0, 1, 2, 3]) == pytest.approx(1.0, abs=1e-12)
    assert linear_weighted_kappa([0, 3], [3, 0]) == pytest.approx(-1.0, abs=1e-12)


def test_compute_regrade_kappa_with_and_without_round_2() -> None:
    round1_only = [
        QrelEntry(query_id="q1", posting_id=1, grade=3, round=1, grader="author"),
        QrelEntry(query_id="q1", posting_id=2, grade=1, round=1, grader="author"),
        QrelEntry(query_id="q1", posting_id=3, grade=0, round=1, grader="author"),
    ]
    no_r2 = compute_regrade_kappa(round1_only)
    assert no_r2.status == "no_round_2"
    assert no_r2.kappa is None
    assert no_r2.paired_count == 0
    assert no_r2.round1_count == 3
    assert no_r2.round2_count == 0
    assert "10 days" in no_r2.message
    assert "regrade" in no_r2.message.lower()
    assert "10%" in no_r2.message

    with_round2 = [
        QrelEntry(query_id="q1", posting_id=1, grade=0, round=1),
        QrelEntry(query_id="q1", posting_id=2, grade=0, round=1),
        QrelEntry(query_id="q1", posting_id=3, grade=1, round=1),
        QrelEntry(query_id="q1", posting_id=4, grade=1, round=1),
        QrelEntry(query_id="q1", posting_id=5, grade=2, round=1),
        QrelEntry(query_id="q1", posting_id=6, grade=2, round=1),
        QrelEntry(query_id="q1", posting_id=7, grade=3, round=1),
        QrelEntry(query_id="q1", posting_id=8, grade=3, round=1),
        QrelEntry(query_id="q1", posting_id=9, grade=2, round=1),
        QrelEntry(query_id="q1", posting_id=10, grade=3, round=1),
        QrelEntry(query_id="q1", posting_id=1, grade=0, round=2),
        QrelEntry(query_id="q1", posting_id=2, grade=0, round=2),
        QrelEntry(query_id="q1", posting_id=3, grade=1, round=2),
        QrelEntry(query_id="q1", posting_id=4, grade=1, round=2),
        QrelEntry(query_id="q1", posting_id=5, grade=2, round=2),
        QrelEntry(query_id="q1", posting_id=6, grade=2, round=2),
        QrelEntry(query_id="q1", posting_id=7, grade=3, round=2),
        QrelEntry(query_id="q1", posting_id=8, grade=3, round=2),
        QrelEntry(query_id="q1", posting_id=9, grade=3, round=2),
        QrelEntry(query_id="q1", posting_id=10, grade=2, round=2),
    ]
    computed = compute_regrade_kappa(with_round2)
    assert computed.status == "computed"
    assert computed.paired_count == 10
    assert computed.kappa == pytest.approx(51.0 / 61.0, abs=1e-12)
    assert "0.60" in computed.interpretation
