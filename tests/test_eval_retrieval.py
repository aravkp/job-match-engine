"""Unit and Postgres tests for eval/retrieval.py and ranx metric verification."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest

from eval.pool import RETRIEVAL_SYSTEMS
from eval.retrieval import (
    EvalNetworkBlockedError,
    LlmImportForbiddenError,
    assert_no_llm_imported,
    block_nonlocal_sockets,
    evaluate_ranx_metrics,
    run_retrieval_eval,
)
from tests.fixtures.eval_smoke.generate import SMOKE_DIR, build_smoke_snapshot


def _hand_ndcg_burges_at_k(grades_by_doc: dict[int, int], ranked: list[int], k: int = 10) -> float:
    gains = {0: 0.0, 1: 1.0, 2: 3.0, 3: 7.0}
    dcg = 0.0
    for idx, doc_id in enumerate(ranked[:k]):
        grade = grades_by_doc.get(doc_id, 0)
        dcg += gains[grade] / math.log2(idx + 2)
    ideal_grades = sorted(grades_by_doc.values(), reverse=True)[:k]
    idcg = sum(gains[g] / math.log2(idx + 2) for idx, g in enumerate(ideal_grades))
    return 0.0 if idcg == 0.0 else dcg / idcg


def _hand_mrr_at_k(grades_by_doc: dict[int, int], ranked: list[int], *, min_grade: int = 2, k: int = 10) -> float:
    for idx, doc_id in enumerate(ranked[:k]):
        if grades_by_doc.get(doc_id, 0) >= min_grade:
            return 1.0 / (idx + 1)
    return 0.0


def _hand_p_at_k(grades_by_doc: dict[int, int], ranked: list[int], *, min_grade: int = 2, k: int = 10) -> float:
    hits = sum(1 for doc_id in ranked[:k] if grades_by_doc.get(doc_id, 0) >= min_grade)
    return hits / k


def _hand_recall_at_k(grades_by_doc: dict[int, int], ranked: list[int], *, min_grade: int = 2, k: int = 100) -> float:
    relevant = {doc_id for doc_id, grade in grades_by_doc.items() if grade >= min_grade}
    if not relevant:
        return 0.0
    retrieved = set(ranked[:k])
    return len(relevant & retrieved) / len(relevant)


def test_hand_computed_metrics_match_ranx_for_one_query() -> None:
    # Grades across 0, 1, 2, 3 including relevant postings inside top 10, at rank 12, and unretrieved.
    doc_grades = {
        101: 3,
        102: 3,
        103: 2,
        104: 2,
        105: 2,
        106: 1,  # marginal: contributes gain=1 to nDCG, NOT relevant for MRR/P@10/Recall (grade >= 2)
        107: 1,
        108: 0,
        109: 0,
        110: 3,  # unretrieved relevant posting
    }
    # Put grade-1 at rank 1, grade-0 at rank 2, grade-2 at rank 3, unjudged 999 at rank 4, grade-3 at rank 5,
    # grade-2 at rank 8, grade-1 at rank 10, and grade-3 at rank 12 (counts for Recall@100, not @10).
    ranked = [106, 108, 103, 999, 101, 109, 888, 104, 777, 107, 666, 102, 555]

    expected_ndcg = _hand_ndcg_burges_at_k(doc_grades, ranked, k=10)
    expected_mrr = _hand_mrr_at_k(doc_grades, ranked, min_grade=2, k=10)
    expected_p10 = _hand_p_at_k(doc_grades, ranked, min_grade=2, k=10)
    expected_recall = _hand_recall_at_k(doc_grades, ranked, min_grade=2, k=100)

    assert expected_mrr == pytest.approx(1.0 / 3.0)
    assert expected_p10 == pytest.approx(3.0 / 10.0)
    assert expected_recall == pytest.approx(4.0 / 6.0)

    ranx_scores = evaluate_ranx_metrics(
        {"q1": {str(pid): grade for pid, grade in doc_grades.items()}},
        {"q1": ranked},
        query_ids=["q1"],
    )
    assert ranx_scores["ndcg_burges@10"]["q1"] == pytest.approx(expected_ndcg, abs=1e-9)
    assert ranx_scores["mrr@10-l2"]["q1"] == pytest.approx(expected_mrr, abs=1e-9)
    assert ranx_scores["precision@10-l2"]["q1"] == pytest.approx(expected_p10, abs=1e-9)
    assert ranx_scores["recall@100-l2"]["q1"] == pytest.approx(expected_recall, abs=1e-9)


def test_evaluate_ranx_metrics_preserves_unsorted_query_ids_mapping() -> None:
    # q_z is a perfect hit; q_p has one marginal/relevant mix; q_a misses completely; q_b is empty.
    # Input order is deliberately non-lexicographic (mirrors smoke queries.yaml where sq_p01 precedes sq_a01).
    qrels_map = {
        "q_z": {"1": 3},
        "q_p": {"10": 2, "11": 3},
        "q_a": {"2": 3},
        "q_b": {"3": 3},
    }
    ranked_by_query = {
        "q_z": [1],
        "q_p": [99, 10],
        "q_a": [999],
        "q_b": [],
    }
    scores = evaluate_ranx_metrics(
        qrels_map,
        ranked_by_query,
        query_ids=["q_z", "q_p", "q_a", "q_b"],
    )

    assert list(scores["ndcg_burges@10"].keys()) == ["q_z", "q_p", "q_a", "q_b"]
    assert scores["ndcg_burges@10"]["q_z"] == pytest.approx(1.0, abs=1e-9)
    assert scores["mrr@10-l2"]["q_z"] == pytest.approx(1.0, abs=1e-9)
    assert scores["precision@10-l2"]["q_z"] == pytest.approx(0.1, abs=1e-9)
    assert scores["recall@100-l2"]["q_z"] == pytest.approx(1.0, abs=1e-9)

    assert scores["mrr@10-l2"]["q_p"] == pytest.approx(0.5, abs=1e-9)
    assert scores["precision@10-l2"]["q_p"] == pytest.approx(0.1, abs=1e-9)
    assert scores["recall@100-l2"]["q_p"] == pytest.approx(0.5, abs=1e-9)

    for qid in ("q_a", "q_b"):
        for metric in scores:
            assert scores[metric][qid] == 0.0


def test_retrieval_eval_blocks_nonlocal_sockets_and_rejects_llm_imports(monkeypatch: pytest.MonkeyPatch) -> None:
    import socket
    import subprocess

    with block_nonlocal_sockets(), pytest.raises(EvalNetworkBlockedError):
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            sock.connect(("93.184.216.34", 80))
        finally:
            sock.close()

    # In a clean subprocess, importing the eval modules must never import LLM/agent modules.
    proc = subprocess.run(  # noqa: S603
        [
            sys.executable,
            "-c",
            "import eval.retrieval, eval.stats, eval.report; eval.retrieval.assert_no_llm_imported()",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr

    monkeypatch.setitem(sys.modules, "jobmatch.llm.fake", object())
    with pytest.raises(LlmImportForbiddenError):
        assert_no_llm_imported()


def test_run_retrieval_eval_on_smoke_dev_split(migrated_db_url: str, tmp_path: Path) -> None:
    parquet_path, manifest_path, _ = build_smoke_snapshot(tmp_path / "snap")
    result = run_retrieval_eval(
        server_database_url=migrated_db_url,
        queries_path=SMOKE_DIR / "queries.yaml",
        qrels_path=SMOKE_DIR / "qrels.csv",
        parquet_path=parquet_path,
        manifest_path=manifest_path,
        split="dev",
        n_resamples=1_000,
        stats_seed=42,
        block_network=True,
    )

    assert result.split == "dev"
    assert result.is_synthetic is True
    assert result.corpus_label == "SYNTHETIC"
    assert result.query_count == 8
    assert len(result.query_ids) == 8
    expected_dev_ids = {"sq_p01", "sq_p02", "sq_a01", "sq_a02", "sq_a03", "sq_h01", "sq_h02", "sq_h03"}
    assert all(qid in expected_dev_ids for qid in result.query_ids)

    by_sys = {s.system: s for s in result.systems}
    assert set(by_sys.keys()) == set(RETRIEVAL_SYSTEMS)
    assert by_sys["postgres_fulltext"].display_name == "Postgres full-text"
    assert "BM25" not in by_sys["postgres_fulltext"].display_name

    for sys_res in result.systems:
        assert 0.0 <= sys_res.ndcg_at_10 <= 1.0
        assert 0.0 <= sys_res.mrr_at_10 <= 1.0
        assert 0.0 <= sys_res.p_at_10 <= 1.0
        assert 0.0 <= sys_res.recall_at_100 <= 1.0
        assert 0.0 <= sys_res.judged_at_10 <= 1.0
        stage_names = {s.stage for s in sys_res.stage_latencies}
        assert "total" in stage_names
        for st in sys_res.stage_latencies:
            assert st.p95_ms >= st.p50_ms >= 0.0
