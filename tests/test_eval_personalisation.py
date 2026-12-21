"""Tests for cold-start slices, simulated-feedback personalisation eval, and dev-only weight tuning."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from eval.pool import DeterministicFakeReranker, load_qrels, load_queries
from eval.report import format_ablation_report
from eval.retrieval import (
    evaluate_personalisation,
    run_retrieval_eval,
    tune_feedback_weights,
)
from eval.snapshot import load_snapshot, temporary_eval_database
from jobmatch.search.service import SearchService
from tests.fixtures.eval_smoke.generate import SMOKE_DIR, build_smoke_snapshot


def test_cold_start_slices_and_simulated_feedback_remove_shown_items_in_both_arms(
    migrated_db_url: str,
    tmp_path: Path,
) -> None:
    llm_prefixes = ("jobmatch.llm", "jobmatch.agent", "google.genai")
    before_llm = {m for m in sys.modules if m.startswith(llm_prefixes)}

    parquet_path, manifest_path, _ = build_smoke_snapshot(tmp_path / "snap")
    result = run_retrieval_eval(
        server_database_url=migrated_db_url,
        queries_path=SMOKE_DIR / "queries.yaml",
        qrels_path=SMOKE_DIR / "qrels.csv",
        parquet_path=parquet_path,
        manifest_path=manifest_path,
        split="dev",
        n_resamples=200,
    )

    after_llm = {m for m in sys.modules if m.startswith(llm_prefixes)}
    assert after_llm - before_llm == set()
    assert result.is_synthetic is True

    # Three cold-start slices: query_only, profile_without_feedback, profile_with_feedback.
    slices = {s.slice_name: s for s in result.cold_start_slices}
    assert set(slices.keys()) == {"query_only", "profile_without_feedback", "profile_with_feedback"}
    assert slices["query_only"].query_count == 6
    assert slices["profile_without_feedback"].query_count == 2
    assert slices["profile_with_feedback"].query_count == 2
    assert "page 1 removed" in slices["profile_with_feedback"].evaluation_scope

    # Simulated feedback comparison: items already shown removed in BOTH arms and clearly called a simulation.
    sim = result.simulated_feedback
    assert sim is not None
    assert sim.is_simulation is True
    assert "simulation" in sim.label.lower()
    assert "simulation" in sim.note.lower()
    assert "removed in both arms" in sim.note.lower()
    assert [s.system for s in sim.systems] == ["without_shift", "with_shift"]
    assert sim.total_shown_removed == 2 * sim.page_1_size
    assert sim.total_saved_events >= 1

    # Verify formatted report includes cold-start slices & simulation label without importing LLM modules.
    report = format_ablation_report(result)
    assert "[SYNTHETIC] Cold-start slices:" in report
    assert "[SYNTHETIC] Simulated-feedback personalisation eval (SIMULATION)" in report
    assert "[SYNTHETIC] Simulation note: Offline simulation:" in report
    final_llm = {m for m in sys.modules if m.startswith(llm_prefixes)}
    assert final_llm - before_llm == set()

    # In a clean subprocess, personalisation eval modules must import zero LLM/agent modules.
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


def test_simulated_feedback_both_arms_exclude_page_one_and_tuning_is_dev_only(
    migrated_db_url: str,
    tmp_path: Path,
) -> None:
    parquet_path, manifest_path, _ = build_smoke_snapshot(tmp_path / "snap")
    snapshot = load_snapshot(parquet_path=parquet_path, manifest_path=manifest_path)
    queries = load_queries(SMOKE_DIR / "queries.yaml", split="dev")
    qrels = load_qrels(SMOKE_DIR / "qrels.csv")

    from eval.pool import resolve_eval_encoder

    encoder = resolve_eval_encoder(snapshot)
    service = SearchService(encoder=encoder, reranker=DeterministicFakeReranker())

    with temporary_eval_database(migrated_db_url, snapshot) as eval_db, eval_db.pool.connection() as conn:
        # 1. Tuning on test split must be refused.
        with pytest.raises(ValueError, match="dev"):
            tune_feedback_weights(
                conn,
                snapshot=snapshot,
                queries=queries,
                qrels=qrels,
                service=service,
                encoder=encoder,
                split="test",
            )

        # 2. Tuning on dev split runs cleanly across the candidate grid.
        tuned = tune_feedback_weights(
            conn,
            snapshot=snapshot,
            queries=queries,
            qrels=qrels,
            service=service,
            encoder=encoder,
            split="dev",
            positive_candidates=(0.5, 0.75),
            negative_candidates=(0.0, 0.15),
            n_resamples=100,
        )
        assert tuned.split == "dev"
        assert tuned.is_simulation is True
        assert len(tuned.candidates) == 4
        assert tuned.best_positive_weight in {0.5, 0.75}
        assert tuned.best_negative_weight in {0.0, 0.15}

        # 3. Verify page 1 postings do not overlap with either arm's top-10 results.
        dev_profile_queries = [q for q in queries if q.split == "dev" and q.profile is not None]
        page_1_ids_by_q: dict[str, set[int]] = {}
        for q in dev_profile_queries:
            base_vec = encoder.encode_query(q.effective_query_text())
            page1_resp = service.search(
                conn,
                query=q.query,
                profile=q.profile,
                filters=q.filters,
                k=10,
                exact_vector=True,
                query_vector=base_vec,
                mode="hybrid",
            )
            page_1_ids_by_q[q.id] = {r.posting_id for r in page1_resp.results}

        _, sim = evaluate_personalisation(
            conn,
            snapshot=snapshot,
            queries=queries,
            qrels=qrels,
            service=service,
            encoder=encoder,
            base_system="hybrid_cross_encoder",
            n_resamples=100,
        )
        assert sim is not None
        # Both arms scored on remaining postings only; check per_query_ndcg_at_10 exists for all profile queries.
        for arm in sim.systems:
            assert set(arm.per_query_ndcg_at_10.keys()) == {q.id for q in dev_profile_queries}
        # Re-running with exclude_posting_ids=page_1 produces zero overlap with page 1.
        for q in dev_profile_queries:
            excluded = sorted(page_1_ids_by_q[q.id])
            arm_a = service.search(
                conn,
                query=q.query,
                profile=q.profile,
                filters=q.filters,
                k=10,
                exact_vector=True,
                exclude_posting_ids=excluded,
                mode="hybrid",
            )
            assert {r.posting_id for r in arm_a.results}.isdisjoint(page_1_ids_by_q[q.id])
