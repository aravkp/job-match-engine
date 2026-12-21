"""Tests for eval/gate.py, `jobmatch eval baseline`, and smoke/full CI gate rules (T20)."""

from __future__ import annotations

import csv
import json
import os
import shutil
import subprocess
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest
import yaml
from numpy.typing import NDArray
from psycopg import Connection
from psycopg.rows import TupleRow
from typer.testing import CliRunner

from eval.gate import (
    DEFAULT_BASELINE_PATH,
    DEFAULT_SMOKE_BASELINE_PATH,
    NO_BASELINE_MESSAGE,
    EvalBaseline,
    build_baseline_from_result,
    evaluate_gate,
    format_gate_report,
    run_full_gate,
    run_smoke_gate,
)
from eval.gate import main as gate_main
from eval.pool import EvalQuery, load_qrels
from eval.report import run_smoke_eval
from eval.retrieval import RetrievalEvalResult
from jobmatch.cli import app
from jobmatch.config import DEFAULT_LIMITS_PATH, PROJECT_ROOT, EvalGateConfig, load_limits
from jobmatch.models.profile import Profile
from jobmatch.models.search import Filters, SearchResponse
from jobmatch.search.rerank import RerankCandidate, RerankOutput
from jobmatch.search.service import SearchMode, SearchService
from tests.fixtures.eval_smoke.generate import SMOKE_DIR

runner = CliRunner()


class _ReversedReranker:
    """Test reranker that reverses the fused candidate order to trigger an nDCG regression."""

    def rerank(
        self,
        query: str,
        candidates: Sequence[RerankCandidate],
        *,
        timeout_ms: int,
    ) -> tuple[list[RerankOutput], list[str]]:
        del query, timeout_ms
        total = len(candidates)
        return (
            [RerankOutput(posting_id=cand.posting_id, score=float(idx - total)) for idx, cand in enumerate(candidates)],
            [],
        )


def test_smoke_gate_passes_uses_exact_vector_and_blocks_llm(
    migrated_db_url: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    observed_exact_flags: list[bool] = []
    orig_search = SearchService.search

    def spy_search(
        self: SearchService,
        conn: Connection[TupleRow],
        *,
        query: str | None = None,
        profile: Profile | None = None,
        profile_text: str | None = None,
        filters: Filters | None = None,
        k: int = 10,
        debug: bool = False,
        exact_vector: bool = False,
        query_vector: Sequence[float] | NDArray[np.float32] | None = None,
        mode: SearchMode = "hybrid",
        exclude_posting_ids: Sequence[int] | None = None,
    ) -> SearchResponse:
        if mode in {"vector", "hybrid"}:
            observed_exact_flags.append(exact_vector)
        return orig_search(
            self,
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

    monkeypatch.setattr(SearchService, "search", spy_search)

    gate_result, eval_result = run_smoke_gate(
        server_database_url=migrated_db_url,
        baseline_path=DEFAULT_SMOKE_BASELINE_PATH,
        n_resamples=200,
    )
    assert gate_result.passed is True
    assert gate_result.status == "passed"
    assert gate_result.is_synthetic is True
    assert eval_result.is_synthetic is True
    assert observed_exact_flags and all(observed_exact_flags)

    rendered = format_gate_report(gate_result)
    lines = [line for line in rendered.splitlines() if line.strip()]
    assert all(line.startswith("[SYNTHETIC]") for line in lines)
    assert "PASSED" in rendered

    # Also verify `make eval-gate-smoke` succeeds cleanly via subprocess.
    env = os.environ.copy()
    env["DATABASE_URL"] = migrated_db_url
    env["UV_NO_PROGRESS"] = "1"
    env["NO_COLOR"] = "1"
    env.pop("GEMINI_API_KEY", None)
    env.pop("GOOGLE_API_KEY", None)
    make_bin = shutil.which("make") or "/usr/bin/make"
    proc = subprocess.run(  # noqa: S603
        [make_bin, "-s", "eval-gate-smoke"],
        cwd=PROJECT_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "[SYNTHETIC] Eval gate (smoke): PASSED" in proc.stdout

    # Verify importing eval.gate in a clean process never imports LLM/agent modules.
    import sys

    clean_proc = subprocess.run(  # noqa: S603
        [
            sys.executable,
            "-c",
            "import eval.gate; eval.gate.assert_no_llm_imported()",
        ],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert clean_proc.returncode == 0, clean_proc.stderr


def test_reversed_ranking_fails_smoke_gate_on_ndcg(
    migrated_db_url: str,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gate_result, _ = run_smoke_gate(
        server_database_url=migrated_db_url,
        baseline_path=DEFAULT_SMOKE_BASELINE_PATH,
        reranker=_ReversedReranker(),
        n_resamples=200,
    )
    assert gate_result.passed is False
    assert gate_result.status == "failed"
    ndcg_check = next(c for c in gate_result.checks if c.name == "ndcg_at_10")
    assert ndcg_check.passed is False
    assert ndcg_check.delta is not None and ndcg_check.delta < -0.02
    assert any("nDCG@10" in failure for failure in gate_result.failures)

    # Verify CLI entrypoint returns non-zero with the reversed ranking.
    monkeypatch.setenv("DATABASE_URL", migrated_db_url)
    from eval import pool as eval_pool

    monkeypatch.setattr(eval_pool, "resolve_eval_reranker", lambda snapshot, reranker=None: _ReversedReranker())
    # Also patch the bound reference in eval.retrieval.
    from eval import retrieval as eval_retrieval

    monkeypatch.setattr(eval_retrieval, "resolve_eval_reranker", lambda snapshot, reranker=None: _ReversedReranker())

    exit_code = gate_main(["--smoke", "--n-resamples", "200"])
    captured = capsys.readouterr().out
    assert exit_code == 1
    assert "FAILED" in captured
    assert "nDCG@10" in captured


def test_recall_drop_fails_smoke_gate(migrated_db_url: str) -> None:
    def broken_hybrid_stage(
        conn: Connection[TupleRow],
        query: EvalQuery,
        k: int,
    ) -> tuple[list[int], dict[str, float]]:
        del conn, query, k
        # Return only a single irrelevant/arbitrary ID so first-stage recall@100 collapses.
        return [1], {"fulltext": 1.0, "vector": 1.0, "fusion": 0.1, "total": 2.1}

    gate_result, _ = run_smoke_gate(
        server_database_url=migrated_db_url,
        baseline_path=DEFAULT_SMOKE_BASELINE_PATH,
        extra_systems={"hybrid": broken_hybrid_stage},
        n_resamples=200,
    )
    assert gate_result.passed is False
    assert gate_result.status == "failed"
    recall_check = next(c for c in gate_result.checks if c.name == "recall_at_100")
    assert recall_check.passed is False
    assert recall_check.delta is not None and recall_check.delta < -0.03
    assert any("Recall@100" in failure for failure in gate_result.failures)


def test_unjudged_posting_pushing_judged_under_threshold_fails_with_ids(
    migrated_db_url: str,
    tmp_path: Path,
) -> None:
    # First obtain the clean smoke top-10 IDs for the production system so we can drop 5 qrels
    # (pushing judged@10 across 8 dev queries from 1.0000 down to 75/80 = 0.9375 < 0.95).
    clean_gate, clean_eval = run_smoke_gate(
        server_database_url=migrated_db_url,
        baseline_path=DEFAULT_SMOKE_BASELINE_PATH,
        n_resamples=200,
    )
    assert clean_gate.passed is True

    # Find exact top-10 IDs on sq_p01 and drop 5 of them from a temporary copy of qrels.csv.
    orig_qrels = load_qrels(SMOKE_DIR / "qrels.csv")
    prod_res = next(s for s in clean_eval.systems if s.system == "hybrid_cross_encoder")
    assert prod_res.judged_at_10 == pytest.approx(1.0)

    # Pick 5 judged pairs from sq_p01 that are returned in top-10 by running one quick search.
    # Better yet: drop all qrels for sq_p01's cluster? Wait: dropping 5 top-10 pairs keeps nDCG/recall realistic.
    # We get the exact top-10 IDs directly from a custom wrapper or from the snapshot DB:
    from eval.pool import load_queries
    from eval.snapshot import load_snapshot, temporary_eval_database
    from jobmatch.ingest.seed import DeterministicFakeEncoder
    from tests.fixtures.eval_smoke.generate import build_smoke_snapshot

    snap_dir = tmp_path / "snap"
    pq_path, mf_path, _ = build_smoke_snapshot(snap_dir)
    snapshot = load_snapshot(parquet_path=pq_path, manifest_path=mf_path)
    dev_queries = load_queries(SMOKE_DIR / "queries.yaml", split="dev")
    target_q = dev_queries[0]
    from eval.pool import DeterministicFakeReranker

    service = SearchService(
        encoder=DeterministicFakeEncoder(load_limits().embedding),
        reranker=DeterministicFakeReranker(doc_tokens=load_limits().retrieval.rerank_doc_tokens),
    )
    with temporary_eval_database(migrated_db_url, snapshot) as eval_db, eval_db.pool.connection() as conn:
        top10_ids = [
            r.posting_id
            for r in service.search(
                conn,
                query=target_q.query,
                profile=target_q.profile,
                filters=target_q.filters,
                k=10,
                exact_vector=True,
                mode="hybrid",
            ).results
        ]

    dropped_ids = set(top10_ids[:5])
    assert len(dropped_ids) == 5

    modified_qrels = tmp_path / "qrels_unjudged.csv"
    with modified_qrels.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["query_id", "posting_id", "grade", "labelled_at", "round", "grader"],
            lineterminator="\n",
        )
        writer.writeheader()
        for row in orig_qrels:
            if row.query_id == target_q.id and row.posting_id in dropped_ids:
                continue
            writer.writerow(row.model_dump())

    gate_result, _ = run_smoke_gate(
        server_database_url=migrated_db_url,
        baseline_path=DEFAULT_SMOKE_BASELINE_PATH,
        qrels_path=modified_qrels,
        n_resamples=200,
    )
    assert gate_result.passed is False
    assert gate_result.status == "failed"
    judged_check = next(
        c for c in gate_result.checks if c.name == "judged_at_10" and c.system == "hybrid_cross_encoder"
    )
    assert judged_check.passed is False
    assert judged_check.current == pytest.approx(0.9375)

    rendered = format_gate_report(gate_result)
    assert "label these postings" in rendered
    for pid in dropped_ids:
        assert f"{target_q.id}:{pid}" in rendered
        assert (target_q.id, pid) in gate_result.unjudged_pairs


def test_latency_changes_never_fail_gate(migrated_db_url: str, tmp_path: Path) -> None:
    # Build a valid dev result from the smoke corpus, then inflate every latency by 1,000,000 ms.
    eval_result, _, _ = run_smoke_eval(
        server_database_url=migrated_db_url,
        out_path=tmp_path / "smoke.json",
        n_resamples=200,
    )
    baseline = EvalBaseline.model_validate(json.loads(DEFAULT_SMOKE_BASELINE_PATH.read_text(encoding="utf-8")))

    slow_systems = []
    for sys_res in eval_result.systems:
        slow_stages = [s.model_copy(update={"p50_ms": 99_999.0, "p95_ms": 250_000.0}) for s in sys_res.stage_latencies]
        slow_systems.append(sys_res.model_copy(update={"stage_latencies": slow_stages}))
    slow_result = eval_result.model_copy(update={"systems": slow_systems})

    gate_result = evaluate_gate(slow_result, baseline, mode="smoke", baseline_path=DEFAULT_SMOKE_BASELINE_PATH)
    assert gate_result.passed is True
    assert gate_result.status == "passed"
    rendered = format_gate_report(gate_result)
    assert "250000.0" in rendered
    assert "never blocks" in rendered


def test_full_gate_without_baseline_prints_not_checked_and_never_passes(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    missing_baseline = tmp_path / "nonexistent_baseline.json"
    if not DEFAULT_BASELINE_PATH.exists():
        gate_default, eval_default = run_full_gate(baseline_path=DEFAULT_BASELINE_PATH)
        assert gate_default.status == "not_checked"
        assert gate_default.passed is False
        assert NO_BASELINE_MESSAGE in gate_default.message
        assert eval_default is None

    gate_result, eval_result = run_full_gate(baseline_path=missing_baseline)
    assert gate_result.status == "not_checked"
    assert gate_result.passed is False
    assert "not checked" in gate_result.message
    assert "author writes it" in gate_result.message
    assert eval_result is None

    exit_code = gate_main(["--baseline", str(missing_baseline)])
    captured = capsys.readouterr()
    assert exit_code != 0
    assert "not checked" in captured.out
    assert "passed" not in captured.out.lower()
    assert "passed" not in captured.err.lower()


def test_thresholds_come_from_config(migrated_db_url: str, tmp_path: Path) -> None:
    # 1. Verify config/limits.yaml supplies EvalGateConfig thresholds.
    limits = load_limits()
    assert limits.eval_gate.max_ndcg_drop == 0.02
    assert limits.eval_gate.max_recall_drop == 0.03
    assert limits.eval_gate.min_judged_at_10 == 0.95

    # 2. Load a modified config file with tighter thresholds and verify evaluate_gate obeys them.
    raw = yaml.safe_load(DEFAULT_LIMITS_PATH.read_text(encoding="utf-8"))
    assert isinstance(raw, dict)
    raw["eval_gate"] = {
        "production_system": "hybrid_cross_encoder",
        "first_stage_system": "hybrid",
        "max_ndcg_drop": 0.005,
        "max_recall_drop": 0.01,
        "min_judged_at_10": 0.99,
    }
    custom_limits_path = tmp_path / "custom_limits.yaml"
    custom_limits_path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    custom_cfg = load_limits(custom_limits_path).eval_gate
    assert isinstance(custom_cfg, EvalGateConfig)

    eval_result, _, _ = run_smoke_eval(
        server_database_url=migrated_db_url,
        out_path=tmp_path / "smoke.json",
        n_resamples=200,
    )
    baseline = EvalBaseline.model_validate(json.loads(DEFAULT_SMOKE_BASELINE_PATH.read_text(encoding="utf-8")))

    # A 0.010 drop in nDCG@10 passes under default 0.02, but MUST FAIL under custom 0.005.
    bumped_systems = []
    for sys_res in eval_result.systems:
        if sys_res.system == "hybrid_cross_encoder":
            bumped_systems.append(sys_res.model_copy(update={"ndcg_at_10": max(0.0, sys_res.ndcg_at_10 - 0.010)}))
        else:
            bumped_systems.append(sys_res)
    dropped_result = eval_result.model_copy(update={"systems": bumped_systems})

    passes_default = evaluate_gate(
        dropped_result, baseline, gate_config=limits.eval_gate, mode="smoke", baseline_path=DEFAULT_SMOKE_BASELINE_PATH
    )
    fails_custom = evaluate_gate(
        dropped_result, baseline, gate_config=custom_cfg, mode="smoke", baseline_path=DEFAULT_SMOKE_BASELINE_PATH
    )
    assert passes_default.passed is True
    assert fails_custom.passed is False
    assert any("nDCG@10" in f for f in fails_custom.failures)


def test_jobmatch_eval_baseline_cli_helper_and_guards(migrated_db_url: str, tmp_path: Path) -> None:
    smoke_json = tmp_path / "smoke_dev.json"
    eval_result, _, _ = run_smoke_eval(
        server_database_url=migrated_db_url,
        out_path=smoke_json,
        n_resamples=200,
    )

    # 1. --from-results builds a valid baseline at --out PATH.
    out_baseline = tmp_path / "baseline_out.json"
    cli_res = runner.invoke(
        app,
        [
            "eval",
            "baseline",
            "--from-results",
            str(smoke_json),
            "--out",
            str(out_baseline),
            "--reason",
            "unit test baseline",
        ],
    )
    assert cli_res.exit_code == 0, cli_res.output
    assert out_baseline.is_file()
    loaded = EvalBaseline.model_validate(json.loads(out_baseline.read_text(encoding="utf-8")))
    assert loaded.reason == "unit test baseline"
    assert loaded.split == "dev"
    assert loaded.is_synthetic is True

    # 2. --smoke refuses to overwrite eval/baseline.json.
    refuse_real = runner.invoke(
        app,
        ["eval", "baseline", "--smoke", "--out", str(DEFAULT_BASELINE_PATH)],
    )
    assert refuse_real.exit_code == 2
    assert "cannot overwrite eval/baseline.json" in refuse_real.output

    # 3. Test-split results cannot be turned into a baseline.
    test_result: RetrievalEvalResult = eval_result.model_copy(update={"split": "test"})
    with pytest.raises(ValueError, match="dev"):
        build_baseline_from_result(test_result)
