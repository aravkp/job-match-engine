"""Tests for eval/judge.py and `make eval-llm` target coverage (T28)."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from collections.abc import Iterator
from pathlib import Path

import pytest
from psycopg import Connection
from psycopg.rows import TupleRow
from psycopg_pool import ConnectionPool

from eval.judge import (
    DEFAULT_JUDGE_LABELS_PATH,
    JudgeCandidate,
    JudgeConfigurationError,
    JudgeLabel,
    JudgeVerdict,
    MissingCachedJudgeError,
    MissingJudgeLabelsError,
    SameModelFamilyError,
    assert_different_model_family,
    compute_binary_judge_metrics,
    compute_binary_kappa,
    correct_pass_rate,
    evaluate_judge,
    extract_model_family,
    format_judge_report,
    load_judge_labels,
    run_judge_eval,
)
from eval.judge import main as judge_main
from jobmatch.config import PROJECT_ROOT, LimitsConfig, ModelLimits, Settings, load_limits
from jobmatch.llm import FakeLLMClient, LlmCache, make_fake_text_response

SYNTHETIC_JUDGE_LABELS_PATH = PROJECT_ROOT / "tests" / "fixtures" / "agent_eval" / "judge_labels.jsonl"


@pytest.fixture(autouse=True)
def _ensure_author_judge_labels_untouched() -> Iterator[None]:
    assert not DEFAULT_JUDGE_LABELS_PATH.exists()
    yield
    assert not DEFAULT_JUDGE_LABELS_PATH.exists()


def _limits_with_judge(judge_model: str | None) -> LimitsConfig:
    limits = load_limits()
    models = dict(limits.llm.models)
    if judge_model is not None and judge_model not in models:
        models[judge_model] = ModelLimits(
            rpm=15,
            rpd=500,
            input_tpm=250_000,
            checked_on=None,
            paid_input_usd=0.0,
            paid_output_usd=0.0,
        )
    llm_cfg = limits.llm.model_copy(update={"judge_model": judge_model, "models": models})
    return limits.model_copy(update={"llm": llm_cfg})


def test_missing_judge_labels_stops_and_names_file(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    missing = tmp_path / "judge.jsonl"
    with pytest.raises(MissingJudgeLabelsError) as exc_info:
        run_judge_eval(labels_path=missing)
    assert str(missing) in str(exc_info.value)
    assert "eval/labels/judge.jsonl" in str(exc_info.value)

    code = judge_main(["--labels", str(missing)])
    assert code == 1
    assert "eval/labels/judge.jsonl" in capsys.readouterr().err


def test_judge_refuses_same_family_or_missing_judge_model(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert extract_model_family("gemini-3.5-flash-lite") == "gemini"
    assert extract_model_family("models/gemini-2.5-pro") == "gemini"
    assert extract_model_family("gemma-4-27b-it") == "gemma"
    assert extract_model_family("llama3.2:8b") == "llama"

    with pytest.raises(JudgeConfigurationError):
        assert_different_model_family(writer_model="gemini-3.5-flash-lite", judge_model=None)

    for same_family in ("gemini-3.5-flash-lite", "gemini-3.5-pro", "gemini-2.5-flash", "models/gemini-3.5-flash"):
        with pytest.raises(SameModelFamilyError):
            assert_different_model_family(writer_model="gemini-3.5-flash-lite", judge_model=same_family)

    assert assert_different_model_family(writer_model="gemini-3.5-flash-lite", judge_model="gemma-4-27b-it") == (
        "gemma-4-27b-it"
    )

    labels = load_judge_labels(SYNTHETIC_JUDGE_LABELS_PATH)
    same_limits = _limits_with_judge("gemini-2.5-pro")
    fake_client = FakeLLMClient([], limits=same_limits, settings=Settings(_env_file=None))

    with pytest.raises(SameModelFamilyError):
        evaluate_judge(labels=labels, limits=same_limits, client=fake_client)
    assert fake_client.request_count == 0

    code = judge_main(
        [
            "--labels",
            str(SYNTHETIC_JUDGE_LABELS_PATH),
            "--writer-model",
            "gemini-3.5-flash-lite",
            "--judge-model",
            "gemini-3.5-flash-lite",
            "--out",
            str(tmp_path / "out.json"),
        ]
    )
    assert code == 1
    assert "different model family" in capsys.readouterr().err


def test_hand_examples_for_tpr_tnr_kappa_and_corrected_pass_rate() -> None:
    # Hand example 1 (usable judge, TPR + TNR = 1.7 >= 1.5):
    # 20 items: 10 gold=True (9 TP, 1 FN -> TPR=0.9), 10 gold=False (8 TN, 2 FP -> TNR=0.8)
    # p_o = 17/20 = 0.85, p_e = (10*11 + 10*9)/400 = 0.50 -> kappa = (0.85 - 0.50)/0.50 = 0.70
    # observed = 11/20 = 0.55 -> corrected = (0.55 + 0.80 - 1) / (0.90 + 0.80 - 1) = 0.35 / 0.70 = 0.50
    gold = [True] * 10 + [False] * 10
    pred = [True] * 9 + [False] * 1 + [True] * 2 + [False] * 8
    metrics = compute_binary_judge_metrics(gold, pred)
    assert metrics.tp == 9 and metrics.fn == 1 and metrics.tn == 8 and metrics.fp == 2
    assert metrics.tpr == pytest.approx(0.9)
    assert metrics.tnr == pytest.approx(0.8)
    assert metrics.tpr_plus_tnr == pytest.approx(1.7)
    assert metrics.kappa == pytest.approx(0.7)
    assert compute_binary_kappa(gold, pred) == pytest.approx(0.7)
    assert metrics.observed_pass_rate == pytest.approx(0.55)
    assert metrics.corrected_pass_rate == pytest.approx(0.50)
    assert metrics.usable is True
    assert metrics.reported_source == "corrected_judge"

    # Candidate observed pass rate 0.76 -> (0.76 + 0.8 - 1) / (0.9 + 0.8 - 1) = 0.56 / 0.70 = 0.80
    assert correct_pass_rate(0.76, tpr=0.9, tnr=0.8) == pytest.approx(0.8)

    # Hand example 2 (weak judge, TPR + TNR = 1.4 < 1.5 -> reports hand labels only):
    # 10 items: 5 gold=True (4 TP, 1 FN -> TPR=0.8), 5 gold=False (3 TN, 2 FP -> TNR=0.6)
    # p_o = 0.7, p_e = (5*6 + 5*4)/100 = 0.5 -> kappa = 0.4
    weak_gold = [True] * 5 + [False] * 5
    weak_pred = [True] * 4 + [False] * 1 + [True] * 2 + [False] * 3
    weak = compute_binary_judge_metrics(weak_gold, weak_pred)
    assert weak.tpr == pytest.approx(0.8)
    assert weak.tnr == pytest.approx(0.6)
    assert weak.tpr_plus_tnr == pytest.approx(1.4)
    assert weak.kappa == pytest.approx(0.4)
    assert weak.usable is False
    assert weak.corrected_pass_rate is None
    assert weak.reported_source == "hand_labels_only"
    assert weak.reported_pass_rate == pytest.approx(0.5)
    assert correct_pass_rate(0.7, tpr=0.8, tnr=0.6) is None


def test_judge_under_1_5_reports_hand_labels_only_and_uses_cache_on_test_split(
    db_pool: ConnectionPool[Connection[TupleRow]],
) -> None:
    limits = _limits_with_judge("gemma-4-27b-it")
    labels = load_judge_labels(SYNTHETIC_JUDGE_LABELS_PATH)
    assert len(labels) == 5  # 1 dev + 4 test

    # Build 10-item synthetic test labels + 1 dev label so TPR + TNR = 1.4 < 1.5
    weak_labels: list[JudgeLabel] = [labels[0]]  # dev row (must not consume judge requests)
    for i in range(10):
        gold_pass = i < 5
        weak_labels.append(
            JudgeLabel(
                example_id=f"syn-weak-{i}",
                split="test",
                profile_summary="SYNTHETIC Python 2 yrs",
                posting_summary="Examplecorp Backend",
                explanation=f"SYNTHETIC explanation #{i}",
                relevant_to_profile=gold_pass,
                mentions_main_gap=gold_pass,
                clear=gold_pass,
                is_synthetic=True,
            )
        )

    # Judge verdicts: 4/5 TP (TPR=0.8), 3/5 TN (TNR=0.6) -> TPR+TNR=1.4 < 1.5
    verdict_bools = [True, True, True, True, False, True, True, False, False, False]
    responses = [
        make_fake_text_response(
            JudgeVerdict(
                relevant_to_profile=val,
                mentions_main_gap=val,
                clear=val,
            ).model_dump_json()
        )
        for val in verdict_bools
    ]

    cache = LlmCache(db_pool)
    client = FakeLLMClient(responses, limits=limits, settings=Settings(_env_file=None))
    candidates = [
        JudgeCandidate(
            example_id="cand-1",
            profile_summary="SYNTHETIC profile",
            posting_summary="SYNTHETIC posting",
            explanation="SYNTHETIC candidate explanation",
        )
    ]

    weak_result = evaluate_judge(
        labels=weak_labels,
        candidates=candidates,
        limits=limits,
        client=client,
        cache=cache,
    )
    assert weak_result.dev_label_count == 1
    assert weak_result.test_label_count == 10
    assert weak_result.requests_made == 10  # dev row skipped, candidates skipped when weak
    assert weak_result.overall.usable is False
    assert weak_result.overall.corrected_pass_rate is None
    assert weak_result.overall.reported_source == "hand_labels_only"
    assert weak_result.overall.reported_pass_rate == pytest.approx(0.5)
    assert weak_result.candidate_corrected_pass_rate is None

    report = format_judge_report(weak_result)
    assert "[SYNTHETIC]" in report
    assert "hand labels only" in report.lower()
    assert "no corrected pass rate" in report.lower()

    # Re-run with cache_only and unavailable client -> 10 cache hits, 0 requests
    unavailable = FakeLLMClient([], available=False, limits=limits, settings=Settings(_env_file=None))
    cached = evaluate_judge(
        labels=weak_labels,
        limits=limits,
        client=unavailable,
        cache=cache,
        cache_only=True,
    )
    assert cached.cache_hits == 10 and cached.requests_made == 0
    assert unavailable.request_count == 0

    # New label misses cache under --cache-only
    extra_label = weak_labels + [
        JudgeLabel(
            example_id="syn-weak-new",
            split="test",
            profile_summary="SYNTHETIC Go 3 yrs",
            posting_summary="Acme Labs",
            explanation="SYNTHETIC uncached explanation",
            relevant_to_profile=True,
            mentions_main_gap=True,
            clear=True,
            is_synthetic=True,
        )
    ]
    with pytest.raises(MissingCachedJudgeError):
        evaluate_judge(
            labels=extra_label,
            limits=limits,
            client=unavailable,
            cache=cache,
            cache_only=True,
        )


def test_usable_judge_computes_corrected_pass_rate_on_candidates(
    db_pool: ConnectionPool[Connection[TupleRow]],
) -> None:
    limits = _limits_with_judge("gemma-4-27b-it")
    # 4 test items: 2 TP (TPR=1.0), 2 TN (TNR=1.0) -> TPR+TNR=2.0 >= 1.5
    labels = load_judge_labels(SYNTHETIC_JUDGE_LABELS_PATH)
    test_bools = [True, True, False, False]  # matches syn-test-1..4 expected_overall
    candidates = [
        JudgeCandidate(
            example_id=f"cand-{i}",
            profile_summary="SYNTHETIC",
            posting_summary="SYNTHETIC",
            explanation=f"SYNTHETIC candidate {i}",
        )
        for i in range(4)
    ]
    cand_bools = [True, True, True, False]  # observed = 0.75

    responses = [
        make_fake_text_response(
            JudgeVerdict(
                relevant_to_profile=val,
                mentions_main_gap=val,
                clear=val,
            ).model_dump_json()
        )
        for val in [*test_bools, *cand_bools]
    ]
    client = FakeLLMClient(responses, limits=limits, settings=Settings(_env_file=None))
    result = evaluate_judge(
        labels=labels,
        candidates=candidates,
        limits=limits,
        client=client,
        cache=LlmCache(db_pool),
    )
    assert result.overall.usable is True
    assert result.overall.tpr == pytest.approx(1.0)
    assert result.overall.tnr == pytest.approx(1.0)
    assert result.overall.kappa == pytest.approx(1.0)
    assert result.candidate_observed_pass_rate == pytest.approx(0.75)
    assert result.candidate_corrected_pass_rate == pytest.approx(0.75)
    assert json.loads(json.dumps(result.model_dump(mode="json")))["judge_family"] == "gemma"


def test_makefile_eval_llm_includes_extraction_agent_and_judge() -> None:
    makefile_text = (PROJECT_ROOT / "Makefile").read_text(encoding="utf-8")
    eval_llm_section = makefile_text.split("eval-llm:", 1)[1].split("\n\n", 1)[0]
    assert "eval.extraction" in eval_llm_section
    assert "eval.agent_eval" in eval_llm_section
    assert "eval.judge" in eval_llm_section

    # Running `make -n eval-llm` prints all three module invocations without executing them.
    make_bin = shutil.which("make") or "/usr/bin/make"
    proc = subprocess.run(  # noqa: S603
        [make_bin, "-n", "eval-llm"],
        cwd=PROJECT_ROOT,
        env=os.environ.copy(),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    assert "python -m eval.extraction" in proc.stdout
    assert "python -m eval.agent_eval" in proc.stdout
    assert "python -m eval.judge" in proc.stdout
