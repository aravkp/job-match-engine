"""Fake-model tests for agent/loop.py: limits, one response per call, unmodified content, and every way a turn ends."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from typing import Any

import pytest
from google.genai import types
from psycopg import Connection
from psycopg.rows import TupleRow

from jobmatch.agent import loop as loop_module
from jobmatch.agent.loop import REPLY_WITH_FINAL_ANSWER, run_turn, user_text
from jobmatch.agent.tools import ToolContext
from jobmatch.config import AgentConfig, Settings, load_limits
from jobmatch.ingest.seed import DeterministicFakeEncoder
from jobmatch.llm.fake import FakeLLMClient, make_fake_text_response, make_fake_tool_call_response
from jobmatch.search.rerank import NoopReranker
from jobmatch.search.service import SearchService

SYSTEM = "SYNTHETIC system instruction for loop tests."
Call = tuple[str, dict[str, object], str | None]
FINAL: Call = ("final_answer", {"text": "SYNTHETIC answer.", "cited_job_ids": []}, "final_1")


def _agent_config(**overrides: Any) -> AgentConfig:
    return load_limits().agent.model_copy(update=overrides)


def _client(*responses: Any, **kwargs: Any) -> FakeLLMClient:
    return FakeLLMClient(list(responses), settings=Settings(_env_file=None), **kwargs)


@pytest.fixture()
def ctx(db_conn: Connection[TupleRow]) -> ToolContext:
    return ToolContext(
        conn=db_conn,
        search_service=SearchService(encoder=DeterministicFakeEncoder(), reranker=NoopReranker()),
        current_user_message="SYNTHETIC: find me python jobs",
    )


@pytest.fixture()
def executed(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[tuple[str | None, dict[str, Any]]]]:
    """Replace the tools with a recorder so loop tests check the loop alone."""
    calls: list[tuple[str | None, dict[str, Any]]] = []

    def fake_execute(name: str | None, args: Mapping[str, Any] | None, ctx: ToolContext) -> dict[str, Any]:
        del ctx
        calls.append((name, dict(args or {})))
        return {"jobs": [], "tool": name}

    monkeypatch.setattr(loop_module, "execute_tool", fake_execute)
    yield calls


def _start() -> list[types.Content]:
    return [user_text("SYNTHETIC: find me python jobs")]


def _function_responses(content: types.Content) -> list[types.FunctionResponse]:
    return [p.function_response for p in content.parts or [] if p.function_response is not None]


def test_model_calls_stop_at_the_configured_limit_and_the_last_step_forces_final_answer(
    ctx: ToolContext, executed: list[tuple[str | None, dict[str, Any]]]
) -> None:
    ctx.config = _agent_config(max_model_calls_per_turn=3)
    search = make_fake_tool_call_response([("search_jobs", {"query": "python"}, "s")])
    client = _client(default_response=search)

    outcome = run_turn(client, contents=_start(), system_instruction=SYSTEM, ctx=ctx)

    assert outcome.reason == "gave_up" and outcome.answer is None
    assert outcome.model_calls == 3 == client.request_count
    modes = [(r.function_calling_mode, r.allowed_function_names) for r in client.recorded_requests]
    assert modes == [("AUTO", None), ("AUTO", None), ("ANY", ("final_answer",))]
    assert len(executed) == 3


def test_default_call_limit_comes_from_config(ctx: ToolContext, executed: list[Any]) -> None:
    del executed
    client = _client(default_response=make_fake_tool_call_response([("search_jobs", {"query": "python"}, "s")]))
    outcome = run_turn(client, contents=_start(), system_instruction=SYSTEM, ctx=ctx)
    assert outcome.model_calls == load_limits().agent.max_model_calls_per_turn == 4


def test_extra_parallel_calls_are_answered_with_an_error_one_response_per_call_in_order(
    ctx: ToolContext, executed: list[tuple[str | None, dict[str, Any]]]
) -> None:
    calls: list[Call] = [
        ("search_jobs", {"query": "python"}, "c1"),
        ("get_job", {"id": 1}, "c2"),
        ("explain_match", {"id": 2}, "c3"),
        ("get_job", {"id": 3}, "c4"),
        ("compare_jobs", {"ids": [1, 2]}, "c5"),
    ]
    client = _client(make_fake_tool_call_response(calls), make_fake_tool_call_response([FINAL]))

    outcome = run_turn(client, contents=_start(), system_instruction=SYSTEM, ctx=ctx)

    assert outcome.reason == "answered"
    assert [name for name, _ in executed] == ["search_jobs", "get_job", "explain_match"]  # max_parallel_tool_calls 3
    responses = _function_responses(outcome.contents[2])
    assert [(r.id, r.name) for r in responses] == [(c[2], c[0]) for c in calls]
    assert all("error" not in (r.response or {}) for r in responses[:3])
    for extra in responses[3:]:
        assert extra.response is not None and "Too many tool calls" in str(extra.response["error"])
        assert extra.response["retryable"] is True
    assert [t.ok for t in outcome.tool_calls] == [True, True, True, False, False]


def test_parallel_limit_comes_from_config(ctx: ToolContext, executed: list[Any]) -> None:
    ctx.config = _agent_config(max_parallel_tool_calls=1)
    calls: list[Call] = [("get_job", {"id": 1}, "a"), ("get_job", {"id": 2}, "b")]
    client = _client(make_fake_tool_call_response(calls), make_fake_tool_call_response([FINAL]))
    run_turn(client, contents=_start(), system_instruction=SYSTEM, ctx=ctx)
    assert len(executed) == 1


def test_model_content_is_appended_unmodified_with_its_thought_signature(ctx: ToolContext, executed: list[Any]) -> None:
    del executed
    first = make_fake_tool_call_response([("search_jobs", {"query": "python"}, "s1")], thought_signature="c2lnbmF0dXJl")
    final = make_fake_tool_call_response([FINAL], thought_signature="ZmluYWw=")
    expected = first.model_copy(deep=True).candidates[0].content  # type: ignore[index]
    client = _client(first, final)

    outcome = run_turn(client, contents=_start(), system_instruction=SYSTEM, ctx=ctx)

    appended = outcome.contents[1]
    assert appended == expected
    assert appended.parts is not None and appended.parts[0].thought_signature == b"signature"
    assert outcome.contents[2].role == "user"
    assert len(outcome.contents) == 4  # user, model, tool responses, model (final)


def test_plain_text_reply_is_told_to_call_final_answer_and_the_next_step_forces_it(
    ctx: ToolContext, executed: list[Any]
) -> None:
    del executed
    client = _client(make_fake_text_response("SYNTHETIC plain text"), make_fake_tool_call_response([FINAL]))

    outcome = run_turn(client, contents=_start(), system_instruction=SYSTEM, ctx=ctx)

    assert outcome.reason == "answered" and outcome.answer is not None
    assert outcome.contents[2].parts is not None and outcome.contents[2].parts[0].text == REPLY_WITH_FINAL_ANSWER
    second = client.recorded_requests[1]
    assert (second.function_calling_mode, second.allowed_function_names) == ("ANY", ("final_answer",))


def test_no_candidates_ends_the_turn_for_the_fallback(ctx: ToolContext, executed: list[Any]) -> None:
    del executed
    empty = types.GenerateContentResponse.model_validate({"candidates": []})
    outcome = run_turn(_client(empty), contents=_start(), system_instruction=SYSTEM, ctx=ctx)
    assert outcome.reason == "no_candidates" and outcome.answer is None and outcome.model_calls == 1


def test_a_blocked_prompt_ends_the_turn_as_a_safety_block(ctx: ToolContext, executed: list[Any]) -> None:
    del executed
    blocked = types.GenerateContentResponse.model_validate({"prompt_feedback": {"block_reason": "SAFETY"}})
    outcome = run_turn(_client(blocked), contents=_start(), system_instruction=SYSTEM, ctx=ctx)
    assert outcome.reason == "safety_block" and outcome.answer is None


def test_a_candidate_stopped_for_safety_ends_the_turn_as_a_safety_block(ctx: ToolContext, executed: list[Any]) -> None:
    del executed
    stopped = types.GenerateContentResponse.model_validate({"candidates": [{"finish_reason": "SAFETY"}]})
    outcome = run_turn(_client(stopped), contents=_start(), system_instruction=SYSTEM, ctx=ctx)
    assert outcome.reason == "safety_block"


def test_the_turn_deadline_ends_the_turn_as_a_timeout(ctx: ToolContext, executed: list[Any]) -> None:
    del executed
    ctx.config = _agent_config(turn_timeout_seconds=10.0)
    now = [0.0]

    def clock() -> float:
        return now[0]

    class SlowClient(FakeLLMClient):
        def _invoke_tools(self, **kwargs: Any) -> types.GenerateContentResponse:
            now[0] += 11.0  # the first model call alone uses up the turn budget
            return super()._invoke_tools(**kwargs)

    client = SlowClient(
        [make_fake_tool_call_response([("search_jobs", {"query": "python"}, "s")])], settings=Settings(_env_file=None)
    )
    outcome = run_turn(client, contents=_start(), system_instruction=SYSTEM, ctx=ctx, clock=clock)

    assert outcome.reason == "timeout" and outcome.model_calls == 1 and client.request_count == 1


def test_a_provider_timeout_ends_the_turn_as_a_timeout(ctx: ToolContext, executed: list[Any]) -> None:
    del executed
    outcome = run_turn(_client(TimeoutError("SYNTHETIC")), contents=_start(), system_instruction=SYSTEM, ctx=ctx)
    assert outcome.reason == "timeout" and outcome.model_calls == 0


def test_a_provider_error_ends_the_turn_for_the_fallback(ctx: ToolContext, executed: list[Any]) -> None:
    del executed
    outcome = run_turn(_client(RuntimeError("SYNTHETIC")), contents=_start(), system_instruction=SYSTEM, ctx=ctx)
    assert outcome.reason == "provider_error"


def test_no_key_ends_the_turn_as_unavailable(ctx: ToolContext, executed: list[Any]) -> None:
    del executed
    client = _client(make_fake_tool_call_response([FINAL]), available=False)
    outcome = run_turn(client, contents=_start(), system_instruction=SYSTEM, ctx=ctx)
    assert outcome.reason == "unavailable" and client.request_count == 0


def test_quota_refusal_mid_turn_ends_the_turn_with_the_retry_hint(
    ctx: ToolContext, executed: list[Any], db_pool: Any
) -> None:
    """The second model call of the turn is refused by the real quota manager (agent: refuse)."""
    del executed
    from datetime import UTC, datetime

    from jobmatch.config import ModelLimits
    from jobmatch.llm.quota import QuotaManager

    base = load_limits()
    model_name = base.llm.default_model
    llm_cfg = base.llm.model_copy(
        update={
            "models": {
                model_name: ModelLimits(
                    rpm=1, rpd=100, input_tpm=100000, checked_on=None, paid_input_usd=0.30, paid_output_usd=2.50
                )
            },
            "safety_margin": 1.0,
        }
    )
    limits = base.model_copy(update={"llm": llm_cfg})
    fixed = datetime(2026, 12, 21, 6, 0, 0, tzinfo=UTC)
    quota = QuotaManager(db_pool, limits.llm, clock=lambda: fixed, sleep_fn=lambda _s: None)
    client = FakeLLMClient(
        [
            make_fake_tool_call_response([("search_jobs", {"query": "python"}, "s")]),
            make_fake_tool_call_response([FINAL]),
        ],
        limits=limits,
        settings=Settings(_env_file=None),
        db=db_pool,
        quota_manager=quota,
        clock=lambda: fixed,
        sleep_fn=lambda _s: None,
    )

    outcome = run_turn(client, contents=_start(), system_instruction=SYSTEM, ctx=ctx)

    assert outcome.reason == "quota" and outcome.answer is None
    assert outcome.model_calls == 1 and client.request_count == 1
    assert outcome.retry_after_seconds is not None and outcome.retry_after_seconds > 0


def test_an_invalid_final_answer_is_answered_as_an_error_and_can_be_repaired(
    ctx: ToolContext, executed: list[Any]
) -> None:
    del executed
    bad = make_fake_tool_call_response([("final_answer", {"cited_job_ids": [1]}, "f1")])  # no text
    client = _client(bad, make_fake_tool_call_response([FINAL]))

    outcome = run_turn(client, contents=_start(), system_instruction=SYSTEM, ctx=ctx)

    assert outcome.reason == "answered"
    responses = _function_responses(outcome.contents[2])
    assert [(r.id, r.name) for r in responses] == [("f1", "final_answer")]
    assert responses[0].response is not None and responses[0].response["retryable"] is True
    assert client.recorded_requests[1].allowed_function_names == ("final_answer",)


def test_a_validator_rejection_is_sent_back_beside_the_other_calls_results(
    ctx: ToolContext, executed: list[tuple[str | None, dict[str, Any]]]
) -> None:
    calls: list[Call] = [
        ("get_job", {"id": 1}, "g"),
        ("final_answer", {"text": "SYNTHETIC", "cited_job_ids": [99]}, "f"),
    ]
    answers = iter([(None, "Job 99 was not returned by a tool in this conversation."), (object(), None)])

    def validate(args: Mapping[str, Any], ctx: ToolContext) -> Any:
        del args, ctx
        return next(answers)

    client = _client(make_fake_tool_call_response(calls), make_fake_tool_call_response([FINAL]))
    outcome = run_turn(client, contents=_start(), system_instruction=SYSTEM, ctx=ctx, validate=validate)

    assert outcome.reason == "answered"
    assert [name for name, _ in executed] == ["get_job"]
    responses = _function_responses(outcome.contents[2])
    assert [(r.id, r.name) for r in responses] == [("g", "get_job"), ("f", "final_answer")]
    assert responses[1].response is not None and "Job 99" in str(responses[1].response["error"])
