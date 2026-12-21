"""The hand-written tool loop for one user turn (docs/ARCHITECTURE.md, Agent loop; PRD 6.5).

At most `agent.max_model_calls_per_turn` model calls and `agent.max_parallel_tool_calls` tool calls per step; extra
calls in a step are answered with an error. Every function call gets exactly one function response, with the same
id, name and order, and the model's content is appended unmodified (it carries thought signatures). A plain-text
reply gets "Reply by calling final_answer." and the final step forces final_answer. A turn that cannot finish (no
candidates, a safety block, a timeout, quota refusal, no key, a provider error, or calls used up) returns a
fallback reason, and the caller shows the templated answer. Tool calls inside one step run one after another on
the turn's connection.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

from google.genai import types
from pydantic import ValidationError

from jobmatch.agent.tools import FinalAnswerArgs, ToolContext, execute_tool, tool_declarations
from jobmatch.llm.base import (
    LLMClient,
    LLMInvalidResponseError,
    LLMProviderError,
    LLMUnavailableError,
    PrivateDataRefusedError,
    QuotaExceededError,
)
from jobmatch.logging import log_event

FinishReason = Literal[
    "answered",
    "gave_up",
    "validation_failed",
    "no_candidates",
    "safety_block",
    "timeout",
    "quota",
    "unavailable",
    "provider_error",
]

REPLY_WITH_FINAL_ANSWER = "Reply by calling final_answer."
_SAFETY_MARKERS = ("SAFETY", "PROHIBITED", "BLOCKLIST", "SPII", "RECITATION")

Validator = Callable[[Mapping[str, Any], ToolContext], tuple[FinalAnswerArgs | None, str | None]]


def validate_final_answer_schema(
    args: Mapping[str, Any], ctx: ToolContext
) -> tuple[FinalAnswerArgs | None, str | None]:
    """Default check: the arguments match the final_answer schema. Citation and claim checks come later (T27)."""
    del ctx
    try:
        return FinalAnswerArgs.model_validate(dict(args)), None
    except ValidationError as exc:
        return None, "final_answer arguments are invalid: " + "; ".join(e["msg"] for e in exc.errors()[:3])


@dataclass
class ToolCallRecord:
    name: str
    ok: bool


@dataclass
class TurnOutcome:
    reason: FinishReason
    answer: FinalAnswerArgs | None
    contents: list[types.Content]
    model_calls: int
    tool_calls: list[ToolCallRecord] = field(default_factory=list)
    retry_after_seconds: float | None = None

    @property
    def answered(self) -> bool:
        return self.answer is not None


def user_text(text: str) -> types.Content:
    return types.Content(role="user", parts=[types.Part(text=text)])


def _is_safety(value: str | None) -> bool:
    return value is not None and any(marker in value.upper() for marker in _SAFETY_MARKERS)


def _provider_reason(exc: LLMProviderError) -> FinishReason:
    cause = exc.__cause__
    return "timeout" if isinstance(cause, TimeoutError) or "Timeout" in str(exc) else "provider_error"


def run_turn(
    client: LLMClient,
    *,
    contents: list[types.Content],
    system_instruction: str,
    ctx: ToolContext,
    validate: Validator = validate_final_answer_schema,
    clock: Callable[[], float] = time.monotonic,
) -> TurnOutcome:
    """Run one user turn. `contents` ends with the user's message and is extended in place."""
    cfg = ctx.config
    declarations = tool_declarations(cfg)
    deadline = clock() + cfg.turn_timeout_seconds
    tool_log: list[ToolCallRecord] = []
    force_final = False
    repair_attempted = False
    model_calls = 0

    def finish(reason: FinishReason, answer: FinalAnswerArgs | None = None, retry: float | None = None) -> TurnOutcome:
        log_event("agent.turn.finished", reason=reason, model_calls=model_calls, tool_calls=len(tool_log))
        return TurnOutcome(reason, answer, contents, model_calls, tool_log, retry)

    for step in range(cfg.max_model_calls_per_turn):
        force_final = force_final or step == cfg.max_model_calls_per_turn - 1
        if clock() > deadline:
            return finish("timeout")
        try:
            result = client.generate_with_tools(
                contents,
                declarations,
                "agent",
                system_instruction=system_instruction,
                function_calling_mode="ANY" if force_final else "AUTO",
                allowed_function_names=["final_answer"] if force_final else None,
            )
        except QuotaExceededError as exc:
            return finish("quota", retry=exc.retry_after_seconds)
        except (LLMUnavailableError, PrivateDataRefusedError):
            return finish("unavailable")
        except LLMProviderError as exc:
            return finish(_provider_reason(exc))
        except LLMInvalidResponseError:
            return finish("provider_error")
        model_calls += 1

        if _is_safety(result.block_reason) or _is_safety(result.finish_reason):
            return finish("safety_block")
        if result.content is None:
            return finish("no_candidates")

        contents.append(result.content)  # unmodified: it carries thought signatures
        calls = list(result.function_calls)
        if not calls:
            contents.append(user_text(REPLY_WITH_FINAL_ANSWER))
            force_final = True
            continue

        final = next((c for c in calls if c.name == "final_answer"), None)
        problem: str | None = None
        if final is not None:
            answer, problem = validate(final.args or {}, ctx)
            if answer is not None:
                return finish("answered", answer)
            if repair_attempted:
                return finish("validation_failed")
            repair_attempted = True

        responses: list[types.Part] = []
        executed = 0
        for call in calls:
            if call.name == "final_answer":
                response: dict[str, Any] = {"error": problem or "final_answer was rejected.", "retryable": True}
            elif executed >= cfg.max_parallel_tool_calls:
                response = {
                    "error": f"Too many tool calls in one step: at most {cfg.max_parallel_tool_calls}. "
                    "Call it again in the next step if you still need it.",
                    "retryable": True,
                }
            else:
                executed += 1
                response = execute_tool(call.name, call.args, ctx)
            tool_log.append(ToolCallRecord(name=call.name or "", ok="error" not in response))
            responses.append(
                types.Part(function_response=types.FunctionResponse(id=call.id, name=call.name, response=response))
            )
        contents.append(types.Content(role="user", parts=responses))
        force_final = force_final or final is not None

    return finish("gave_up")
