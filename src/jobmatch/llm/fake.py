"""Deterministic fake LLM client replaying saved SDK-shaped responses for tests."""

from __future__ import annotations

import json
import threading
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from google.genai import types
from pydantic import BaseModel

from jobmatch.config import GeminiTier, LimitsConfig, Settings, ThinkingLevelName
from jobmatch.llm.base import (
    ClientAvailability,
    DbTarget,
    LLMProviderError,
    LLMPurpose,
    ManagedLLMClient,
)

if TYPE_CHECKING:
    from jobmatch.llm.cache import LlmCache
    from jobmatch.llm.quota import QuotaManager

FakeResponseEntry = types.GenerateContentResponse | Mapping[str, object] | BaseException


@dataclass(frozen=True, slots=True)
class FakeRecordedRequest:
    """Metadata captured for each model call dispatched by FakeLLMClient (no prompt text)."""

    kind: Literal["structured", "tools"]
    model: str
    thinking_level: ThinkingLevelName
    schema_name: str | None = None
    function_calling_mode: Literal["AUTO", "ANY", "NONE"] | None = None
    allowed_function_names: tuple[str, ...] | None = None
    tool_names: tuple[str, ...] = ()


def _coerce_response(entry: types.GenerateContentResponse | Mapping[str, object]) -> types.GenerateContentResponse:
    if isinstance(entry, types.GenerateContentResponse):
        return entry
    return types.GenerateContentResponse.model_validate(dict(entry))


class FakeLLMClient(ManagedLLMClient):
    """Fake LLM client that replays saved GenerateContentResponse payloads without any API key."""

    def __init__(
        self,
        responses: Sequence[FakeResponseEntry] = (),
        *,
        available: bool = True,
        default_response: types.GenerateContentResponse | Mapping[str, object] | None = None,
        limits: LimitsConfig | None = None,
        settings: Settings | None = None,
        gemini_tier: GeminiTier | None = None,
        db: DbTarget | None = None,
        quota_manager: QuotaManager | None = None,
        cache: LlmCache | None = None,
        clock: Callable[[], datetime] | None = None,
        sleep_fn: Callable[[float], None] | None = None,
    ) -> None:
        super().__init__(
            limits=limits,
            settings=settings,
            gemini_tier=gemini_tier,
            db=db,
            quota_manager=quota_manager,
            cache=cache,
            clock=clock,
            sleep_fn=sleep_fn,
        )
        self._available = available
        self._queue: deque[FakeResponseEntry] = deque(responses)
        self._default_response = default_response
        self._lock = threading.Lock()
        self._recorded: list[FakeRecordedRequest] = []

    @classmethod
    def from_fixture_files(
        cls,
        paths: Sequence[Path],
        *,
        available: bool = True,
        limits: LimitsConfig | None = None,
        settings: Settings | None = None,
        gemini_tier: GeminiTier | None = None,
        db: DbTarget | None = None,
        clock: Callable[[], datetime] | None = None,
        sleep_fn: Callable[[float], None] | None = None,
    ) -> FakeLLMClient:
        """Load one or more JSON files containing GenerateContentResponse dicts or lists of dicts."""
        loaded: list[FakeResponseEntry] = []
        for path in paths:
            raw: object = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(raw, list):
                for item in raw:
                    if not isinstance(item, Mapping):
                        raise ValueError(f"Expected object item in fixture list {path}")
                    loaded.append(types.GenerateContentResponse.model_validate(dict(item)))
            elif isinstance(raw, Mapping):
                loaded.append(types.GenerateContentResponse.model_validate(dict(raw)))
            else:
                raise ValueError(f"Expected JSON object or array in fixture {path}")
        return cls(
            loaded,
            available=available,
            limits=limits,
            settings=settings,
            gemini_tier=gemini_tier,
            db=db,
            clock=clock,
            sleep_fn=sleep_fn,
        )

    @property
    def status(self) -> ClientAvailability:
        """Return 'available' when enabled, else 'unavailable'."""
        return "available" if self._available else "unavailable"

    def set_available(self, available: bool) -> None:
        """Toggle availability in tests."""
        self._available = available

    def enqueue(self, *responses: FakeResponseEntry) -> None:
        """Append additional saved responses or simulated exceptions."""
        with self._lock:
            self._queue.extend(responses)

    @property
    def recorded_requests(self) -> list[FakeRecordedRequest]:
        """Return a snapshot of non-text request metadata dispatched to the fake model."""
        with self._lock:
            return list(self._recorded)

    @property
    def request_count(self) -> int:
        """Return total number of model invocations dispatched (excluding cache hits and refusals)."""
        with self._lock:
            return len(self._recorded)

    def _next_response(self, request_meta: FakeRecordedRequest) -> types.GenerateContentResponse:
        with self._lock:
            self._recorded.append(request_meta)
            if self._queue:
                entry = self._queue.popleft()
            elif self._default_response is not None:
                entry = self._default_response
            else:
                raise LLMProviderError("FakeLLMClient response queue is empty")

        if isinstance(entry, BaseException):
            raise entry
        return _coerce_response(entry)

    def _invoke_structured(
        self,
        *,
        model: str,
        schema: type[BaseModel],
        prompt: str,
        system_instruction: str | None,
        thinking_level: ThinkingLevelName,
    ) -> types.GenerateContentResponse:
        del prompt, system_instruction
        return self._next_response(
            FakeRecordedRequest(
                kind="structured",
                model=model,
                thinking_level=thinking_level,
                schema_name=schema.__name__,
            )
        )

    def _invoke_tools(
        self,
        *,
        model: str,
        contents: Sequence[types.ContentUnionDict],
        tools: Sequence[types.FunctionDeclaration],
        system_instruction: str | None,
        function_calling_mode: Literal["AUTO", "ANY", "NONE"],
        allowed_function_names: Sequence[str] | None,
        thinking_level: ThinkingLevelName,
    ) -> types.GenerateContentResponse:
        del contents, system_instruction
        return self._next_response(
            FakeRecordedRequest(
                kind="tools",
                model=model,
                thinking_level=thinking_level,
                function_calling_mode=function_calling_mode,
                allowed_function_names=tuple(allowed_function_names) if allowed_function_names is not None else None,
                tool_names=tuple(tool.name or "" for tool in tools),
            )
        )


def make_fake_text_response(
    text: str,
    *,
    prompt_tokens: int = 100,
    output_tokens: int = 40,
    thought_tokens: int | None = 10,
    finish_reason: str = "STOP",
) -> types.GenerateContentResponse:
    """Build a valid SDK GenerateContentResponse carrying text and usage metadata."""
    total_tokens = prompt_tokens + output_tokens + (thought_tokens or 0)
    return types.GenerateContentResponse.model_validate(
        {
            "candidates": [
                {
                    "content": {"role": "model", "parts": [{"text": text}]},
                    "finish_reason": finish_reason,
                }
            ],
            "usage_metadata": {
                "prompt_token_count": prompt_tokens,
                "candidates_token_count": output_tokens,
                "thoughts_token_count": thought_tokens,
                "total_token_count": total_tokens,
            },
        }
    )


def make_fake_tool_call_response(
    calls: Sequence[tuple[str, dict[str, object], str | None]],
    *,
    prompt_tokens: int = 120,
    output_tokens: int = 35,
    thought_tokens: int | None = 15,
    thought_signature: str | None = None,
) -> types.GenerateContentResponse:
    """Build a valid SDK GenerateContentResponse carrying one or more function calls."""
    parts: list[dict[str, object]] = []
    for idx, (name, args, call_id) in enumerate(calls):
        part: dict[str, object] = {
            "function_call": {
                "id": call_id or f"call_{idx + 1}",
                "name": name,
                "args": args,
            }
        }
        if thought_signature is not None and idx == 0:
            part["thought_signature"] = thought_signature
        parts.append(part)

    total_tokens = prompt_tokens + output_tokens + (thought_tokens or 0)
    return types.GenerateContentResponse.model_validate(
        {
            "candidates": [
                {
                    "content": {"role": "model", "parts": parts},
                    "finish_reason": "STOP",
                }
            ],
            "usage_metadata": {
                "prompt_token_count": prompt_tokens,
                "candidates_token_count": output_tokens,
                "thoughts_token_count": thought_tokens,
                "total_token_count": total_tokens,
            },
        }
    )


__all__ = [
    "FakeLLMClient",
    "FakeRecordedRequest",
    "FakeResponseEntry",
    "LLMPurpose",
    "make_fake_text_response",
    "make_fake_tool_call_response",
]
