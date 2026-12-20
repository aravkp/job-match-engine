"""Shared protocols, result models, exceptions, and execution pipeline for LLM clients."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal
from typing import TYPE_CHECKING, Literal, Protocol, TypeVar, runtime_checkable

from google.genai import types
from psycopg import Connection
from psycopg.rows import TupleRow
from psycopg_pool import ConnectionPool
from pydantic import BaseModel, ConfigDict, ValidationError

from jobmatch.config import GeminiTier, LimitsConfig, OverBudgetAction, Settings, ThinkingLevelName, load_limits
from jobmatch.logging import get_request_id, log_event

if TYPE_CHECKING:
    from jobmatch.llm.cache import LlmCache
    from jobmatch.llm.quota import QuotaLease, QuotaManager

SchemaT = TypeVar("SchemaT", bound=BaseModel)

LLMPurpose = Literal["extract", "agent", "judge", "rerank_eval", "probe"]
LLMCallStatus = Literal["ok", "rate_limited", "invalid", "error", "cache_hit"]
ClientAvailability = Literal["available", "unavailable"]
DbTarget = ConnectionPool[Connection[TupleRow]] | Connection[TupleRow]


class LLMError(RuntimeError):
    """Base error for LLM client failures."""


class LLMUnavailableError(LLMError):
    """Raised when no API key is configured or the client is marked unavailable."""


class PrivateDataRefusedError(LLMError):
    """Raised when a private request is blocked under GEMINI_TIER=free."""


class QuotaExceededError(LLMError):
    """Raised when a request is refused due to RPM, TPM, RPD, or purpose budget limits."""

    def __init__(
        self,
        message: str,
        *,
        purpose: LLMPurpose,
        model: str,
        reason: str,
        retry_after_seconds: float | None = None,
    ) -> None:
        super().__init__(message)
        self.purpose = purpose
        self.model = model
        self.reason = reason
        self.retry_after_seconds = retry_after_seconds


class LLMInvalidResponseError(LLMError):
    """Raised when the model returns empty, blocked, or schema-invalid output."""


class LLMProviderError(LLMError):
    """Raised when the upstream model API call fails."""

    def __init__(self, message: str, *, error_code: int | None = None) -> None:
        super().__init__(message)
        self.error_code = error_code


class TokenUsage(BaseModel):
    """Token counts extracted from a model response."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    input_tokens: int | None = None
    output_tokens: int | None = None
    thought_tokens: int | None = None
    total_tokens: int | None = None


class StructuredResult[SchemaT: BaseModel](BaseModel):
    """Validated structured output and accounting metadata from generate_structured."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    data: SchemaT
    model: str
    purpose: LLMPurpose
    from_cache: bool = False
    usage: TokenUsage
    latency_ms: int
    paid_equivalent_usd: Decimal | None = None


@dataclass(frozen=True, slots=True)
class ToolResult:
    """Raw candidate content, function calls, and accounting metadata from generate_with_tools."""

    response: types.GenerateContentResponse
    content: types.Content | None
    function_calls: list[types.FunctionCall]
    text: str | None
    finish_reason: str | None
    block_reason: str | None
    model: str
    purpose: LLMPurpose
    usage: TokenUsage
    latency_ms: int
    paid_equivalent_usd: Decimal | None = None


def run_in_tx[TxResultT](db: DbTarget, fn: Callable[[Connection[TupleRow]], TxResultT]) -> TxResultT:
    """Execute fn inside a transaction on either a ConnectionPool or an open Connection."""
    if isinstance(db, ConnectionPool):
        with db.connection() as conn, conn.transaction():
            return fn(conn)
    with db.transaction():
        return fn(db)


def estimate_tokens_from_text(text: str) -> int:
    """Conservatively estimate input token count before a request is sent."""
    cleaned = text.strip()
    if not cleaned:
        return 1
    return max(1, len(cleaned) // 4)


def estimate_tokens_from_contents(
    contents: Sequence[types.ContentUnionDict],
    system_instruction: str | None = None,
) -> int:
    """Conservatively estimate input token count for multi-turn Content sequences."""
    total_chars = len(system_instruction) if system_instruction else 0
    for item in contents:
        if isinstance(item, str):
            total_chars += len(item)
        elif isinstance(item, types.Content):
            for part in item.parts or []:
                if part.text:
                    total_chars += len(part.text)
                elif part.function_call:
                    total_chars += len(part.function_call.name or "") + len(str(part.function_call.args or {}))
                elif part.function_response:
                    resp_len = len(str(part.function_response.response or {}))
                    total_chars += len(part.function_response.name or "") + resp_len
        elif isinstance(item, dict):
            total_chars += len(str(item))
    return max(1, total_chars // 4)


@runtime_checkable
class LLMClient(Protocol):
    """Protocol implemented by both GeminiLLMClient and FakeLLMClient."""

    @property
    def status(self) -> ClientAvailability:
        """Return 'available' when ready to serve requests, else 'unavailable'."""
        ...

    @property
    def is_available(self) -> bool:
        """Return True when the client is available."""
        ...

    def generate_structured(
        self,
        schema: type[SchemaT],
        prompt: str,
        purpose: LLMPurpose,
        *,
        prompt_version: str = "v1",
        content_hash: bytes | str | None = None,
        system_instruction: str | None = None,
        model: str | None = None,
        thinking_level: ThinkingLevelName | None = None,
        contains_user_text: bool = False,
        is_private: bool = False,
        use_cache: bool = True,
        estimated_input_tokens: int | None = None,
        on_over_budget: OverBudgetAction | None = None,
        max_delay_seconds: float | None = None,
    ) -> StructuredResult[SchemaT]:
        """Generate and Pydantic-validate a structured response for the given schema."""
        ...

    def generate_with_tools(
        self,
        contents: Sequence[types.ContentUnionDict],
        tools: Sequence[types.FunctionDeclaration],
        purpose: LLMPurpose,
        *,
        system_instruction: str | None = None,
        function_calling_mode: Literal["AUTO", "ANY", "NONE"] = "AUTO",
        allowed_function_names: Sequence[str] | None = None,
        model: str | None = None,
        thinking_level: ThinkingLevelName | None = None,
        contains_user_text: bool = True,
        is_private: bool = False,
        estimated_input_tokens: int | None = None,
        on_over_budget: OverBudgetAction | None = None,
        max_delay_seconds: float | None = None,
    ) -> ToolResult:
        """Generate a single tool-calling turn with automatic function calling disabled."""
        ...


class ManagedLLMClient:
    """Shared privacy, availability, cache, quota, validation, and call-logging pipeline."""

    def __init__(
        self,
        *,
        limits: LimitsConfig | None = None,
        settings: Settings | None = None,
        gemini_tier: GeminiTier | None = None,
        db: DbTarget | None = None,
        quota_manager: QuotaManager | None = None,
        cache: LlmCache | None = None,
        clock: Callable[[], datetime] | None = None,
        sleep_fn: Callable[[float], None] | None = None,
    ) -> None:
        from jobmatch.llm.cache import LlmCache
        from jobmatch.llm.quota import QuotaManager

        self._limits = load_limits() if limits is None else limits
        self._settings = Settings() if settings is None else settings
        self._gemini_tier: GeminiTier = self._settings.gemini_tier if gemini_tier is None else gemini_tier
        self._db = db
        self._clock = clock
        if quota_manager is not None:
            self._quota: QuotaManager | None = quota_manager
        elif db is not None:
            self._quota = QuotaManager(
                db,
                self._limits.llm,
                clock=clock,
                sleep_fn=sleep_fn,
            )
        else:
            self._quota = None

        if cache is not None:
            self._cache: LlmCache | None = cache
        elif db is not None:
            self._cache = LlmCache(db)
        else:
            self._cache = None

    @property
    def limits(self) -> LimitsConfig:
        """Return the active LimitsConfig."""
        return self._limits

    @property
    def gemini_tier(self) -> GeminiTier:
        """Return the configured Gemini API tier ('free' or 'paid')."""
        return self._gemini_tier

    @property
    def cache(self) -> LlmCache | None:
        """Return the Postgres-backed LlmCache when configured, else None."""
        return self._cache

    @property
    def quota_manager(self) -> QuotaManager | None:
        """Return the Postgres-backed QuotaManager when configured, else None."""
        return self._quota

    @property
    def db(self) -> DbTarget | None:
        """Return the backing database pool/connection when configured, else None."""
        return self._db

    @property
    def clock(self) -> Callable[[], datetime] | None:
        """Return the injected clock callable when configured, else None."""
        return self._clock

    @property
    def status(self) -> ClientAvailability:
        """Return 'available' or 'unavailable'."""
        raise NotImplementedError

    @property
    def is_available(self) -> bool:
        """Return True when the client is available."""
        return self.status == "available"

    def _resolve_model(self, purpose: LLMPurpose, model: str | None) -> str:
        if model is not None:
            target = model.strip()
        elif purpose == "judge" and self._limits.llm.judge_model is not None:
            target = self._limits.llm.judge_model
        else:
            target = self._limits.llm.default_model
        self._limits.llm.get_model_limits(target)
        return target

    def _resolve_thinking_level(self, thinking_level: ThinkingLevelName | None) -> ThinkingLevelName:
        return self._limits.llm.thinking_level if thinking_level is None else thinking_level

    def _enforce_preflight(self, *, purpose: LLMPurpose, model: str, is_private: bool) -> None:
        if self._gemini_tier == "free" and is_private:
            log_event(
                "llm.private_refused",
                level=logging.WARNING,
                purpose=purpose,
                model=model,
                gemini_tier=self._gemini_tier,
            )
            raise PrivateDataRefusedError("Refusing to send private data when GEMINI_TIER=free")
        if self.status != "available":
            log_event(
                "llm.unavailable",
                level=logging.WARNING,
                purpose=purpose,
                model=model,
            )
            raise LLMUnavailableError("LLM client is unavailable (missing API key)")

    def _now_utc(self) -> datetime | None:
        if self._clock is None:
            return None
        dt = self._clock()
        return dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt.astimezone(UTC)

    def _acquire_quota(
        self,
        *,
        model: str,
        purpose: LLMPurpose,
        estimated_input_tokens: int,
        on_over_budget: OverBudgetAction | None,
        max_delay_seconds: float | None,
    ) -> QuotaLease | None:
        if self._quota is None:
            return None
        return self._quota.acquire(
            model=model,
            purpose=purpose,
            estimated_input_tokens=estimated_input_tokens,
            request_id=get_request_id(),
            on_over_budget=on_over_budget,
            max_delay_seconds=max_delay_seconds,
        )

    def _finalize_call_log(
        self,
        *,
        lease: QuotaLease | None,
        purpose: LLMPurpose,
        model: str,
        status: LLMCallStatus,
        usage: TokenUsage,
        latency_ms: int,
        paid_equivalent_usd: Decimal | None,
    ) -> None:
        from jobmatch.llm.call_log import emit_llm_call_log, finish_reserved_llm_call, record_llm_call

        request_id = get_request_id()
        if self._db is not None:
            if lease is not None:
                finish_reserved_llm_call(
                    self._db,
                    call_id=lease.call_id,
                    status=status,
                    usage=usage,
                    latency_ms=latency_ms,
                    paid_equivalent_usd=paid_equivalent_usd,
                )
            else:
                record_llm_call(
                    self._db,
                    request_id=request_id,
                    purpose=purpose,
                    model=model,
                    status=status,
                    usage=usage,
                    latency_ms=latency_ms,
                    paid_equivalent_usd=paid_equivalent_usd,
                    now=self._now_utc(),
                )
        emit_llm_call_log(
            purpose=purpose,
            model=model,
            status=status,
            usage=usage,
            latency_ms=latency_ms,
            paid_equivalent_usd=paid_equivalent_usd,
        )

    def _invoke_structured(
        self,
        *,
        model: str,
        schema: type[BaseModel],
        prompt: str,
        system_instruction: str | None,
        thinking_level: ThinkingLevelName,
    ) -> types.GenerateContentResponse:
        raise NotImplementedError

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
        raise NotImplementedError

    def generate_structured(
        self,
        schema: type[SchemaT],
        prompt: str,
        purpose: LLMPurpose,
        *,
        prompt_version: str = "v1",
        content_hash: bytes | str | None = None,
        system_instruction: str | None = None,
        model: str | None = None,
        thinking_level: ThinkingLevelName | None = None,
        contains_user_text: bool = False,
        is_private: bool = False,
        use_cache: bool = True,
        estimated_input_tokens: int | None = None,
        on_over_budget: OverBudgetAction | None = None,
        max_delay_seconds: float | None = None,
    ) -> StructuredResult[SchemaT]:
        """Execute a structured JSON-schema generation call with privacy, cache, quota, and logging."""
        from jobmatch.llm.cache import compute_content_hash, is_cacheable
        from jobmatch.llm.call_log import (
            compute_paid_equivalent_usd,
            emit_llm_call_log,
            extract_token_usage,
            record_llm_call,
        )

        resolved_model = self._resolve_model(purpose, model)
        resolved_thinking = self._resolve_thinking_level(thinking_level)
        self._enforce_preflight(purpose=purpose, model=resolved_model, is_private=is_private)

        can_cache = use_cache and is_cacheable(purpose, contains_user_text=contains_user_text)
        effective_content_hash = (
            compute_content_hash(prompt)
            if content_hash is None
            else (content_hash if isinstance(content_hash, bytes) else content_hash)
        )

        if can_cache and self._cache is not None:
            cache_t0 = time.monotonic()
            cached = self._cache.get(
                schema,
                model=resolved_model,
                prompt_version=prompt_version,
                purpose=purpose,
                content_hash=effective_content_hash,
                contains_user_text=contains_user_text,
            )
            if cached is not None:
                latency_ms = max(0, int((time.monotonic() - cache_t0) * 1000))
                zero_usage = TokenUsage(input_tokens=0, output_tokens=0, thought_tokens=0, total_tokens=0)
                zero_cost = Decimal("0.000000")
                if self._db is not None:
                    record_llm_call(
                        self._db,
                        request_id=get_request_id(),
                        purpose=purpose,
                        model=resolved_model,
                        status="cache_hit",
                        usage=zero_usage,
                        latency_ms=latency_ms,
                        paid_equivalent_usd=zero_cost,
                        now=self._now_utc(),
                    )
                emit_llm_call_log(
                    purpose=purpose,
                    model=resolved_model,
                    status="cache_hit",
                    usage=zero_usage,
                    latency_ms=latency_ms,
                    paid_equivalent_usd=zero_cost,
                )
                return StructuredResult[SchemaT](
                    data=cached,
                    model=resolved_model,
                    purpose=purpose,
                    from_cache=True,
                    usage=zero_usage,
                    latency_ms=latency_ms,
                    paid_equivalent_usd=zero_cost,
                )

        est_tokens = estimate_tokens_from_text(prompt) if estimated_input_tokens is None else estimated_input_tokens
        lease = self._acquire_quota(
            model=resolved_model,
            purpose=purpose,
            estimated_input_tokens=est_tokens,
            on_over_budget=on_over_budget,
            max_delay_seconds=max_delay_seconds,
        )

        model_limits = self._limits.llm.get_model_limits(resolved_model)
        started = time.monotonic()
        try:
            response = self._invoke_structured(
                model=resolved_model,
                schema=schema,
                prompt=prompt,
                system_instruction=system_instruction,
                thinking_level=resolved_thinking,
            )
        except LLMProviderError:
            latency_ms = max(0, int((time.monotonic() - started) * 1000))
            self._finalize_call_log(
                lease=lease,
                purpose=purpose,
                model=resolved_model,
                status="error",
                usage=TokenUsage(),
                latency_ms=latency_ms,
                paid_equivalent_usd=None,
            )
            raise
        except Exception as exc:
            latency_ms = max(0, int((time.monotonic() - started) * 1000))
            self._finalize_call_log(
                lease=lease,
                purpose=purpose,
                model=resolved_model,
                status="error",
                usage=TokenUsage(),
                latency_ms=latency_ms,
                paid_equivalent_usd=None,
            )
            raise LLMProviderError(f"LLM call failed ({type(exc).__name__})") from exc

        latency_ms = max(0, int((time.monotonic() - started) * 1000))
        usage = extract_token_usage(response)
        cost = compute_paid_equivalent_usd(usage, model_limits)

        block_reason = _extract_block_reason(response)
        raw_text = (response.text or "").strip() if response.candidates else ""
        if block_reason is not None or not response.candidates or not raw_text:
            self._finalize_call_log(
                lease=lease,
                purpose=purpose,
                model=resolved_model,
                status="invalid",
                usage=usage,
                latency_ms=latency_ms,
                paid_equivalent_usd=cost,
            )
            reason_detail = f"blocked ({block_reason})" if block_reason is not None else "empty response"
            raise LLMInvalidResponseError(f"Model returned {reason_detail}")

        try:
            validated = schema.model_validate_json(raw_text)
        except ValidationError as exc:
            self._finalize_call_log(
                lease=lease,
                purpose=purpose,
                model=resolved_model,
                status="invalid",
                usage=usage,
                latency_ms=latency_ms,
                paid_equivalent_usd=cost,
            )
            raise LLMInvalidResponseError(f"Model output failed {schema.__name__} validation") from exc

        self._finalize_call_log(
            lease=lease,
            purpose=purpose,
            model=resolved_model,
            status="ok",
            usage=usage,
            latency_ms=latency_ms,
            paid_equivalent_usd=cost,
        )

        if can_cache and self._cache is not None:
            self._cache.put(
                validated,
                model=resolved_model,
                prompt_version=prompt_version,
                purpose=purpose,
                content_hash=effective_content_hash,
                contains_user_text=contains_user_text,
                now=self._now_utc(),
            )

        return StructuredResult[SchemaT](
            data=validated,
            model=resolved_model,
            purpose=purpose,
            from_cache=False,
            usage=usage,
            latency_ms=latency_ms,
            paid_equivalent_usd=cost,
        )

    def generate_with_tools(
        self,
        contents: Sequence[types.ContentUnionDict],
        tools: Sequence[types.FunctionDeclaration],
        purpose: LLMPurpose,
        *,
        system_instruction: str | None = None,
        function_calling_mode: Literal["AUTO", "ANY", "NONE"] = "AUTO",
        allowed_function_names: Sequence[str] | None = None,
        model: str | None = None,
        thinking_level: ThinkingLevelName | None = None,
        contains_user_text: bool = True,
        is_private: bool = False,
        estimated_input_tokens: int | None = None,
        on_over_budget: OverBudgetAction | None = None,
        max_delay_seconds: float | None = None,
    ) -> ToolResult:
        """Execute a single tool-calling generation step with privacy, quota, and logging."""
        from jobmatch.llm.call_log import compute_paid_equivalent_usd, extract_token_usage

        del contains_user_text  # Tool-calling turns are never cached regardless of flag.

        resolved_model = self._resolve_model(purpose, model)
        resolved_thinking = self._resolve_thinking_level(thinking_level)
        self._enforce_preflight(purpose=purpose, model=resolved_model, is_private=is_private)

        est_tokens = (
            estimate_tokens_from_contents(contents, system_instruction)
            if estimated_input_tokens is None
            else estimated_input_tokens
        )
        lease = self._acquire_quota(
            model=resolved_model,
            purpose=purpose,
            estimated_input_tokens=est_tokens,
            on_over_budget=on_over_budget,
            max_delay_seconds=max_delay_seconds,
        )

        model_limits = self._limits.llm.get_model_limits(resolved_model)
        started = time.monotonic()
        try:
            response = self._invoke_tools(
                model=resolved_model,
                contents=contents,
                tools=tools,
                system_instruction=system_instruction,
                function_calling_mode=function_calling_mode,
                allowed_function_names=allowed_function_names,
                thinking_level=resolved_thinking,
            )
        except LLMProviderError:
            latency_ms = max(0, int((time.monotonic() - started) * 1000))
            self._finalize_call_log(
                lease=lease,
                purpose=purpose,
                model=resolved_model,
                status="error",
                usage=TokenUsage(),
                latency_ms=latency_ms,
                paid_equivalent_usd=None,
            )
            raise
        except Exception as exc:
            latency_ms = max(0, int((time.monotonic() - started) * 1000))
            self._finalize_call_log(
                lease=lease,
                purpose=purpose,
                model=resolved_model,
                status="error",
                usage=TokenUsage(),
                latency_ms=latency_ms,
                paid_equivalent_usd=None,
            )
            raise LLMProviderError(f"LLM tool call failed ({type(exc).__name__})") from exc

        latency_ms = max(0, int((time.monotonic() - started) * 1000))
        usage = extract_token_usage(response)
        cost = compute_paid_equivalent_usd(usage, model_limits)

        block_reason = _extract_block_reason(response)
        candidates = response.candidates or []
        first_candidate = candidates[0] if candidates else None
        content = first_candidate.content if first_candidate is not None else None
        finish_reason = (
            str(first_candidate.finish_reason)
            if first_candidate is not None and first_candidate.finish_reason is not None
            else None
        )
        parts = content.parts or [] if content is not None else []
        function_calls = [part.function_call for part in parts if part.function_call is not None]
        text = response.text if content is not None else None
        status: LLMCallStatus = "invalid" if (block_reason is not None or content is None) else "ok"

        self._finalize_call_log(
            lease=lease,
            purpose=purpose,
            model=resolved_model,
            status=status,
            usage=usage,
            latency_ms=latency_ms,
            paid_equivalent_usd=cost,
        )

        return ToolResult(
            response=response,
            content=content,
            function_calls=function_calls,
            text=text,
            finish_reason=finish_reason,
            block_reason=block_reason,
            model=resolved_model,
            purpose=purpose,
            usage=usage,
            latency_ms=latency_ms,
            paid_equivalent_usd=cost,
        )


def _extract_block_reason(response: types.GenerateContentResponse) -> str | None:
    feedback = response.prompt_feedback
    if feedback is not None and feedback.block_reason is not None:
        return str(feedback.block_reason)
    return None
