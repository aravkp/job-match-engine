"""Google GenAI (Gemini) implementation of the LLMClient protocol."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from datetime import datetime
from typing import TYPE_CHECKING, Literal, Protocol

from google import genai
from google.genai import errors, types
from pydantic import BaseModel

from jobmatch.config import GeminiTier, LimitsConfig, Settings, ThinkingLevelName
from jobmatch.llm.base import (
    ClientAvailability,
    DbTarget,
    LLMProviderError,
    LLMPurpose,
    LLMUnavailableError,
    ManagedLLMClient,
)

if TYPE_CHECKING:
    from jobmatch.llm.cache import LlmCache
    from jobmatch.llm.quota import QuotaManager


class GenAIModelsProtocol(Protocol):
    """Structural interface for google.genai client.models."""

    def generate_content(
        self,
        *,
        model: str,
        contents: types.ContentListUnionDict,
        config: types.GenerateContentConfigOrDict | None = None,
    ) -> types.GenerateContentResponse:
        """Generate content for the given model, contents, and config."""
        ...


class GenAIClientProtocol(Protocol):
    """Structural interface for google.genai.Client."""

    @property
    def models(self) -> GenAIModelsProtocol:
        """Return the models namespace."""
        ...


def build_structured_config(
    schema: type[BaseModel],
    *,
    system_instruction: str | None = None,
    thinking_level: ThinkingLevelName = "LOW",
) -> types.GenerateContentConfig:
    """Build GenerateContentConfig for structured JSON output without sampling overrides."""
    return types.GenerateContentConfig(
        system_instruction=system_instruction,
        response_mime_type="application/json",
        response_json_schema=schema.model_json_schema(),
        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
        thinking_config=types.ThinkingConfig(
            thinking_level=types.ThinkingLevel(thinking_level),
        ),
    )


def build_tools_config(
    tools: Sequence[types.FunctionDeclaration],
    *,
    system_instruction: str | None = None,
    function_calling_mode: Literal["AUTO", "ANY", "NONE"] = "AUTO",
    allowed_function_names: Sequence[str] | None = None,
    thinking_level: ThinkingLevelName = "LOW",
) -> types.GenerateContentConfig:
    """Build GenerateContentConfig for manual function calling without sampling overrides."""
    fc_config = types.FunctionCallingConfig(
        mode=types.FunctionCallingConfigMode(function_calling_mode),
        allowed_function_names=list(allowed_function_names) if allowed_function_names is not None else None,
    )
    return types.GenerateContentConfig(
        system_instruction=system_instruction,
        tools=[types.Tool(function_declarations=list(tools))] if tools else None,
        tool_config=types.ToolConfig(function_calling_config=fc_config),
        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
        thinking_config=types.ThinkingConfig(
            thinking_level=types.ThinkingLevel(thinking_level),
        ),
    )


class GeminiLLMClient(ManagedLLMClient):
    """Gemini API client using google-genai with explicit unavailable state when no key is set."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        sdk_client: GenAIClientProtocol | None = None,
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
        if sdk_client is not None:
            self._sdk_client: GenAIClientProtocol | None = sdk_client
        else:
            raw_key = (
                api_key
                if api_key is not None
                else (self._settings.gemini_api_key.get_secret_value() if self._settings.gemini_api_key else "")
            )
            cleaned_key = raw_key.strip()
            self._sdk_client = genai.Client(api_key=cleaned_key) if cleaned_key else None

    @property
    def status(self) -> ClientAvailability:
        """Return 'available' when an SDK client or API key is present, else 'unavailable'."""
        return "available" if self._sdk_client is not None else "unavailable"

    def _require_sdk_client(self) -> GenAIClientProtocol:
        if self._sdk_client is None:
            raise LLMUnavailableError("LLM client is unavailable (missing API key)")
        return self._sdk_client

    def _invoke_structured(
        self,
        *,
        model: str,
        schema: type[BaseModel],
        prompt: str,
        system_instruction: str | None,
        thinking_level: ThinkingLevelName,
    ) -> types.GenerateContentResponse:
        sdk = self._require_sdk_client()
        config = build_structured_config(
            schema,
            system_instruction=system_instruction,
            thinking_level=thinking_level,
        )
        try:
            return sdk.models.generate_content(
                model=model,
                contents=prompt,
                config=config,
            )
        except errors.APIError as exc:
            raise LLMProviderError(f"Gemini API error (code={exc.code})", error_code=exc.code) from exc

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
        sdk = self._require_sdk_client()
        config = build_tools_config(
            tools,
            system_instruction=system_instruction,
            function_calling_mode=function_calling_mode,
            allowed_function_names=allowed_function_names,
            thinking_level=thinking_level,
        )
        try:
            return sdk.models.generate_content(
                model=model,
                contents=list(contents),
                config=config,
            )
        except errors.APIError as exc:
            raise LLMProviderError(f"Gemini API error (code={exc.code})", error_code=exc.code) from exc


def build_llm_client(
    *,
    limits: LimitsConfig | None = None,
    settings: Settings | None = None,
    db: DbTarget | None = None,
    clock: Callable[[], datetime] | None = None,
    sleep_fn: Callable[[float], None] | None = None,
) -> GeminiLLMClient:
    """Construct the runtime GeminiLLMClient (unavailable when GEMINI_API_KEY is unset)."""
    return GeminiLLMClient(
        limits=limits,
        settings=settings,
        db=db,
        clock=clock,
        sleep_fn=sleep_fn,
    )


__all__ = [
    "GenAIClientProtocol",
    "GenAIModelsProtocol",
    "GeminiLLMClient",
    "LLMPurpose",
    "build_llm_client",
    "build_structured_config",
    "build_tools_config",
]
