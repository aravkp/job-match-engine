"""Tests for LLM client protocol, Gemini SDK config, fake replay, privacy, unavailability, and logging."""

from __future__ import annotations

import io
import json
from decimal import Decimal
from pathlib import Path
from typing import Literal

import httpx
import pytest
from google.genai import errors, types
from psycopg import Connection
from psycopg.rows import TupleRow
from psycopg_pool import ConnectionPool
from pydantic import BaseModel, ConfigDict, Field

from jobmatch.config import Settings, load_limits
from jobmatch.llm import (
    FakeLLMClient,
    GeminiLLMClient,
    LLMClient,
    LLMInvalidResponseError,
    LLMProviderError,
    LLMUnavailableError,
    PrivateDataRefusedError,
    build_llm_client,
    compute_paid_equivalent_usd,
    make_fake_text_response,
    make_fake_tool_call_response,
)
from jobmatch.logging import configure_logging, request_id_context

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures" / "llm"


class SyntheticExtractionSchema(BaseModel):
    """Minimal structured output schema for tests."""

    model_config = ConfigDict(extra="forbid")

    note: str = Field(min_length=1)
    company: str = Field(min_length=1)
    role_family: str = Field(min_length=1)
    seniority: Literal["intern", "entry", "mid", "senior"]
    remote_type: Literal["remote", "hybrid", "onsite"]


class _RecordingModels:
    def __init__(self, response: types.GenerateContentResponse | BaseException) -> None:
        self._response = response
        self.calls: list[dict[str, object]] = []

    def generate_content(
        self,
        *,
        model: str,
        contents: types.ContentListUnionDict,
        config: types.GenerateContentConfigOrDict | None = None,
    ) -> types.GenerateContentResponse:
        self.calls.append({"model": model, "contents": contents, "config": config})
        if isinstance(self._response, BaseException):
            raise self._response
        return self._response


class _RecordingSdkClient:
    def __init__(self, response: types.GenerateContentResponse | BaseException) -> None:
        self._models = _RecordingModels(response)

    @property
    def models(self) -> _RecordingModels:
        return self._models


def test_clients_satisfy_llm_protocol(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)

    fake = FakeLLMClient()
    unavailable_gemini = build_llm_client(settings=Settings(_env_file=None))

    assert isinstance(fake, LLMClient)
    assert isinstance(unavailable_gemini, LLMClient)
    assert fake.status == "available"
    assert fake.is_available is True
    assert unavailable_gemini.status == "unavailable"
    assert unavailable_gemini.is_available is False


def test_gemini_client_structured_config_matches_sdk_rules(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)

    limits = load_limits()
    payload = json.loads((FIXTURES_DIR / "structured_extract_response.json").read_text(encoding="utf-8"))
    sdk_response = types.GenerateContentResponse.model_validate(payload)
    stub_sdk = _RecordingSdkClient(sdk_response)

    client = GeminiLLMClient(sdk_client=stub_sdk, limits=limits, settings=Settings(_env_file=None))
    result = client.generate_structured(
        SyntheticExtractionSchema,
        "SYNTHETIC prompt for Examplecorp",
        "extract",
        system_instruction="Extract fields only.",
        thinking_level="MINIMAL",
    )

    assert result.data.company == "Examplecorp"
    assert result.data.seniority == "entry"
    assert len(stub_sdk.models.calls) == 1
    recorded = stub_sdk.models.calls[0]
    assert recorded["model"] == limits.llm.default_model
    config = recorded["config"]
    assert isinstance(config, types.GenerateContentConfig)
    assert config.response_mime_type == "application/json"
    assert config.response_json_schema == SyntheticExtractionSchema.model_json_schema()
    assert config.response_schema is None
    assert config.automatic_function_calling is not None
    assert config.automatic_function_calling.disable is True
    assert config.thinking_config is not None
    assert config.thinking_config.thinking_level == types.ThinkingLevel.MINIMAL
    assert config.thinking_config.thinking_budget is None
    assert config.temperature is None
    assert config.top_p is None
    assert config.top_k is None


def test_gemini_client_tools_config_disables_afc_and_preserves_signatures(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)

    limits = load_limits()
    sequence = json.loads((FIXTURES_DIR / "tool_turn_sequence.json").read_text(encoding="utf-8"))
    sdk_response = types.GenerateContentResponse.model_validate(sequence[0])
    stub_sdk = _RecordingSdkClient(sdk_response)

    search_tool = types.FunctionDeclaration(
        name="search_jobs",
        description="Search synthetic jobs.",
        parameters_json_schema={"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]},
    )
    client = GeminiLLMClient(sdk_client=stub_sdk, limits=limits, settings=Settings(_env_file=None))
    result = client.generate_with_tools(
        [types.Content(role="user", parts=[types.Part(text="Find backend roles")])],
        [search_tool],
        "agent",
        system_instruction="Use tools.",
        function_calling_mode="ANY",
        allowed_function_names=["search_jobs"],
    )

    assert len(result.function_calls) == 1
    assert result.function_calls[0].name == "search_jobs"
    assert result.content is not None
    assert result.content.parts is not None
    assert result.content.parts[0].thought_signature is not None

    config = stub_sdk.models.calls[0]["config"]
    assert isinstance(config, types.GenerateContentConfig)
    assert config.automatic_function_calling is not None
    assert config.automatic_function_calling.disable is True
    assert config.thinking_config is not None
    assert config.thinking_config.thinking_level == types.ThinkingLevel(limits.llm.thinking_level)
    assert config.thinking_config.thinking_budget is None
    assert config.temperature is None
    assert config.top_p is None
    assert config.top_k is None
    assert config.tool_config is not None
    assert config.tool_config.function_calling_config is not None
    assert config.tool_config.function_calling_config.mode == types.FunctionCallingConfigMode.ANY
    assert config.tool_config.function_calling_config.allowed_function_names == ["search_jobs"]


def test_gemini_client_api_error_wraps_into_provider_error(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)

    http_resp = httpx.Response(status_code=503, json={"error": {"message": "overloaded"}})
    api_err = errors.APIError(503, {"error": {"message": "overloaded"}}, response=http_resp)
    stub_sdk = _RecordingSdkClient(api_err)
    client = GeminiLLMClient(sdk_client=stub_sdk, settings=Settings(_env_file=None))

    with pytest.raises(LLMProviderError) as exc_info:
        client.generate_structured(SyntheticExtractionSchema, "SYNTHETIC prompt", "extract")

    assert exc_info.value.error_code == 503


def test_fake_client_replays_saved_sdk_fixtures_and_logs_to_db(
    db_pool: ConnectionPool[Connection[TupleRow]],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.chdir(tmp_path)
    limits = load_limits()
    log_stream = io.StringIO()
    logger = configure_logging("INFO", stream=log_stream)

    client = FakeLLMClient.from_fixture_files(
        [
            FIXTURES_DIR / "structured_extract_response.json",
            FIXTURES_DIR / "tool_turn_sequence.json",
        ],
        limits=limits,
        settings=Settings(_env_file=None),
        db=db_pool,
    )

    sentinel_prompt = "SENTINEL_POSTING_TEXT_DO_NOT_LOG Examplecorp backend role"
    sentinel_chat = "SENTINEL_USER_CHAT_TEXT_DO_NOT_LOG looking for remote roles"

    with request_id_context("req-llm-test-01"):
        structured = client.generate_structured(
            SyntheticExtractionSchema,
            sentinel_prompt,
            "extract",
        )
        tool_turn = client.generate_with_tools(
            [types.Content(role="user", parts=[types.Part(text=sentinel_chat)])],
            [types.FunctionDeclaration(name="search_jobs", description="Search jobs")],
            "agent",
        )

    assert structured.data.company == "Examplecorp"
    assert structured.usage.input_tokens == 240
    assert structured.usage.output_tokens == 48
    assert structured.usage.thought_tokens == 12

    model_limits = limits.llm.default_model_limits
    expected_cost_1 = compute_paid_equivalent_usd(structured.usage, model_limits)
    assert expected_cost_1 == Decimal("0.000222")
    assert structured.paid_equivalent_usd == expected_cost_1

    assert len(tool_turn.function_calls) == 1
    assert tool_turn.usage.input_tokens == 310
    assert tool_turn.usage.output_tokens == 28
    assert tool_turn.usage.thought_tokens == 22
    assert tool_turn.paid_equivalent_usd == Decimal("0.000218")

    with db_pool.connection() as conn:
        rows = conn.execute(
            """
            SELECT request_id, purpose, model, status, input_tokens, output_tokens,
                   thought_tokens, latency_ms, paid_equivalent_usd
            FROM llm_calls
            ORDER BY id ASC
            """
        ).fetchall()

    assert len(rows) == 2
    assert rows[0] == (
        "req-llm-test-01",
        "extract",
        limits.llm.default_model,
        "ok",
        240,
        48,
        12,
        rows[0][7],
        Decimal("0.000222"),
    )
    assert int(rows[0][7]) >= 0
    assert rows[1] == (
        "req-llm-test-01",
        "agent",
        limits.llm.default_model,
        "ok",
        310,
        28,
        22,
        rows[1][7],
        Decimal("0.000218"),
    )

    log_output = log_stream.getvalue()
    assert "SENTINEL_POSTING_TEXT_DO_NOT_LOG" not in log_output
    assert "SENTINEL_USER_CHAT_TEXT_DO_NOT_LOG" not in log_output
    parsed_logs = [json.loads(line) for line in log_output.strip().splitlines()]
    assert len(parsed_logs) == 2
    assert parsed_logs[0]["event"] == "llm.call"
    assert parsed_logs[0]["request_id"] == "req-llm-test-01"
    assert parsed_logs[0]["input_tokens"] == 240
    assert parsed_logs[0]["output_tokens"] == 48
    assert parsed_logs[0]["thought_tokens"] == 12
    assert parsed_logs[0]["paid_equivalent_usd"] == "0.000222"
    assert logger.name == "jobmatch"


def test_invalid_structured_output_is_rejected_and_logged(
    db_pool: ConnectionPool[Connection[TupleRow]],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    bad_json = (
        '{"note":"SYNTHETIC","company":"Examplecorp","role_family":"backend",'
        '"seniority":"invalid_tier","remote_type":"remote"}'
    )
    client = FakeLLMClient(
        [make_fake_text_response(bad_json, prompt_tokens=150, output_tokens=30, thought_tokens=5)],
        settings=Settings(_env_file=None),
        db=db_pool,
    )

    with pytest.raises(LLMInvalidResponseError):
        client.generate_structured(SyntheticExtractionSchema, "SYNTHETIC prompt SECRET_TEXT", "extract")

    with db_pool.connection() as conn:
        rows = conn.execute(
            "SELECT status, input_tokens, output_tokens, thought_tokens, paid_equivalent_usd FROM llm_calls"
        ).fetchall()
    assert len(rows) == 1
    assert rows[0][0] == "invalid"
    assert rows[0][1] == 150
    assert rows[0][2] == 30
    assert rows[0][3] == 5
    assert rows[0][4] is not None


def test_safety_block_handled_in_structured_and_tool_calls(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    blocked = types.GenerateContentResponse.model_validate(
        {
            "candidates": [],
            "prompt_feedback": {"block_reason": "SAFETY"},
            "usage_metadata": {"prompt_token_count": 50, "total_token_count": 50},
        }
    )
    client = FakeLLMClient([blocked, blocked], settings=Settings(_env_file=None))

    with pytest.raises(LLMInvalidResponseError, match="blocked"):
        client.generate_structured(SyntheticExtractionSchema, "SYNTHETIC", "extract")

    tool_result = client.generate_with_tools(
        [types.Content(role="user", parts=[types.Part(text="hello")])],
        [],
        "agent",
    )
    assert tool_result.content is None
    assert tool_result.function_calls == []
    assert tool_result.block_reason is not None


def test_free_tier_refuses_private_request_before_any_network_or_db_work(
    db_pool: ConnectionPool[Connection[TupleRow]],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GEMINI_TIER", "free")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)

    log_stream = io.StringIO()
    configure_logging("INFO", stream=log_stream)

    class _ExplodingModels:
        def generate_content(
            self,
            *,
            model: str,
            contents: types.ContentListUnionDict,
            config: types.GenerateContentConfigOrDict | None = None,
        ) -> types.GenerateContentResponse:
            raise AssertionError("Network SDK must never be called for private requests on free tier")

    class _ExplodingSdk:
        @property
        def models(self) -> _ExplodingModels:
            return _ExplodingModels()

    gemini = GeminiLLMClient(sdk_client=_ExplodingSdk(), settings=Settings(_env_file=None), db=db_pool)
    fake = FakeLLMClient(
        [make_fake_tool_call_response([("final_answer", {"text": "ok"}, "c1")])],
        settings=Settings(_env_file=None),
        db=db_pool,
    )

    with pytest.raises(PrivateDataRefusedError):
        gemini.generate_structured(
            SyntheticExtractionSchema,
            "PRIVATE_RESUME_SECRET",
            "extract",
            is_private=True,
        )

    with pytest.raises(PrivateDataRefusedError):
        fake.generate_with_tools(
            [types.Content(role="user", parts=[types.Part(text="PRIVATE_CHAT_SECRET")])],
            [],
            "agent",
            is_private=True,
        )

    assert fake.request_count == 0
    with db_pool.connection() as conn:
        count_row = conn.execute("SELECT COUNT(*) FROM llm_calls").fetchone()
    assert count_row == (0,)
    assert "PRIVATE_RESUME_SECRET" not in log_stream.getvalue()
    assert "PRIVATE_CHAT_SECRET" not in log_stream.getvalue()


def test_paid_tier_allows_private_request_without_caching(
    db_pool: ConnectionPool[Connection[TupleRow]],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GEMINI_TIER", "paid")

    payload = (
        '{"note":"SYNTHETIC","company":"Examplecorp","role_family":"backend","seniority":"mid","remote_type":"remote"}'
    )
    fake = FakeLLMClient(
        [make_fake_text_response(payload), make_fake_text_response(payload)],
        settings=Settings(_env_file=None),
        db=db_pool,
    )

    res1 = fake.generate_structured(
        SyntheticExtractionSchema,
        "PRIVATE_TEXT",
        "extract",
        contains_user_text=True,
        is_private=True,
    )
    res2 = fake.generate_structured(
        SyntheticExtractionSchema,
        "PRIVATE_TEXT",
        "extract",
        contains_user_text=True,
        is_private=True,
    )
    assert res1.data.company == "Examplecorp"
    assert res2.from_cache is False
    assert fake.request_count == 2


def test_missing_key_reports_unavailable_and_caller_can_fall_back(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)

    gemini = build_llm_client(settings=Settings(_env_file=None))
    assert gemini.status == "unavailable"
    assert gemini.is_available is False

    with pytest.raises(LLMUnavailableError):
        gemini.generate_structured(SyntheticExtractionSchema, "SYNTHETIC", "extract")

    with pytest.raises(LLMUnavailableError):
        gemini.generate_with_tools([], [], "agent")

    fake_unavailable = FakeLLMClient(available=False, settings=Settings(_env_file=None))
    assert fake_unavailable.status == "unavailable"

    def search_with_optional_llm(llm: LLMClient) -> str:
        if llm.status == "unavailable":
            return "rules-fallback"
        try:
            return llm.generate_structured(SyntheticExtractionSchema, "SYNTHETIC", "extract").data.company
        except LLMUnavailableError:
            return "rules-fallback"

    assert search_with_optional_llm(gemini) == "rules-fallback"
    assert search_with_optional_llm(fake_unavailable) == "rules-fallback"
