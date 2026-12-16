"""Tests for Postgres-backed LLM cache behavior and user-text exclusion."""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path
from typing import Literal

import pytest
from psycopg import Connection
from psycopg.rows import TupleRow
from psycopg_pool import ConnectionPool
from pydantic import BaseModel, ConfigDict, Field

from jobmatch.config import LLMConfig, ModelLimits, Settings, load_limits
from jobmatch.llm import (
    FakeLLMClient,
    LlmCache,
    compute_cache_key,
    compute_content_hash,
    make_fake_text_response,
)


class _ExtractV1(BaseModel):
    model_config = ConfigDict(extra="forbid")

    company: str = Field(min_length=1)
    seniority: Literal["entry", "mid", "senior"]


class _ExtractV2(BaseModel):
    model_config = ConfigDict(extra="forbid")

    company: str = Field(min_length=1)
    seniority: Literal["entry", "mid", "senior"]
    remote: bool = False


def test_same_cache_key_served_with_zero_model_requests_and_zero_quota(
    db_pool: ConnectionPool[Connection[TupleRow]],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    base_limits = load_limits()
    # Set RPD=1 (with safety_margin=1.0) so a second real call would be refused by quota;
    # the cache hit must succeed with 0 requests and 0 quota consumption.
    tight_llm = base_limits.llm.model_copy(
        update={
            "safety_margin": 1.0,
            "models": {
                base_limits.llm.default_model: ModelLimits(
                    rpm=1,
                    rpd=1,
                    input_tpm=10000,
                    checked_on=None,
                    paid_input_usd=0.30,
                    paid_output_usd=2.50,
                )
            },
            "budgets": base_limits.llm.budgets.model_copy(
                update={
                    "backfill": base_limits.llm.budgets.backfill.model_copy(update={"extract": 1}),
                }
            ),
        }
    )
    limits = base_limits.model_copy(update={"llm": tight_llm})

    payload = '{"company":"Examplecorp","seniority":"entry"}'
    client = FakeLLMClient(
        [make_fake_text_response(payload, prompt_tokens=200, output_tokens=20, thought_tokens=10)],
        limits=limits,
        settings=Settings(_env_file=None),
        db=db_pool,
    )
    content_hash = compute_content_hash("SYNTHETIC posting body for Examplecorp")

    first = client.generate_structured(
        _ExtractV1,
        "Extract Examplecorp",
        "extract",
        prompt_version="p1",
        content_hash=content_hash,
    )
    second = client.generate_structured(
        _ExtractV1,
        "Extract Examplecorp",
        "extract",
        prompt_version="p1",
        content_hash=content_hash,
    )

    assert first.from_cache is False
    assert second.from_cache is True
    assert second.data == first.data
    assert second.usage.input_tokens == 0
    assert second.usage.output_tokens == 0
    assert second.usage.thought_tokens == 0
    assert second.paid_equivalent_usd == Decimal("0.000000")
    assert client.request_count == 1

    with db_pool.connection() as conn:
        cache_count = conn.execute("SELECT COUNT(*) FROM llm_cache").fetchone()
        call_statuses = conn.execute("SELECT status, paid_equivalent_usd FROM llm_calls ORDER BY id").fetchall()

    assert cache_count == (1,)
    assert call_statuses[0][0] == "ok"
    assert call_statuses[1] == ("cache_hit", Decimal("0.000000"))


def test_cache_key_varies_by_model_prompt_version_schema_and_content_hash(
    db_pool: ConnectionPool[Connection[TupleRow]],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    base_limits = load_limits()
    alt_model = "synthetic-alt-model"
    models = dict(base_limits.llm.models)
    models[alt_model] = models[base_limits.llm.default_model]
    llm_cfg: LLMConfig = base_limits.llm.model_copy(update={"models": models})
    limits = base_limits.model_copy(update={"llm": llm_cfg})

    h1 = compute_content_hash("posting-1")
    h2 = compute_content_hash("posting-2")

    default_model = limits.llm.default_model
    k_base = compute_cache_key(model=default_model, prompt_version="p1", schema=_ExtractV1, content_hash=h1)
    k_model = compute_cache_key(model=alt_model, prompt_version="p1", schema=_ExtractV1, content_hash=h1)
    k_ver = compute_cache_key(model=default_model, prompt_version="p2", schema=_ExtractV1, content_hash=h1)
    k_schema = compute_cache_key(model=default_model, prompt_version="p1", schema=_ExtractV2, content_hash=h1)
    k_hash = compute_cache_key(model=default_model, prompt_version="p1", schema=_ExtractV1, content_hash=h2)

    assert len({k_base, k_model, k_ver, k_schema, k_hash}) == 5

    v1_json = '{"company":"Examplecorp","seniority":"mid"}'
    v2_json = '{"company":"Examplecorp","seniority":"mid","remote":true}'
    client = FakeLLMClient(
        [
            make_fake_text_response(v1_json),
            make_fake_text_response(v1_json),
            make_fake_text_response(v1_json),
            make_fake_text_response(v2_json),
            make_fake_text_response(v1_json),
        ],
        limits=limits,
        settings=Settings(_env_file=None),
        db=db_pool,
    )

    client.generate_structured(_ExtractV1, "prompt", "extract", prompt_version="p1", content_hash=h1)
    client.generate_structured(_ExtractV1, "prompt", "extract", prompt_version="p1", content_hash=h1, model=alt_model)
    client.generate_structured(_ExtractV1, "prompt", "extract", prompt_version="p2", content_hash=h1)
    client.generate_structured(_ExtractV2, "prompt", "extract", prompt_version="p1", content_hash=h1)
    client.generate_structured(_ExtractV1, "prompt", "extract", prompt_version="p1", content_hash=h2)

    assert client.request_count == 5


def test_calls_with_user_text_or_agent_purpose_are_never_cached(
    db_pool: ConnectionPool[Connection[TupleRow]],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    payload = '{"company":"Examplecorp","seniority":"entry"}'
    client = FakeLLMClient(
        [
            make_fake_text_response(payload),
            make_fake_text_response(payload),
            make_fake_text_response(payload),
            make_fake_text_response(payload),
        ],
        settings=Settings(_env_file=None),
        db=db_pool,
    )
    h = compute_content_hash("SYNTHETIC_USER_CHAT_OR_PROFILE")

    # 1. Explicit contains_user_text=True must bypass both cache read and cache write.
    r1 = client.generate_structured(
        _ExtractV1,
        "user text prompt",
        "extract",
        prompt_version="p1",
        content_hash=h,
        contains_user_text=True,
    )
    r2 = client.generate_structured(
        _ExtractV1,
        "user text prompt",
        "extract",
        prompt_version="p1",
        content_hash=h,
        contains_user_text=True,
    )
    assert r1.from_cache is False
    assert r2.from_cache is False

    # 2. Purpose='agent' must never be cached even if contains_user_text=False is passed.
    r3 = client.generate_structured(
        _ExtractV1,
        "agent prompt",
        "agent",
        prompt_version="p1",
        content_hash=h,
        contains_user_text=False,
    )
    r4 = client.generate_structured(
        _ExtractV1,
        "agent prompt",
        "agent",
        prompt_version="p1",
        content_hash=h,
        contains_user_text=False,
    )
    assert r3.from_cache is False
    assert r4.from_cache is False
    assert client.request_count == 4

    # Direct LlmCache.put/get also refuses user-text entries.
    cache = LlmCache(db_pool)
    stored = cache.put(
        _ExtractV1(company="Examplecorp", seniority="entry"),
        model=client.limits.llm.default_model,
        prompt_version="p1",
        purpose="extract",
        content_hash=h,
        contains_user_text=True,
    )
    assert stored is False

    with db_pool.connection() as conn:
        row = conn.execute("SELECT COUNT(*) FROM llm_cache").fetchone()
    assert row == (0,)
