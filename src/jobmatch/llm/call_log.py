"""Token accounting, paid-tier cost calculation, llm_calls persistence, and JSON event logging."""

from __future__ import annotations

import logging
from datetime import datetime
from decimal import ROUND_HALF_UP, Decimal

from google.genai import types
from psycopg import Connection
from psycopg.rows import TupleRow

from jobmatch.config import ModelLimits
from jobmatch.db.sql import get_query
from jobmatch.llm.base import DbTarget, LLMCallStatus, LLMPurpose, TokenUsage, run_in_tx
from jobmatch.logging import log_event

_ONE_MILLION = Decimal("1000000")
_COST_QUANTUM = Decimal("0.000001")


def extract_token_usage(response: types.GenerateContentResponse) -> TokenUsage:
    """Extract input, output, thought, and total token counts from a GenAI response."""
    meta = response.usage_metadata
    if meta is None:
        return TokenUsage()

    prompt_tokens = meta.prompt_token_count
    tool_prompt_tokens = meta.tool_use_prompt_token_count
    if prompt_tokens is not None or tool_prompt_tokens is not None:
        input_tokens: int | None = (prompt_tokens or 0) + (tool_prompt_tokens or 0)
    else:
        input_tokens = None

    return TokenUsage(
        input_tokens=input_tokens,
        output_tokens=meta.candidates_token_count,
        thought_tokens=meta.thoughts_token_count,
        total_tokens=meta.total_token_count,
    )


def compute_paid_equivalent_usd(usage: TokenUsage, model_limits: ModelLimits) -> Decimal | None:
    """Compute what a call would cost on the paid tier using config/limits.yaml rates."""
    if usage.input_tokens is None and usage.output_tokens is None and usage.thought_tokens is None:
        return None
    in_tokens = Decimal(usage.input_tokens or 0)
    out_tokens = Decimal((usage.output_tokens or 0) + (usage.thought_tokens or 0))
    input_cost = (in_tokens / _ONE_MILLION) * Decimal(str(model_limits.paid_input_usd))
    output_cost = (out_tokens / _ONE_MILLION) * Decimal(str(model_limits.paid_output_usd))
    return (input_cost + output_cost).quantize(_COST_QUANTUM, rounding=ROUND_HALF_UP)


def record_llm_call(
    db: DbTarget,
    *,
    request_id: str | None,
    purpose: LLMPurpose,
    model: str,
    status: LLMCallStatus,
    usage: TokenUsage,
    latency_ms: int,
    paid_equivalent_usd: Decimal | None,
    now: datetime | None = None,
) -> int:
    """Insert a completed or refused call row into llm_calls and return its id."""
    params = {
        "request_id": request_id,
        "purpose": purpose,
        "model": model,
        "status": status,
        "input_tokens": usage.input_tokens,
        "output_tokens": usage.output_tokens,
        "thought_tokens": usage.thought_tokens,
        "latency_ms": max(0, latency_ms),
        "paid_equivalent_usd": paid_equivalent_usd,
        "now": now,
    }

    def _insert(conn: Connection[TupleRow]) -> int:
        row = conn.execute(get_query("insert_llm_call", "llm.sql"), params).fetchone()
        if row is None:
            raise RuntimeError("insert_llm_call returned no row")
        return int(row[0])

    return run_in_tx(db, _insert)


def finish_reserved_llm_call(
    db: DbTarget,
    *,
    call_id: int,
    status: LLMCallStatus,
    usage: TokenUsage,
    latency_ms: int,
    paid_equivalent_usd: Decimal | None,
) -> None:
    """Update a reserved llm_calls row with final status, tokens, latency, and cost."""
    params = {
        "call_id": call_id,
        "status": status,
        "input_tokens": usage.input_tokens,
        "output_tokens": usage.output_tokens,
        "thought_tokens": usage.thought_tokens,
        "latency_ms": max(0, latency_ms),
        "paid_equivalent_usd": paid_equivalent_usd,
    }

    def _update(conn: Connection[TupleRow]) -> None:
        row = conn.execute(get_query("finish_llm_call", "llm.sql"), params).fetchone()
        if row is None:
            raise KeyError(f"Reserved llm_calls row {call_id} not found")

    run_in_tx(db, _update)


def emit_llm_call_log(
    *,
    purpose: LLMPurpose,
    model: str,
    status: LLMCallStatus,
    usage: TokenUsage,
    latency_ms: int,
    paid_equivalent_usd: Decimal | None,
    logger: logging.Logger | None = None,
) -> None:
    """Emit a structured JSON log event without any prompt or user text."""
    level = logging.WARNING if status in {"rate_limited", "invalid", "error"} else logging.INFO
    cost_str = f"{paid_equivalent_usd:.6f}" if paid_equivalent_usd is not None else None
    log_event(
        "llm.call",
        level=level,
        logger=logger,
        purpose=purpose,
        model=model,
        status=status,
        input_tokens=usage.input_tokens,
        output_tokens=usage.output_tokens,
        thought_tokens=usage.thought_tokens,
        latency_ms=max(0, latency_ms),
        paid_equivalent_usd=cost_str,
    )
