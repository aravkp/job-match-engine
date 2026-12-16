"""Shared Postgres-backed LLM quota enforcement using advisory locks and llm_calls."""

from __future__ import annotations

import hashlib
import math
import time as time_module
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, time, timedelta
from typing import Literal
from zoneinfo import ZoneInfo

from psycopg import Connection
from psycopg.rows import TupleRow

from jobmatch.config import LLMConfig, OverBudgetAction
from jobmatch.db.sql import get_query
from jobmatch.llm.base import DbTarget, LLMPurpose, QuotaExceededError, TokenUsage, run_in_tx
from jobmatch.llm.call_log import emit_llm_call_log
from jobmatch.queue.jobs import ensure_utc


@dataclass(frozen=True, slots=True)
class EffectiveQuotaLimits:
    """Effective per-model and per-purpose limits after applying safety_margin."""

    rpm: int
    rpd: int
    input_tpm: int
    purpose_rpd: int | None


@dataclass(frozen=True, slots=True)
class QuotaDecision:
    """Outcome of a single atomic quota check under the advisory lock."""

    action: Literal["allow", "delay", "refuse"]
    model: str
    purpose: LLMPurpose
    call_id: int | None = None
    created_at: datetime | None = None
    reason: str = "ok"
    retry_after_seconds: float | None = None
    rpm_used: int = 0
    tpm_used: int = 0
    rpd_used: int = 0
    purpose_rpd_used: int = 0


@dataclass(frozen=True, slots=True)
class QuotaLease:
    """Reservation handle representing one granted call slot in llm_calls."""

    call_id: int
    model: str
    purpose: LLMPurpose
    created_at: datetime


def advisory_lock_key(model: str) -> int:
    """Derive a deterministic positive 63-bit Postgres advisory lock key for a model."""
    digest = hashlib.sha256(f"jobmatch.llm.quota:{model}".encode()).digest()
    raw = int.from_bytes(digest[:8], "big") & 0x7FFFFFFFFFFFFFFF
    return raw if raw != 0 else 1


def day_window_utc(now_utc: datetime, timezone_name: str) -> tuple[datetime, datetime]:
    """Return (day_start_utc, next_midnight_utc) for now_utc in the configured reset timezone."""
    tz = ZoneInfo(timezone_name)
    local_now = ensure_utc(now_utc).astimezone(tz)
    local_midnight = datetime.combine(local_now.date(), time.min, tzinfo=tz)
    next_local_midnight = datetime.combine(local_now.date() + timedelta(days=1), time.min, tzinfo=tz)
    return local_midnight.astimezone(UTC), next_local_midnight.astimezone(UTC)


def effective_limits(llm_config: LLMConfig, model: str, purpose: LLMPurpose) -> EffectiveQuotaLimits:
    """Compute effective RPM, RPD, input TPM, and purpose RPD caps for (model, purpose)."""
    model_limits = llm_config.get_model_limits(model)
    margin = llm_config.safety_margin
    rpm = max(1, math.floor(model_limits.rpm * margin))
    rpd = max(1, math.floor(model_limits.rpd * margin))
    input_tpm = max(1, math.floor(model_limits.input_tpm * margin))
    raw_purpose_budget = llm_config.purpose_budget(purpose)
    purpose_rpd = min(raw_purpose_budget, rpd) if raw_purpose_budget is not None else None
    return EffectiveQuotaLimits(
        rpm=rpm,
        rpd=rpd,
        input_tpm=input_tpm,
        purpose_rpd=purpose_rpd,
    )


def _to_utc(value: object) -> datetime:
    if not isinstance(value, datetime):
        raise TypeError(f"Expected datetime from Postgres, got {type(value).__name__}")
    return ensure_utc(value)


def _compute_tpm_wait_seconds(
    conn: Connection[TupleRow],
    *,
    model: str,
    minute_start: datetime,
    now_utc: datetime,
    upper_now: datetime | None,
    tpm_used: int,
    estimated_input_tokens: int,
    effective_tpm: int,
) -> float:
    rows = conn.execute(
        get_query("get_minute_token_events", "llm.sql"),
        {
            "model": model,
            "minute_start": minute_start,
            "upper_now": upper_now,
        },
    ).fetchall()
    freed = 0
    for created_at_raw, tokens_raw in rows:
        freed += int(tokens_raw)
        if (tpm_used - freed) + estimated_input_tokens <= effective_tpm:
            event_at = _to_utc(created_at_raw)
            return max(0.0, ((event_at + timedelta(seconds=60)) - now_utc).total_seconds())
    return 60.0


class QuotaManager:
    """Postgres advisory-lock quota manager shared across API and worker processes."""

    def __init__(
        self,
        db: DbTarget,
        llm_config: LLMConfig,
        *,
        clock: Callable[[], datetime] | None = None,
        sleep_fn: Callable[[float], None] | None = None,
    ) -> None:
        self._db = db
        self._config = llm_config
        self._clock = clock
        self._sleep_fn = time_module.sleep if sleep_fn is None else sleep_fn

    def _current_time_utc(self, conn: Connection[TupleRow]) -> datetime:
        if self._clock is not None:
            return ensure_utc(self._clock())
        row = conn.execute("SELECT clock_timestamp()").fetchone()
        if row is None:
            raise RuntimeError("SELECT clock_timestamp() returned no row")
        return _to_utc(row[0])

    def _check_or_reserve_tx(
        self,
        conn: Connection[TupleRow],
        *,
        model: str,
        purpose: LLMPurpose,
        estimated_input_tokens: int,
        request_id: str | None,
        on_over_budget: OverBudgetAction | None,
        max_delay_seconds: float | None,
        remaining_delay_budget: float,
        reserve_on_allow: bool,
        record_refusal: bool,
    ) -> QuotaDecision:
        if estimated_input_tokens < 0:
            raise ValueError("estimated_input_tokens must be >= 0")

        lock_key = advisory_lock_key(model)
        conn.execute(get_query("acquire_quota_lock", "llm.sql"), {"lock_key": lock_key})

        now_utc = self._current_time_utc(conn)
        upper_now = None if self._clock is None else now_utc
        minute_start = now_utc - timedelta(seconds=60)
        day_start, next_midnight = day_window_utc(now_utc, self._config.rpd_reset_timezone)
        limits = effective_limits(self._config, model, purpose)

        usage_row = conn.execute(
            get_query("get_quota_usage", "llm.sql"),
            {
                "model": model,
                "purpose": purpose,
                "minute_start": minute_start,
                "day_start": day_start,
                "upper_now": upper_now,
            },
        ).fetchone()
        if usage_row is None:
            raise RuntimeError("get_quota_usage returned no row")

        rpm_used = int(usage_row[0])
        tpm_used = int(usage_row[1])
        oldest_minute_raw = usage_row[2]
        rpd_used = int(usage_row[3])
        purpose_rpd_used = int(usage_row[4])

        blocked_reason: str | None = None
        wait_seconds: float | None = None

        if limits.purpose_rpd is not None and purpose_rpd_used >= limits.purpose_rpd:
            blocked_reason = "purpose_rpd_exceeded"
            wait_seconds = max(0.0, (next_midnight - now_utc).total_seconds())
        elif rpd_used >= limits.rpd:
            blocked_reason = "model_rpd_exceeded"
            wait_seconds = max(0.0, (next_midnight - now_utc).total_seconds())
        elif rpm_used >= limits.rpm:
            blocked_reason = "rpm_exceeded"
            if oldest_minute_raw is not None:
                oldest_minute = _to_utc(oldest_minute_raw)
                wait_seconds = max(0.0, ((oldest_minute + timedelta(seconds=60)) - now_utc).total_seconds())
            else:
                wait_seconds = 60.0
        elif tpm_used + estimated_input_tokens > limits.input_tpm:
            if estimated_input_tokens > limits.input_tpm:
                blocked_reason = "input_tpm_request_too_large"
                wait_seconds = None
            else:
                blocked_reason = "input_tpm_exceeded"
                wait_seconds = _compute_tpm_wait_seconds(
                    conn,
                    model=model,
                    minute_start=minute_start,
                    now_utc=now_utc,
                    upper_now=upper_now,
                    tpm_used=tpm_used,
                    estimated_input_tokens=estimated_input_tokens,
                    effective_tpm=limits.input_tpm,
                )

        if blocked_reason is None:
            call_id: int | None = None
            created_at: datetime | None = None
            if reserve_on_allow:
                reserved_row = conn.execute(
                    get_query("reserve_llm_call", "llm.sql"),
                    {
                        "request_id": request_id,
                        "purpose": purpose,
                        "model": model,
                        "estimated_input_tokens": estimated_input_tokens,
                        "now": now_utc,
                    },
                ).fetchone()
                if reserved_row is None:
                    raise RuntimeError("reserve_llm_call returned no row")
                call_id = int(reserved_row[0])
                created_at = _to_utc(reserved_row[1])
            return QuotaDecision(
                action="allow",
                model=model,
                purpose=purpose,
                call_id=call_id,
                created_at=created_at,
                reason="ok",
                retry_after_seconds=0.0,
                rpm_used=rpm_used,
                tpm_used=tpm_used,
                rpd_used=rpd_used,
                purpose_rpd_used=purpose_rpd_used,
            )

        policy = self._config.over_budget.for_purpose(purpose) if on_over_budget is None else on_over_budget
        max_wait = self._config.max_delay_seconds if max_delay_seconds is None else max_delay_seconds
        effective_budget = min(max_wait, remaining_delay_budget)

        can_delay = policy == "delay" and wait_seconds is not None and wait_seconds <= effective_budget
        if can_delay:
            return QuotaDecision(
                action="delay",
                model=model,
                purpose=purpose,
                reason=blocked_reason,
                retry_after_seconds=wait_seconds,
                rpm_used=rpm_used,
                tpm_used=tpm_used,
                rpd_used=rpd_used,
                purpose_rpd_used=purpose_rpd_used,
            )

        if record_refusal:
            conn.execute(
                get_query("insert_llm_call", "llm.sql"),
                {
                    "request_id": request_id,
                    "purpose": purpose,
                    "model": model,
                    "status": "rate_limited",
                    "input_tokens": None,
                    "output_tokens": None,
                    "thought_tokens": None,
                    "latency_ms": 0,
                    "paid_equivalent_usd": None,
                    "now": now_utc,
                },
            )
        return QuotaDecision(
            action="refuse",
            model=model,
            purpose=purpose,
            reason=blocked_reason,
            retry_after_seconds=wait_seconds,
            rpm_used=rpm_used,
            tpm_used=tpm_used,
            rpd_used=rpd_used,
            purpose_rpd_used=purpose_rpd_used,
        )

    def check(
        self,
        *,
        model: str,
        purpose: LLMPurpose,
        estimated_input_tokens: int = 0,
        on_over_budget: OverBudgetAction | None = None,
        max_delay_seconds: float | None = None,
    ) -> QuotaDecision:
        """Inspect quota state under the advisory lock without reserving or sleeping."""
        effective_max = self._config.max_delay_seconds if max_delay_seconds is None else max_delay_seconds
        return run_in_tx(
            self._db,
            lambda conn: self._check_or_reserve_tx(
                conn,
                model=model,
                purpose=purpose,
                estimated_input_tokens=estimated_input_tokens,
                request_id=None,
                on_over_budget=on_over_budget,
                max_delay_seconds=max_delay_seconds,
                remaining_delay_budget=effective_max,
                reserve_on_allow=False,
                record_refusal=False,
            ),
        )

    def acquire(
        self,
        *,
        model: str,
        purpose: LLMPurpose,
        estimated_input_tokens: int = 0,
        request_id: str | None = None,
        on_over_budget: OverBudgetAction | None = None,
        max_delay_seconds: float | None = None,
    ) -> QuotaLease:
        """Reserve one quota slot (delaying if configured and within budget), or raise QuotaExceededError."""
        max_wait = self._config.max_delay_seconds if max_delay_seconds is None else max_delay_seconds
        if max_wait < 0:
            raise ValueError("max_delay_seconds must be >= 0")
        remaining_delay_budget = max_wait

        while True:
            budget = remaining_delay_budget

            def _step(conn: Connection[TupleRow], current_budget: float = budget) -> QuotaDecision:
                return self._check_or_reserve_tx(
                    conn,
                    model=model,
                    purpose=purpose,
                    estimated_input_tokens=estimated_input_tokens,
                    request_id=request_id,
                    on_over_budget=on_over_budget,
                    max_delay_seconds=max_wait,
                    remaining_delay_budget=current_budget,
                    reserve_on_allow=True,
                    record_refusal=True,
                )

            decision = run_in_tx(self._db, _step)
            if decision.action == "allow":
                if decision.call_id is None or decision.created_at is None:
                    raise RuntimeError("QuotaDecision allow returned without call_id/created_at")
                return QuotaLease(
                    call_id=decision.call_id,
                    model=model,
                    purpose=purpose,
                    created_at=decision.created_at,
                )
            if decision.action == "refuse":
                emit_llm_call_log(
                    purpose=purpose,
                    model=model,
                    status="rate_limited",
                    usage=TokenUsage(),
                    latency_ms=0,
                    paid_equivalent_usd=None,
                )
                raise QuotaExceededError(
                    f"LLM quota exceeded for model={model!r}, purpose={purpose!r} ({decision.reason})",
                    purpose=purpose,
                    model=model,
                    reason=decision.reason,
                    retry_after_seconds=decision.retry_after_seconds,
                )

            wait_s = max(decision.retry_after_seconds or 0.0, 0.001)
            self._sleep_fn(wait_s)
            remaining_delay_budget = max(0.0, remaining_delay_budget - wait_s)
