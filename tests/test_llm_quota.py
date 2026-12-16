"""Postgres quota tests: concurrency, RPM/TPM/RPD/purpose budgets, timezone reset, and delay/refuse."""

from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

import pytest
from psycopg import Connection
from psycopg.rows import TupleRow
from psycopg_pool import ConnectionPool
from pydantic import BaseModel, ConfigDict

from jobmatch.config import LimitsConfig, ModelLimits, OverBudgetAction, OverBudgetPolicy, Settings, load_limits
from jobmatch.llm import FakeLLMClient, QuotaExceededError, QuotaManager, make_fake_text_response


class _TinySchema(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ok: bool = True


class _ThreadSafeFakeClock:
    def __init__(self, initial: datetime) -> None:
        self._lock = threading.Lock()
        self._now = initial
        self.sleeps: list[float] = []

    def now(self) -> datetime:
        with self._lock:
            return self._now

    def advance(self, seconds: float) -> None:
        with self._lock:
            from datetime import timedelta

            self._now = self._now + timedelta(seconds=seconds)

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.advance(seconds)


def _limits_with(
    *,
    rpm: int = 10,
    rpd: int = 100,
    input_tpm: int = 10000,
    safety_margin: float = 1.0,
    extract_budget: int = 50,
    agent_budget: int = 20,
    judge_budget: int = 20,
    extract_action: OverBudgetAction = "delay",
    agent_action: OverBudgetAction = "refuse",
    max_delay_seconds: float = 65.0,
    timezone_name: str = "America/Los_Angeles",
) -> LimitsConfig:
    base = load_limits()
    model_name = base.llm.default_model
    llm_cfg = base.llm.model_copy(
        update={
            "models": {
                model_name: ModelLimits(
                    rpm=rpm,
                    rpd=rpd,
                    input_tpm=input_tpm,
                    checked_on=None,
                    paid_input_usd=0.30,
                    paid_output_usd=2.50,
                )
            },
            "rpd_reset_timezone": timezone_name,
            "safety_margin": safety_margin,
            "budget_mode": "backfill",
            "budgets": base.llm.budgets.model_copy(
                update={
                    "backfill": base.llm.budgets.backfill.model_copy(
                        update={
                            "extract": extract_budget,
                            "agent": agent_budget,
                            "judge": judge_budget,
                        }
                    )
                }
            ),
            "over_budget": OverBudgetPolicy(
                extract=extract_action,
                agent=agent_action,
                judge="delay",
                rerank_eval="delay",
                probe="refuse",
            ),
            "max_delay_seconds": max_delay_seconds,
        }
    )
    return base.model_copy(update={"llm": llm_cfg})


def test_concurrent_callers_never_exceed_rpm_budget(
    db_pool: ConnectionPool[Connection[TupleRow]],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    clock = _ThreadSafeFakeClock(datetime(2026, 12, 16, 18, 0, 0, tzinfo=UTC))
    # rpm=3 with safety_margin=0.9 -> effective rpm = floor(3 * 0.9) = 2.
    limits = _limits_with(rpm=3, rpd=50, safety_margin=0.9, agent_budget=20, agent_action="refuse")
    client = FakeLLMClient(
        [make_fake_text_response('{"ok":true}') for _ in range(6)],
        limits=limits,
        settings=Settings(_env_file=None),
        db=db_pool,
        clock=clock.now,
    )

    barrier = threading.Barrier(4)
    results: list[str] = []
    results_lock = threading.Lock()

    def worker(idx: int) -> None:
        barrier.wait(timeout=5.0)
        try:
            client.generate_structured(
                _TinySchema,
                f"prompt {idx}",
                "agent",
                use_cache=False,
            )
            outcome = "ok"
        except QuotaExceededError:
            outcome = "refused"
        with results_lock:
            results.append(outcome)

    with ThreadPoolExecutor(max_workers=4) as executor:
        futures = [executor.submit(worker, i) for i in range(4)]
        for fut in futures:
            fut.result(timeout=10.0)

    assert results.count("ok") == 2
    assert results.count("refused") == 2
    assert client.request_count == 2

    with db_pool.connection() as conn:
        rows = conn.execute("SELECT status, COUNT(*) FROM llm_calls GROUP BY status").fetchall()
    counts = {row[0]: int(row[1]) for row in rows}
    assert counts == {"ok": 2, "rate_limited": 2}


def test_concurrent_callers_never_exceed_purpose_daily_budget(
    db_pool: ConnectionPool[Connection[TupleRow]],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    clock = _ThreadSafeFakeClock(datetime(2026, 12, 16, 18, 0, 0, tzinfo=UTC))
    # extract_budget=2 even though model rpd=50 and rpm=20.
    limits = _limits_with(
        rpm=20,
        rpd=50,
        safety_margin=1.0,
        extract_budget=2,
        judge_budget=3,
        extract_action="refuse",
    )
    client = FakeLLMClient(
        [make_fake_text_response('{"ok":true}') for _ in range(6)],
        limits=limits,
        settings=Settings(_env_file=None),
        db=db_pool,
        clock=clock.now,
    )

    barrier = threading.Barrier(4)
    outcomes: list[str] = []
    lock = threading.Lock()

    def worker(idx: int) -> None:
        barrier.wait(timeout=5.0)
        try:
            client.generate_structured(
                _TinySchema,
                f"extract {idx}",
                "extract",
                use_cache=False,
            )
            tag = "ok"
        except QuotaExceededError as exc:
            tag = exc.reason
        with lock:
            outcomes.append(tag)

    with ThreadPoolExecutor(max_workers=4) as executor:
        futures = [executor.submit(worker, i) for i in range(4)]
        for fut in futures:
            fut.result(timeout=10.0)

    assert outcomes.count("ok") == 2
    assert outcomes.count("purpose_rpd_exceeded") == 2

    # Unrelated purpose ('judge') still has its own budget available.
    judge_res = client.generate_structured(_TinySchema, "judge 1", "judge", use_cache=False)
    assert judge_res.data.ok is True


def test_daily_quota_resets_at_midnight_in_configured_timezone(
    db_pool: ConnectionPool[Connection[TupleRow]],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    # 2026-12-16T07:59:50Z is 2026-12-15 23:59:50 PST (America/Los_Angeles, UTC-8).
    clock = _ThreadSafeFakeClock(datetime(2026, 12, 16, 7, 59, 50, tzinfo=UTC))
    limits = _limits_with(
        rpm=10,
        rpd=2,
        safety_margin=1.0,
        extract_budget=2,
        extract_action="refuse",
        timezone_name="America/Los_Angeles",
    )
    client = FakeLLMClient(
        [make_fake_text_response('{"ok":true}') for _ in range(4)],
        limits=limits,
        settings=Settings(_env_file=None),
        db=db_pool,
        clock=clock.now,
    )

    client.generate_structured(_TinySchema, "p1", "extract", use_cache=False)
    client.generate_structured(_TinySchema, "p2", "extract", use_cache=False)

    # 23:59:55 PST on Dec 15 (already Dec 16 07:59:55 UTC) must STILL be over budget.
    clock.advance(5.0)
    with pytest.raises(QuotaExceededError) as exc_info:
        client.generate_structured(_TinySchema, "p3", "extract", use_cache=False)
    assert exc_info.value.reason == "purpose_rpd_exceeded"

    # Advance 6 seconds to 2026-12-16 00:00:01 PST -> daily quota has reset!
    clock.advance(6.0)
    res_after_midnight = client.generate_structured(_TinySchema, "p4", "extract", use_cache=False)
    assert res_after_midnight.data.ok is True


def test_over_budget_delays_or_refuses_as_configured(
    db_pool: ConnectionPool[Connection[TupleRow]],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    clock = _ThreadSafeFakeClock(datetime(2026, 12, 16, 18, 0, 0, tzinfo=UTC))
    limits = _limits_with(
        rpm=1,
        rpd=10,
        safety_margin=1.0,
        extract_budget=10,
        agent_budget=10,
        extract_action="delay",
        agent_action="refuse",
        max_delay_seconds=65.0,
    )
    model = limits.llm.default_model
    quota = QuotaManager(db_pool, limits.llm, clock=clock.now, sleep_fn=clock.sleep)
    client = FakeLLMClient(
        [
            make_fake_text_response('{"ok":true}'),
            make_fake_text_response('{"ok":true}'),
            make_fake_text_response('{"ok":true}'),
        ],
        limits=limits,
        settings=Settings(_env_file=None),
        db=db_pool,
        quota_manager=quota,
        clock=clock.now,
        sleep_fn=clock.sleep,
    )

    # First call uses the 1 RPM slot at t=0.
    client.generate_structured(_TinySchema, "first", "extract", use_cache=False)

    # Non-blocking check shows 'delay' for extract and 'refuse' for agent.
    assert quota.check(model=model, purpose="extract").action == "delay"
    assert quota.check(model=model, purpose="agent").action == "refuse"

    # Agent (configured 'refuse') fails immediately without sleeping.
    sleep_count_before = len(clock.sleeps)
    with pytest.raises(QuotaExceededError):
        client.generate_structured(_TinySchema, "agent-now", "agent", use_cache=False)
    assert len(clock.sleeps) == sleep_count_before

    # Extract (configured 'delay') sleeps until the 60s window clears and succeeds.
    delayed = client.generate_structured(_TinySchema, "second", "extract", use_cache=False)
    assert delayed.data.ok is True
    assert len(clock.sleeps) == 1
    assert clock.sleeps[0] >= 60.0


def test_concurrent_delay_callers_serialize_across_minute_windows(
    db_pool: ConnectionPool[Connection[TupleRow]],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    clock = _ThreadSafeFakeClock(datetime(2026, 12, 16, 18, 0, 0, tzinfo=UTC))
    limits = _limits_with(
        rpm=1,
        rpd=10,
        safety_margin=1.0,
        extract_budget=10,
        extract_action="delay",
        max_delay_seconds=65.0,
    )
    client = FakeLLMClient(
        [make_fake_text_response('{"ok":true}'), make_fake_text_response('{"ok":true}')],
        limits=limits,
        settings=Settings(_env_file=None),
        db=db_pool,
        clock=clock.now,
        sleep_fn=clock.sleep,
    )

    barrier = threading.Barrier(2)

    def run_call(idx: int) -> bool:
        barrier.wait(timeout=5.0)
        res = client.generate_structured(_TinySchema, f"job {idx}", "extract", use_cache=False)
        return res.data.ok

    with ThreadPoolExecutor(max_workers=2) as executor:
        outcomes = [f.result(timeout=10.0) for f in [executor.submit(run_call, 0), executor.submit(run_call, 1)]]

    assert outcomes == [True, True]
    with db_pool.connection() as conn:
        timestamps = [
            row[0] for row in conn.execute("SELECT created_at FROM llm_calls ORDER BY created_at ASC").fetchall()
        ]
    assert len(timestamps) == 2
    assert (timestamps[1] - timestamps[0]).total_seconds() >= 60.0


@pytest.mark.parametrize("action", ["delay", "refuse"])
def test_input_tpm_limit_enforced(
    db_pool: ConnectionPool[Connection[TupleRow]],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    action: Literal["delay", "refuse"],
) -> None:
    monkeypatch.chdir(tmp_path)
    clock = _ThreadSafeFakeClock(datetime(2026, 12, 16, 18, 0, 0, tzinfo=UTC))
    limits = _limits_with(
        rpm=10,
        rpd=10,
        input_tpm=100,
        safety_margin=1.0,
        extract_budget=10,
        extract_action=action,
        max_delay_seconds=65.0,
    )
    client = FakeLLMClient(
        [
            make_fake_text_response('{"ok":true}', prompt_tokens=70, output_tokens=10, thought_tokens=0),
            make_fake_text_response('{"ok":true}', prompt_tokens=50, output_tokens=10, thought_tokens=0),
        ],
        limits=limits,
        settings=Settings(_env_file=None),
        db=db_pool,
        clock=clock.now,
        sleep_fn=clock.sleep,
    )

    # First call uses 70 input tokens.
    client.generate_structured(_TinySchema, "p1", "extract", use_cache=False, estimated_input_tokens=70)

    if action == "refuse":
        with pytest.raises(QuotaExceededError) as exc_info:
            client.generate_structured(_TinySchema, "p2", "extract", use_cache=False, estimated_input_tokens=50)
        assert exc_info.value.reason == "input_tpm_exceeded"
    else:
        res = client.generate_structured(_TinySchema, "p2", "extract", use_cache=False, estimated_input_tokens=50)
        assert res.data.ok is True
        assert len(clock.sleeps) == 1

    # A single request larger than the entire minute TPM cap always refuses immediately.
    with pytest.raises(QuotaExceededError) as too_big:
        client.generate_structured(_TinySchema, "huge", "extract", use_cache=False, estimated_input_tokens=150)
    assert too_big.value.reason == "input_tpm_request_too_large"


def test_concurrent_callers_with_real_db_clock_never_exceed_rpm_budget(
    db_pool: ConnectionPool[Connection[TupleRow]],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    limits = _limits_with(rpm=1, rpd=10, safety_margin=1.0, agent_budget=10, agent_action="refuse")
    model = limits.llm.default_model
    quota = QuotaManager(db_pool, limits.llm)

    def run_trial(trial: int) -> None:
        with db_pool.connection() as conn, conn.transaction():
            conn.execute("TRUNCATE TABLE llm_calls RESTART IDENTITY")

        barrier = threading.Barrier(4)
        outcomes: list[tuple[str, int | None, datetime | None]] = []
        lock = threading.Lock()

        def worker(idx: int) -> None:
            barrier.wait(timeout=5.0)
            try:
                lease = quota.acquire(
                    model=model,
                    purpose="agent",
                    estimated_input_tokens=10,
                    request_id=f"real-clock-t{trial}-w{idx}",
                )
                item: tuple[str, int | None, datetime | None] = ("ok", lease.call_id, lease.created_at)
            except QuotaExceededError as exc:
                assert exc.reason == "rpm_exceeded"
                item = ("refused", None, None)
            with lock:
                outcomes.append(item)

        with ThreadPoolExecutor(max_workers=4) as executor:
            futures = [executor.submit(worker, i) for i in range(4)]
            for fut in futures:
                fut.result(timeout=10.0)

        granted = [item for item in outcomes if item[0] == "ok"]
        refused = [item for item in outcomes if item[0] == "refused"]
        assert len(granted) == 1, f"trial {trial}: expected 1 ok, got {outcomes}"
        assert len(refused) == 3, f"trial {trial}: expected 3 refused, got {outcomes}"

        _, call_id, lease_created_at = granted[0]
        assert call_id is not None
        assert lease_created_at is not None

        with db_pool.connection() as conn:
            row = conn.execute(
                "SELECT status, created_at FROM llm_calls WHERE id = %s",
                (call_id,),
            ).fetchone()
            counts = conn.execute("SELECT status, COUNT(*) FROM llm_calls GROUP BY status").fetchall()

        assert row is not None
        assert row[0] == "reserved"
        assert row[1] == lease_created_at
        assert {status: int(cnt) for status, cnt in counts} == {"reserved": 1, "rate_limited": 3}

    for trial in range(5):
        run_trial(trial)


def test_concurrent_fake_client_with_real_db_clock_never_exceeds_purpose_budget(
    db_pool: ConnectionPool[Connection[TupleRow]],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    limits = _limits_with(
        rpm=20,
        rpd=50,
        safety_margin=1.0,
        extract_budget=1,
        extract_action="refuse",
    )

    def run_trial(trial: int) -> None:
        with db_pool.connection() as conn, conn.transaction():
            conn.execute("TRUNCATE TABLE llm_calls RESTART IDENTITY")

        client = FakeLLMClient(
            [make_fake_text_response('{"ok":true}') for _ in range(4)],
            limits=limits,
            settings=Settings(_env_file=None),
            db=db_pool,
        )
        barrier = threading.Barrier(4)
        outcomes: list[str] = []
        lock = threading.Lock()

        def worker(idx: int) -> None:
            barrier.wait(timeout=5.0)
            try:
                client.generate_structured(_TinySchema, f"extract {idx}", "extract", use_cache=False)
                tag = "ok"
            except QuotaExceededError as exc:
                tag = exc.reason
            with lock:
                outcomes.append(tag)

        with ThreadPoolExecutor(max_workers=4) as executor:
            futures = [executor.submit(worker, i) for i in range(4)]
            for fut in futures:
                fut.result(timeout=10.0)

        assert outcomes.count("ok") == 1, f"trial {trial}: {outcomes}"
        assert outcomes.count("purpose_rpd_exceeded") == 3, f"trial {trial}: {outcomes}"
        assert client.request_count == 1

    for trial in range(3):
        run_trial(trial)
