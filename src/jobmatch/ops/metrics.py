"""Operator metrics (PRD 6.7 P1): one snapshot feeds both /metrics (Prometheus text) and the /status page.

Four groups: ingestion runs per source and status, latency per search stage, the HTTP error rate, and LLM calls
and tokens per purpose against today's budget. Labels come only from fixed sets or operator config (source kind
and board token, stage names written by code, LLM purposes), and every label value must match a short token
pattern; anything else becomes "other". No query text, chat text or profile value is read by these queries.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, get_args

from prometheus_client import CollectorRegistry, generate_latest
from prometheus_client.core import CounterMetricFamily, GaugeMetricFamily
from prometheus_client.registry import Collector
from psycopg import Connection
from psycopg.rows import TupleRow

from jobmatch.config import LLMConfig
from jobmatch.db.sql import get_query
from jobmatch.llm.base import LLMPurpose
from jobmatch.llm.quota import day_window_utc, effective_limits
from jobmatch.ops.request_stats import STATUS_CLASSES, RequestStats

_SAFE_LABEL_RE = re.compile(r"^[A-Za-z0-9_.:\-]{1,64}$")
SEARCH_WINDOW = timedelta(hours=24)
LLM_PURPOSES: tuple[LLMPurpose, ...] = get_args(LLMPurpose)
INGEST_STATUSES: tuple[str, ...] = ("success", "partial", "failed", "running")


def safe_label(value: object) -> str:
    """A label value that is a short token; anything else (free text, long strings) becomes "other"."""
    text = str(value)
    return text if _SAFE_LABEL_RE.match(text) else "other"


@dataclass(frozen=True)
class SourceStatus:
    kind: str
    board_token: str
    enabled: bool
    last_success_at: datetime | None
    last_status: str | None
    runs: dict[str, int]

    @property
    def label(self) -> str:
        return safe_label(f"{self.kind}:{self.board_token}")


@dataclass(frozen=True)
class StageLatency:
    stage: str
    samples: int
    p50_ms: float
    p95_ms: float


@dataclass(frozen=True)
class PurposeUsage:
    purpose: str
    calls_by_status: dict[str, int]
    input_tokens: int
    output_tokens: int
    thought_tokens: int
    budget: int | None

    @property
    def calls(self) -> int:
        return sum(self.calls_by_status.values())

    @property
    def budget_used(self) -> float | None:
        return self.calls / self.budget if self.budget else None


@dataclass(frozen=True)
class OpsSnapshot:
    taken_at: datetime
    sources: list[SourceStatus]
    stages: list[StageLatency]
    requests: dict[str, int]
    requests_since: datetime
    llm: list[PurposeUsage]
    llm_day_start: datetime
    budget_mode: str
    extras: dict[str, Any] = field(default_factory=dict)

    @property
    def error_ratio(self) -> float:
        return RequestStats.error_ratio(self.requests)

    def source_age_seconds(self, source: SourceStatus) -> float | None:
        if source.last_success_at is None:
            return None
        return max(0.0, (self.taken_at - source.last_success_at).total_seconds())


def collect_snapshot(
    conn: Connection[TupleRow], *, now: datetime, llm_config: LLMConfig, request_stats: RequestStats
) -> OpsSnapshot:
    """Read the operator numbers. Every query returns only counts, times and fixed labels."""
    sources = [
        SourceStatus(
            kind=str(r[0]),
            board_token=str(r[1]),
            enabled=bool(r[2]),
            last_success_at=r[3],
            last_status=str(r[4]) if r[4] is not None else None,
            runs=dict(zip(INGEST_STATUSES, (int(r[5]), int(r[6]), int(r[7]), int(r[8])), strict=True)),
        )
        for r in conn.execute(get_query("ops_ingest_sources", "ops.sql")).fetchall()
    ]
    stages = [
        StageLatency(stage=safe_label(r[0]), samples=int(r[1]), p50_ms=float(r[2]), p95_ms=float(r[3]))
        for r in conn.execute(get_query("ops_search_stage_latency", "ops.sql"), {"since": now - SEARCH_WINDOW})
    ]

    day_start, _ = day_window_utc(now, llm_config.rpd_reset_timezone)
    rows = conn.execute(get_query("ops_llm_today", "ops.sql"), {"day_start": day_start}).fetchall()
    llm: list[PurposeUsage] = []
    for purpose in LLM_PURPOSES:
        mine = [r for r in rows if r[0] == purpose]
        budget = (
            effective_limits(llm_config, llm_config.default_model, purpose).purpose_rpd
            if llm_config.purpose_budget(purpose) is not None
            else None
        )
        llm.append(
            PurposeUsage(
                purpose=purpose,
                calls_by_status={safe_label(r[1]): int(r[2]) for r in mine},
                input_tokens=sum(int(r[3]) for r in mine),
                output_tokens=sum(int(r[4]) for r in mine),
                thought_tokens=sum(int(r[5]) for r in mine),
                budget=budget,
            )
        )
    return OpsSnapshot(
        taken_at=now,
        sources=sources,
        stages=stages,
        requests=request_stats.snapshot(),
        requests_since=request_stats.started_at,
        llm=llm,
        llm_day_start=day_start,
        budget_mode=llm_config.budget_mode,
    )


class _SnapshotCollector(Collector):
    def __init__(self, snapshot: OpsSnapshot) -> None:
        self._s = snapshot

    def collect(self) -> Iterator[CounterMetricFamily | GaugeMetricFamily]:
        s = self._s
        runs = CounterMetricFamily(
            "jobmatch_ingest_runs", "Ingestion runs per source and status.", labels=["source", "status"]
        )
        age = GaugeMetricFamily(
            "jobmatch_ingest_last_success_age_seconds",
            "Seconds since the last successful ingestion run per source (absent if never).",
            labels=["source"],
        )
        enabled = GaugeMetricFamily("jobmatch_ingest_source_enabled", "1 if the source is enabled.", labels=["source"])
        for src in s.sources:
            for status in INGEST_STATUSES:
                runs.add_metric([src.label, status], src.runs.get(status, 0))
            enabled.add_metric([src.label], 1.0 if src.enabled else 0.0)
            seconds = s.source_age_seconds(src)
            if seconds is not None:
                age.add_metric([src.label], seconds)
        yield runs
        yield age
        yield enabled

        latency = GaugeMetricFamily(
            "jobmatch_search_stage_latency_ms",
            "Search latency per stage over the last 24 hours, from search_logs.",
            labels=["stage", "quantile"],
        )
        samples = GaugeMetricFamily(
            "jobmatch_search_stage_samples", "Searches in the 24-hour latency window per stage.", labels=["stage"]
        )
        for stage in s.stages:
            latency.add_metric([stage.stage, "0.5"], stage.p50_ms)
            latency.add_metric([stage.stage, "0.95"], stage.p95_ms)
            samples.add_metric([stage.stage], stage.samples)
        yield latency
        yield samples

        requests = CounterMetricFamily(
            "jobmatch_http_requests",
            "HTTP requests by status class since this process started.",
            labels=["status_class"],
        )
        for status_class in STATUS_CLASSES:
            requests.add_metric([status_class], s.requests.get(status_class, 0))
        yield requests
        yield GaugeMetricFamily(
            "jobmatch_http_error_ratio",
            "Share of requests answered 5xx since this process started.",
            value=s.error_ratio,
        )

        calls = GaugeMetricFamily(
            "jobmatch_llm_calls_today", "LLM calls today per purpose and status.", labels=["purpose", "status"]
        )
        tokens = GaugeMetricFamily(
            "jobmatch_llm_tokens_today", "LLM tokens today per purpose and kind.", labels=["purpose", "kind"]
        )
        budget = GaugeMetricFamily(
            "jobmatch_llm_budget_today",
            "Daily request budget per purpose in the active budget mode.",
            labels=["purpose"],
        )
        for usage in s.llm:
            for status, count in usage.calls_by_status.items():
                calls.add_metric([usage.purpose, status], count)
            tokens.add_metric([usage.purpose, "input"], usage.input_tokens)
            tokens.add_metric([usage.purpose, "output"], usage.output_tokens)
            tokens.add_metric([usage.purpose, "thought"], usage.thought_tokens)
            if usage.budget is not None:
                budget.add_metric([usage.purpose], usage.budget)
        yield calls
        yield tokens
        yield budget


def render_prometheus(snapshot: OpsSnapshot) -> bytes:
    """Prometheus text exposition of the snapshot, from a private registry (no process or default metrics)."""
    registry = CollectorRegistry(auto_describe=False)
    registry.register(_SnapshotCollector(snapshot))
    return generate_latest(registry)
