"""Daily UTC cron scheduler, missed-day catch-up, and manual ingest trigger."""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from typing import Literal

from psycopg import Connection
from psycopg.rows import TupleRow
from psycopg_pool import ConnectionPool
from pydantic import BaseModel, ConfigDict, Field

from jobmatch.config import IngestConfig, load_boards, load_limits
from jobmatch.db.sql import get_query
from jobmatch.ingest.adapters.base import BoardConfig
from jobmatch.ingest.dedup import DedupRunSummary, dedup_all
from jobmatch.ingest.expire import expire_old_postings
from jobmatch.ingest.http import PoliteHttpClient
from jobmatch.ingest.maintenance import delete_expired_posting_embeddings, refresh_lexeme_df
from jobmatch.ingest.registry import AdapterRegistry
from jobmatch.ingest.runs import BoardRunReport, run_boards_ingest
from jobmatch.logging import log_event
from jobmatch.privacy.accounts import purge_inactive_accounts
from jobmatch.queue.jobs import Clock, enqueue_job, ensure_utc, utc_now

INGEST_ADVISORY_LOCK_KEY = 74691001
_MAX_CRON_SEARCH_DAYS = 1461  # Covers leap-year schedules such as Feb 29.


def _parse_cron_field(expr: str, *, min_value: int, max_value: int, field_name: str) -> frozenset[int]:
    cleaned = expr.strip()
    if not cleaned:
        raise ValueError(f"Empty cron field for {field_name}")

    values: set[int] = set()
    for part in cleaned.split(","):
        token = part.strip()
        if not token:
            raise ValueError(f"Empty list item in cron {field_name}: {expr!r}")

        if "/" in token:
            range_part, step_part = token.split("/", 1)
            if not step_part.isdigit():
                raise ValueError(f"Invalid cron step in {field_name}: {token!r}")
            step = int(step_part)
            if step <= 0:
                raise ValueError(f"Cron step must be > 0 in {field_name}: {token!r}")
        else:
            range_part = token
            step = 1

        if range_part == "*":
            start, end = min_value, max_value
        elif "-" in range_part:
            lo_str, hi_str = range_part.split("-", 1)
            if not (lo_str.isdigit() and hi_str.isdigit()):
                raise ValueError(f"Invalid cron range in {field_name}: {token!r}")
            start, end = int(lo_str), int(hi_str)
            if start > end or start < min_value or end > max_value:
                raise ValueError(f"Cron range out of bounds in {field_name}: {token!r}")
        else:
            if not range_part.isdigit():
                raise ValueError(f"Invalid cron value in {field_name}: {token!r}")
            start = int(range_part)
            if start < min_value or start > max_value:
                raise ValueError(f"Cron value out of bounds in {field_name}: {token!r}")
            end = max_value if "/" in token else start

        values.update(range(start, end + 1, step))

    if not values:
        raise ValueError(f"Cron field {field_name} produced no valid values: {expr!r}")
    return frozenset(values)


class CronSchedule:
    """Standard 5-field UTC cron schedule (minute hour day-of-month month day-of-week)."""

    def __init__(self, expression: str) -> None:
        parts = expression.split()
        if len(parts) != 5:
            raise ValueError(f"Expected 5-field cron expression, got {expression!r}")
        min_raw, hour_raw, dom_raw, month_raw, dow_raw = parts

        self.expression = " ".join(parts)
        self.minutes = tuple(sorted(_parse_cron_field(min_raw, min_value=0, max_value=59, field_name="minute")))
        self.hours = tuple(sorted(_parse_cron_field(hour_raw, min_value=0, max_value=23, field_name="hour")))
        self.doms = _parse_cron_field(dom_raw, min_value=1, max_value=31, field_name="day_of_month")
        self.months = _parse_cron_field(month_raw, min_value=1, max_value=12, field_name="month")
        raw_dows = _parse_cron_field(dow_raw, min_value=0, max_value=7, field_name="day_of_week")
        # Vixie cron allows both 0 and 7 for Sunday.
        self.dows = frozenset(0 if value == 7 else value for value in raw_dows)
        self._dom_wildcard = dom_raw.strip() == "*"
        self._dow_wildcard = dow_raw.strip() == "*"

    def matches_date(self, day: date) -> bool:
        """Return True if the calendar date matches month, day-of-month, and day-of-week."""
        if day.month not in self.months:
            return False
        dom_match = day.day in self.doms
        cron_dow = (day.weekday() + 1) % 7
        dow_match = cron_dow in self.dows
        if self._dom_wildcard and self._dow_wildcard:
            return True
        if self._dom_wildcard:
            return dow_match
        if self._dow_wildcard:
            return dom_match
        return dom_match or dow_match

    def matches(self, dt: datetime) -> bool:
        """Return True if the UTC minute containing `dt` matches this cron schedule."""
        utc_dt = ensure_utc(dt)
        return self.matches_date(utc_dt.date()) and utc_dt.hour in self.hours and utc_dt.minute in self.minutes

    def latest_occurrence_at_or_before(self, dt: datetime) -> datetime:
        """Return the latest scheduled UTC timestamp (at minute precision) <= `dt`."""
        utc_dt = ensure_utc(dt).replace(second=0, microsecond=0)
        start_day = utc_dt.date()

        for offset in range(_MAX_CRON_SEARCH_DAYS + 1):
            candidate_day = start_day - timedelta(days=offset)
            if not self.matches_date(candidate_day):
                continue
            for hour in reversed(self.hours):
                for minute in reversed(self.minutes):
                    candidate = datetime.combine(candidate_day, time(hour=hour, minute=minute), tzinfo=UTC)
                    if candidate <= utc_dt:
                        return candidate

        raise ValueError(f"No cron occurrence found within {_MAX_CRON_SEARCH_DAYS} days before {utc_dt.isoformat()}")

    def next_occurrence_after(self, dt: datetime) -> datetime:
        """Return the earliest scheduled UTC timestamp strictly after `dt`."""
        start_dt = ensure_utc(dt).replace(second=0, microsecond=0) + timedelta(minutes=1)
        start_day = start_dt.date()

        for offset in range(_MAX_CRON_SEARCH_DAYS + 1):
            candidate_day = start_day + timedelta(days=offset)
            if not self.matches_date(candidate_day):
                continue
            for hour in self.hours:
                for minute in self.minutes:
                    candidate = datetime.combine(candidate_day, time(hour=hour, minute=minute), tzinfo=UTC)
                    if candidate >= start_dt:
                        return candidate

        raise ValueError(f"No cron occurrence found within {_MAX_CRON_SEARCH_DAYS} days after {start_dt.isoformat()}")


class IngestTriggerResult(BaseModel):
    """Outcome summary of one manual or scheduled ingestion trigger."""

    model_config = ConfigDict(extra="forbid")

    triggered_at: datetime
    status: Literal["completed", "skipped_locked", "skipped_not_due", "failed"]
    boards_attempted: int = Field(ge=0)
    boards_succeeded: int = Field(ge=0)
    boards_partial: int = Field(ge=0)
    boards_failed: int = Field(ge=0)
    inserted_total: int = Field(ge=0)
    changed_total: int = Field(ge=0)
    expired_total: int = Field(ge=0)
    jobs_enqueued_total: int = Field(default=0, ge=0)
    dedup_summary: DedupRunSummary | None = None
    lexeme_df_count: int = Field(default=0, ge=0)
    expired_embeddings_deleted: int = Field(default=0, ge=0)
    inactive_accounts_purged: int = Field(default=0, ge=0)
    reports: list[BoardRunReport] = Field(default_factory=list)


def get_last_successful_ingest_at(conn: Connection[TupleRow]) -> datetime | None:
    """Return the latest started_at timestamp across successful source_runs rows, or None."""
    row = conn.execute(get_query("get_last_successful_source_run", "queue.sql")).fetchone()
    if row is None or row[0] is None:
        return None
    ts = row[0]
    if not isinstance(ts, datetime):
        raise TypeError(f"Expected datetime from source_runs.started_at, got {type(ts).__name__}")
    return ensure_utc(ts)


def get_last_ingest_attempt_at(conn: Connection[TupleRow]) -> datetime | None:
    """Return the latest started_at timestamp across all source_runs rows, or None."""
    row = conn.execute(get_query("get_last_source_run_attempt", "queue.sql")).fetchone()
    if row is None or row[0] is None:
        return None
    ts = row[0]
    if not isinstance(ts, datetime):
        raise TypeError(f"Expected datetime from source_runs.started_at, got {type(ts).__name__}")
    return ensure_utc(ts)


def trigger_ingest(
    pool: ConnectionPool[Connection[TupleRow]],
    *,
    boards: Sequence[BoardConfig] | None = None,
    boards_path: Path | None = None,
    client: PoliteHttpClient | None = None,
    registry: AdapterRegistry | None = None,
    ingest_config: IngestConfig | None = None,
    clock: Clock | None = None,
    only_if: Callable[[Connection[TupleRow]], bool] | None = None,
) -> IngestTriggerResult:
    """Run one full enabled-board ingestion pass under a Postgres advisory lock.

    `only_if` is checked while the lock is held (the scheduler passes its `is_due`), so two schedulers
    that both saw the day as due before taking the lock cannot both run it.
    """
    if pool.max_size < 2:
        raise ValueError("trigger_ingest requires a connection pool with max_size >= 2")

    resolved_boards = list(boards) if boards is not None else load_boards(boards_path)
    active_ingest_config = load_limits().ingest if ingest_config is None else ingest_config
    effective_clock = utc_now if clock is None else clock
    triggered_at = ensure_utc(effective_clock())

    with pool.connection() as lock_conn:
        prev_autocommit = lock_conn.autocommit
        lock_conn.autocommit = True
        acquired = False
        try:
            lock_row = lock_conn.execute(
                get_query("try_advisory_lock", "queue.sql"),
                {"key": INGEST_ADVISORY_LOCK_KEY},
            ).fetchone()
            acquired = bool(lock_row and lock_row[0])
            skip_status: Literal["skipped_locked", "skipped_not_due"] | None = None
            if not acquired:
                skip_status = "skipped_locked"
            elif only_if is not None and not only_if(lock_conn):
                skip_status = "skipped_not_due"
            if skip_status is not None:
                log_event(f"ingest.trigger.{skip_status}", triggered_at=triggered_at.isoformat())
                return IngestTriggerResult(
                    triggered_at=triggered_at,
                    status=skip_status,
                    boards_attempted=0,
                    boards_succeeded=0,
                    boards_partial=0,
                    boards_failed=0,
                    inserted_total=0,
                    changed_total=0,
                    expired_total=0,
                    reports=[],
                )

            if client is not None:
                reports = run_boards_ingest(
                    pool,
                    resolved_boards,
                    client=client,
                    registry=registry,
                    ingest_config=active_ingest_config,
                    clock=clock,
                )
            else:
                with PoliteHttpClient(active_ingest_config) as managed_client:
                    reports = run_boards_ingest(
                        pool,
                        resolved_boards,
                        client=managed_client,
                        registry=registry,
                        ingest_config=active_ingest_config,
                        clock=clock,
                    )
        finally:
            if acquired:
                try:
                    lock_conn.execute(
                        get_query("advisory_unlock", "queue.sql"),
                        {"key": INGEST_ADVISORY_LOCK_KEY},
                    )
                except Exception as exc:
                    log_event(
                        "ingest.trigger.unlock_failed",
                        level=logging.WARNING,
                        error_type=type(exc).__name__,
                    )
            lock_conn.autocommit = prev_autocommit

    attempted = len(reports)
    succeeded = sum(1 for report in reports if report.run.status == "success")
    partial = sum(1 for report in reports if report.run.status == "partial")
    failed = sum(1 for report in reports if report.run.status == "failed")
    inserted_total = sum(report.run.inserted for report in reports)
    changed_total = sum(report.run.changed for report in reports)
    expired_total = sum(report.run.expired for report in reports)
    jobs_enqueued_total = sum(report.jobs_enqueued for report in reports)
    reactivated_total = sum(report.reactivated for report in reports)

    with pool.connection() as conn, conn.transaction():
        # Before dedup, so a recent duplicate of a posting that just became too old is promoted.
        expired_total += expire_old_postings(conn, ingest_config=active_ingest_config, now=triggered_at)
        dedup_summary = dedup_all(conn)
        # Reactivated postings may come back without an embedding; dedup must see them once re-embedded.
        if inserted_total > 0 or changed_total > 0 or expired_total > 0 or reactivated_total > 0:
            dedup_job_id = enqueue_job(
                conn,
                kind="dedup",
                dedupe_key="dedup:ingest:all",
                payload={},
                run_after=clock() if clock is not None else None,
            )
            if dedup_job_id is not None:
                jobs_enqueued_total += 1
        lexeme_df_count = refresh_lexeme_df(conn)
        expired_embeddings_deleted = delete_expired_posting_embeddings(
            conn,
            older_than_days=active_ingest_config.expired_embedding_retention_days,
            now=clock() if clock is not None else None,
        )
        # docs/PRIVACY.md: accounts are deleted after `accounts.inactive_purge_days` without activity.
        inactive_accounts_purged = purge_inactive_accounts(conn, now=effective_clock())

    status: Literal["completed", "failed"] = (
        "failed" if attempted > 0 and succeeded == 0 and partial == 0 else "completed"
    )

    return IngestTriggerResult(
        triggered_at=triggered_at,
        status=status,
        boards_attempted=attempted,
        boards_succeeded=succeeded,
        boards_partial=partial,
        boards_failed=failed,
        inserted_total=inserted_total,
        changed_total=changed_total,
        expired_total=expired_total,
        jobs_enqueued_total=jobs_enqueued_total,
        dedup_summary=dedup_summary,
        lexeme_df_count=lexeme_df_count,
        expired_embeddings_deleted=expired_embeddings_deleted,
        inactive_accounts_purged=inactive_accounts_purged,
        reports=reports,
    )


def _run_result_succeeded(result: object) -> bool:
    if isinstance(result, IngestTriggerResult):
        return result.status == "completed" and (result.boards_attempted == 0 or result.boards_succeeded > 0)
    if isinstance(result, Sequence) and not isinstance(result, (str, bytes)):
        reports = [item for item in result if isinstance(item, BoardRunReport)]
        if reports:
            return any(report.run.status == "success" for report in reports)
    if isinstance(result, bool):
        return result
    return True


class DailyScheduler:
    """Daily UTC ingest scheduler with catch-up on missed days and same-day dedup."""

    def __init__(
        self,
        cron_expr: str | None = None,
        *,
        clock: Clock = utc_now,
        started_at: datetime | None = None,
    ) -> None:
        resolved_cron = load_limits().ingest.daily_cron_utc if cron_expr is None else cron_expr
        self._cron = CronSchedule(resolved_cron)
        self._clock = clock
        start_time = clock() if started_at is None else started_at
        self._started_at_minute = ensure_utc(start_time).replace(second=0, microsecond=0)
        self._last_run_date: date | None = None
        self._last_attempt_date: date | None = None

    @property
    def cron(self) -> CronSchedule:
        """Return the parsed UTC cron schedule."""
        return self._cron

    def is_due(
        self,
        conn: Connection[TupleRow] | None = None,
        *,
        now: datetime | None = None,
        last_success_at: datetime | None = None,
        last_attempt_at: datetime | None = None,
    ) -> bool:
        """Return True if an ingestion run should execute now (scheduled or catch-up)."""
        current = ensure_utc(self._clock() if now is None else now)
        today = current.date()

        db_last_success_at: datetime | None = None
        if last_success_at is not None:
            db_last_success_at = ensure_utc(last_success_at)
        elif conn is not None:
            db_last_success_at = get_last_successful_ingest_at(conn)

        db_last_attempt_at: datetime | None = None
        if last_attempt_at is not None:
            db_last_attempt_at = ensure_utc(last_attempt_at)
        elif conn is not None:
            db_last_attempt_at = get_last_ingest_attempt_at(conn)

        attempt_dates = [
            d
            for d in (
                db_last_attempt_at.date() if db_last_attempt_at is not None else None,
                db_last_success_at.date() if db_last_success_at is not None else None,
                self._last_attempt_date,
                self._last_run_date,
            )
            if d is not None
        ]
        effective_last_attempt_date = max(attempt_dates) if attempt_dates else None

        # Never run more than once for the same UTC calendar day (including failed or partial attempts).
        if effective_last_attempt_date is not None and effective_last_attempt_date >= today:
            return False

        latest_slot = self._cron.latest_occurrence_at_or_before(current)
        if effective_last_attempt_date is not None:
            # A slot attempted on its own day (even if it failed or was partial) is not a missed day;
            # only a slot whose day passed with no attempt at all is caught up at once. Otherwise one
            # bad board would drag every later run from the configured time to just after midnight.
            return effective_last_attempt_date < latest_slot.date()

        # With no prior attempt in source_runs, wait for the first scheduled slot >= start time.
        return latest_slot >= self._started_at_minute

    def record_attempt(self, *, at: datetime | None = None) -> None:
        """Record that an ingestion run was attempted on the UTC date of `at` (defaults to clock())."""
        when = ensure_utc(self._clock() if at is None else at)
        attempt_day = when.date()
        if self._last_attempt_date is None or attempt_day > self._last_attempt_date:
            self._last_attempt_date = attempt_day

    def record_success(self, *, at: datetime | None = None) -> None:
        """Record that a run succeeded on the UTC date of `at` (defaults to clock())."""
        when = ensure_utc(self._clock() if at is None else at)
        success_day = when.date()
        if self._last_run_date is None or success_day > self._last_run_date:
            self._last_run_date = success_day
        self.record_attempt(at=when)

    def run_if_due(
        self,
        pool: ConnectionPool[Connection[TupleRow]],
        run_fn: Callable[[], object],
    ) -> bool:
        """Check `source_runs` + clock and run `run_fn` if due; returns True when invoked."""
        now = ensure_utc(self._clock())
        with pool.connection() as conn:
            due = self.is_due(conn, now=now)
        if not due:
            return False

        log_event("scheduler.ingest.triggered", triggered_at=now.isoformat(), cron=self._cron.expression)
        succeeded = False
        skipped_locked = False
        try:
            result = run_fn()
            skipped_locked = isinstance(result, IngestTriggerResult) and result.status in (
                "skipped_locked",
                "skipped_not_due",
            )
            succeeded = _run_result_succeeded(result)
        finally:
            if not skipped_locked:
                self.record_attempt(at=now)

        if succeeded:
            self.record_success(at=now)
            log_event("scheduler.ingest.completed", triggered_at=now.isoformat())
        elif skipped_locked:
            log_event("scheduler.ingest.skipped_locked", triggered_at=now.isoformat())
        else:
            log_event("scheduler.ingest.did_not_succeed", level=logging.WARNING, triggered_at=now.isoformat())
        return True
