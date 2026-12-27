"""Queue consumer worker loop with handler registry, daily scheduler, and graceful SIGTERM shutdown."""

from __future__ import annotations

import logging
import os
import signal
import socket
import threading
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime
from types import FrameType
from uuid import uuid4

from psycopg import Connection
from psycopg.rows import TupleRow
from psycopg_pool import ConnectionPool

from jobmatch.config import QueueConfig, load_config, load_limits
from jobmatch.db.pool import create_pool
from jobmatch.embed.handler import make_embed_handler
from jobmatch.extraction.batching import make_extract_batch_handler
from jobmatch.extraction.merge import make_extract_handler
from jobmatch.ingest.dedup import make_dedup_handler
from jobmatch.llm.base import LLMClient
from jobmatch.llm.gemini import build_llm_client
from jobmatch.logging import configure_logging, log_event, request_id_context
from jobmatch.queue.jobs import (
    ClaimedJob,
    Clock,
    FailureOutcome,
    claim_jobs,
    complete_job,
    fail_job,
    has_job_lock,
    release_job,
    release_worker_jobs,
    utc_now,
)
from jobmatch.queue.schedule import DailyScheduler, trigger_ingest

DEFAULT_JOB_KINDS: tuple[str, ...] = ("extract", "embed", "dedup")
JobHandler = Callable[[Connection[TupleRow], ClaimedJob], None]
BatchJobHandler = Callable[
    [ConnectionPool[Connection[TupleRow]], Sequence[ClaimedJob], str, Clock | None],
    int,
]
_SignalHandler = Callable[[int, FrameType | None], object] | int | None


class UnknownJobKindError(KeyError):
    """Raised when no handler is registered for a requested job kind."""


class _JobLockLostError(RuntimeError):
    """Raised inside a job transaction when lock ownership is lost, forcing rollback."""

    def __init__(self, job_id: int, phase: str) -> None:
        super().__init__(f"Lock lost for job {job_id} ({phase})")
        self.job_id = job_id
        self.phase = phase


class HandlerRegistry:
    """Registry mapping queue job kinds to handler callables."""

    def __init__(self) -> None:
        self._handlers: dict[str, JobHandler] = {}
        self._batch_handlers: dict[str, BatchJobHandler] = {}

    def register(self, kind: str, handler: JobHandler, *, replace: bool = False) -> None:
        """Register a handler for a normalized job kind."""
        normalized = kind.strip().lower()
        if not normalized:
            raise ValueError("Job kind must not be empty")
        if normalized in self._handlers and not replace:
            raise ValueError(f"Handler for job kind '{normalized}' is already registered")
        self._handlers[normalized] = handler
        if replace:
            self._batch_handlers.pop(normalized, None)

    def register_batch(self, kind: str, handler: BatchJobHandler, *, replace: bool = False) -> None:
        """Register a batch handler for a normalized job kind."""
        normalized = kind.strip().lower()
        if not normalized:
            raise ValueError("Job kind must not be empty")
        if normalized in self._batch_handlers and not replace:
            raise ValueError(f"Batch handler for job kind '{normalized}' is already registered")
        self._batch_handlers[normalized] = handler

    def get(self, kind: str) -> JobHandler:
        """Return the handler for `kind`, or raise UnknownJobKindError."""
        normalized = kind.strip().lower()
        if normalized not in self._handlers:
            raise UnknownJobKindError(f"No handler registered for job kind '{normalized}'")
        return self._handlers[normalized]

    def get_batch(self, kind: str) -> BatchJobHandler | None:
        """Return the batch handler for `kind`, if one is registered."""
        return self._batch_handlers.get(kind.strip().lower())

    def kinds(self) -> tuple[str, ...]:
        """Return registered job kinds in sorted order."""
        return tuple(sorted(set(self._handlers) | set(self._batch_handlers)))

    def __contains__(self, kind: str) -> bool:
        normalized = kind.strip().lower()
        return normalized in self._handlers or normalized in self._batch_handlers

    def copy(self) -> HandlerRegistry:
        """Return a shallow copy of this handler registry."""
        cloned = HandlerRegistry()
        for kind, handler in self._handlers.items():
            cloned.register(kind, handler)
        for kind, batch_handler in self._batch_handlers.items():
            cloned.register_batch(kind, batch_handler)
        return cloned


def create_default_handler_registry(
    *,
    llm_client: LLMClient | None = None,
    pool: ConnectionPool[Connection[TupleRow]] | None = None,
) -> HandlerRegistry:
    """Create a HandlerRegistry with extract (batched when LLM is available), embed, and dedup handlers."""
    registry = HandlerRegistry()
    active_llm = llm_client
    # With every field switched off the site ignores LLM output, so do not spend chat's daily quota on it.
    if active_llm is None and load_limits().extraction.llm_fields_enabled.any_enabled():
        active_llm = build_llm_client(db=pool)
    registry.register("extract", make_extract_handler())
    registry.register_batch("extract", make_extract_batch_handler(llm_client=active_llm))
    registry.register("embed", make_embed_handler())
    registry.register("dedup", make_dedup_handler())
    return registry


def _default_worker_id() -> str:
    return f"{socket.gethostname()}-{os.getpid()}-{uuid4().hex[:8]}"


def _order_job_kinds(registered: Sequence[str]) -> tuple[str, ...]:
    """Order job kinds by DEFAULT_JOB_KINDS priority, followed by sorted extra kinds."""
    registered_set = set(registered)
    ordered = [kind for kind in DEFAULT_JOB_KINDS if kind in registered_set]
    extras = sorted(kind for kind in registered_set if kind not in DEFAULT_JOB_KINDS)
    return tuple([*ordered, *extras])


class Worker:
    """Queue consumer and optional daily scheduler loop with graceful shutdown."""

    def __init__(
        self,
        pool: ConnectionPool[Connection[TupleRow]],
        *,
        registry: HandlerRegistry | None = None,
        worker_id: str | None = None,
        kinds: Sequence[str] | None = None,
        queue_config: QueueConfig | None = None,
        max_attempts_by_kind: Mapping[str, int] | None = None,
        clock: Clock | None = None,
        scheduler: DailyScheduler | None = None,
        ingest_runner: Callable[[], object] | None = None,
        sleep_fn: Callable[[float], None] | None = None,
    ) -> None:
        limits = load_limits()
        self._pool = pool
        self._registry = create_default_handler_registry(pool=pool) if registry is None else registry
        self._worker_id = _default_worker_id() if worker_id is None else worker_id.strip()
        if not self._worker_id:
            raise ValueError("worker_id must not be empty")

        self._kinds = (
            _order_job_kinds(self._registry.kinds()) if kinds is None else tuple(k.strip().lower() for k in kinds)
        )
        self._queue_config = limits.queue if queue_config is None else queue_config
        self._max_attempts_by_kind: dict[str, int] = {
            "extract": limits.extraction.max_attempts,
        }
        if max_attempts_by_kind is not None:
            for k, v in max_attempts_by_kind.items():
                if v <= 0:
                    raise ValueError(f"max_attempts for '{k}' must be > 0")
                self._max_attempts_by_kind[k.strip().lower()] = v

        self._injected_clock = clock
        self._clock: Clock = utc_now if clock is None else clock
        self._scheduler = scheduler
        self._ingest_runner = ingest_runner
        self._stop_event = threading.Event()
        self._sleep = self._default_wait if sleep_fn is None else sleep_fn
        # Jobs whose failure could not be recorded; left locked for the lock-timeout reclaim.
        self._held_job_ids: set[int] = set()

    def _default_wait(self, seconds: float) -> None:
        self._stop_event.wait(timeout=seconds)

    def _sql_now(self) -> datetime | None:
        if self._injected_clock is None:
            return None
        return self._injected_clock()

    def _max_attempts_for(self, kind: str) -> int:
        return self._max_attempts_by_kind.get(kind.strip().lower(), self._queue_config.max_attempts)

    @property
    def worker_id(self) -> str:
        """Unique identifier used in jobs.locked_by."""
        return self._worker_id

    @property
    def kinds(self) -> tuple[str, ...]:
        """Ordered job kinds claimed on each `run_once` cycle."""
        return self._kinds

    @property
    def stop_event(self) -> threading.Event:
        """Event set when shutdown has been requested."""
        return self._stop_event

    @property
    def stop_requested(self) -> bool:
        """Return True if shutdown has been requested."""
        return self._stop_event.is_set()

    def request_stop(self) -> None:
        """Signal the worker loop to finish the active job, release remaining claims, and exit."""
        self._stop_event.set()

    def _release_remaining(self, job_ids: Sequence[int]) -> None:
        for job_id in job_ids:
            try:
                with self._pool.connection() as conn, conn.transaction():
                    released = release_job(conn, job_id, worker=self._worker_id)
                if released:
                    log_event("worker.job.released", job_id=job_id, worker_id=self._worker_id)
            except Exception as exc:
                log_event(
                    "worker.job.release_failed",
                    level=logging.ERROR,
                    job_id=job_id,
                    worker_id=self._worker_id,
                    error_type=type(exc).__name__,
                )

    def _release_owned_jobs(self) -> list[int]:
        try:
            with self._pool.connection() as conn, conn.transaction():
                released_ids = release_worker_jobs(conn, worker=self._worker_id, exclude_ids=self._held_job_ids)
        except Exception as exc:
            log_event(
                "worker.shutdown.release_failed",
                level=logging.ERROR,
                worker_id=self._worker_id,
                error_type=type(exc).__name__,
            )
            return []
        if released_ids:
            log_event(
                "worker.shutdown.released_jobs",
                worker_id=self._worker_id,
                released_count=len(released_ids),
            )
        return released_ids

    def run_once(self) -> int:
        """Claim and process up to one batch per registered kind; return total jobs handled."""
        processed = 0
        for kind in self._kinds:
            if self._stop_event.is_set():
                break

            with self._pool.connection() as conn, conn.transaction():
                claimed = claim_jobs(
                    conn,
                    kind=kind,
                    worker=self._worker_id,
                    limit=self._queue_config.batch_size,
                    now=self._sql_now(),
                    lock_timeout_seconds=self._queue_config.lock_timeout_seconds,
                    max_attempts=self._max_attempts_for(kind),
                )

            if not claimed:
                continue

            remaining_ids = [job.id for job in claimed]
            batch_handler = self._registry.get_batch(kind)
            if batch_handler is not None:
                try:
                    with request_id_context():
                        processed += batch_handler(self._pool, claimed, self._worker_id, self._injected_clock)
                except Exception:
                    self._release_remaining(remaining_ids)
                    raise
                continue

            try:
                for job in claimed:
                    if self._stop_event.is_set():
                        break
                    with request_id_context():
                        if self._execute_one(job):
                            processed += 1
                    remaining_ids.remove(job.id)
            finally:
                if remaining_ids:
                    self._release_remaining(remaining_ids)

        return processed

    def _execute_one(self, job: ClaimedJob) -> bool:
        try:
            handler = self._registry.get(job.kind)
            with self._pool.connection() as conn, conn.transaction():
                if not has_job_lock(conn, job.id, worker=self._worker_id):
                    raise _JobLockLostError(job.id, "before_handler")
                handler(conn, job)
                if not complete_job(conn, job.id, worker=self._worker_id):
                    raise _JobLockLostError(job.id, "on_complete")
            log_event(
                "worker.job.completed",
                job_id=job.id,
                kind=job.kind,
                attempts=job.attempts,
                worker_id=self._worker_id,
                lock_retained=True,
            )
            return True
        except _JobLockLostError as exc:
            log_event(
                "worker.job.lock_lost",
                level=logging.WARNING,
                job_id=job.id,
                kind=job.kind,
                attempts=job.attempts,
                worker_id=self._worker_id,
                phase=exc.phase,
            )
            return False
        except Exception as exc:
            outcome = self._record_failure(job, exc)
            log_event(
                "worker.job.failed",
                level=logging.ERROR if outcome is not None and outcome.dead_lettered else logging.WARNING,
                job_id=job.id,
                kind=job.kind,
                attempts=job.attempts,
                worker_id=self._worker_id,
                error_type=type(exc).__name__,
                dead_lettered=outcome.dead_lettered if outcome is not None else None,
                delay_seconds=outcome.delay_seconds if outcome is not None else None,
            )
            return True

    def _fail_job(self, job: ClaimedJob, error: BaseException | str) -> FailureOutcome | None:
        with self._pool.connection() as conn, conn.transaction():
            return fail_job(
                conn,
                job.id,
                error=error,
                worker=self._worker_id,
                max_attempts=self._max_attempts_for(job.kind),
                base_backoff_seconds=self._queue_config.base_backoff_seconds,
                max_backoff_seconds=self._queue_config.max_backoff_seconds,
                now=self._sql_now(),
            )

    def _record_failure(self, job: ClaimedJob, exc: Exception) -> FailureOutcome | None:
        """Record a handler failure; never hand the attempt back if recording itself fails.

        If the failure cannot be written even with a fixed error text, the job stays locked and is
        excluded from the shutdown release, so the lock-timeout reclaim counts the attempt and a
        poison job still reaches max_attempts instead of being retried for free.
        """
        try:
            return self._fail_job(job, exc)
        except Exception as record_exc:
            log_event(
                "worker.job.fail_record_failed",
                level=logging.ERROR,
                job_id=job.id,
                kind=job.kind,
                worker_id=self._worker_id,
                error_type=type(record_exc).__name__,
                fallback=False,
            )
        try:
            return self._fail_job(job, f"{type(exc).__name__}: error text could not be stored")
        except Exception as record_exc:
            self._held_job_ids.add(job.id)
            log_event(
                "worker.job.fail_record_failed",
                level=logging.ERROR,
                job_id=job.id,
                kind=job.kind,
                worker_id=self._worker_id,
                error_type=type(record_exc).__name__,
                fallback=True,
            )
            return None

    def run(self, *, max_cycles: int | None = None, install_signals: bool = True) -> None:
        """Run the scheduler and queue consumer loop until stop is requested or max_cycles completes."""
        if max_cycles is not None and max_cycles <= 0:
            raise ValueError("max_cycles must be > 0 when provided")

        prev_sigterm: _SignalHandler = None
        prev_sigint: _SignalHandler = None
        signals_installed = False

        if install_signals and threading.current_thread() is threading.main_thread():

            def _handle_signal(signum: int, frame: FrameType | None) -> None:
                del signum, frame
                self.request_stop()

            prev_sigterm = signal.getsignal(signal.SIGTERM)
            prev_sigint = signal.getsignal(signal.SIGINT)
            signal.signal(signal.SIGTERM, _handle_signal)
            signal.signal(signal.SIGINT, _handle_signal)
            signals_installed = True

        log_event("worker.started", worker_id=self._worker_id, kinds=",".join(self._kinds))
        cycles = 0
        try:
            while not self._stop_event.is_set():
                if self._scheduler is not None and self._ingest_runner is not None:
                    try:
                        with request_id_context():
                            self._scheduler.run_if_due(self._pool, self._ingest_runner)
                    except Exception as exc:
                        log_event(
                            "worker.scheduler.failed",
                            level=logging.ERROR,
                            worker_id=self._worker_id,
                            error_type=type(exc).__name__,
                        )

                if self._stop_event.is_set():
                    break

                processed = self.run_once()
                cycles += 1
                if max_cycles is not None and cycles >= max_cycles:
                    break
                if self._stop_event.is_set():
                    break
                if processed == 0 and self._queue_config.poll_interval_seconds > 0:
                    self._sleep(self._queue_config.poll_interval_seconds)
        finally:
            self._release_owned_jobs()
            if signals_installed:
                signal.signal(signal.SIGTERM, prev_sigterm)
                signal.signal(signal.SIGINT, prev_sigint)
            log_event("worker.stopped", worker_id=self._worker_id, cycles=cycles)


def main() -> None:
    """Entrypoint for running the worker process (`python -m jobmatch.worker`)."""
    cfg = load_config()
    configure_logging(cfg.settings.log_level)
    pool = create_pool(cfg.settings.database_url)
    try:
        scheduler = DailyScheduler(cfg.limits.ingest.daily_cron_utc)
        worker = Worker(
            pool,
            registry=create_default_handler_registry(pool=pool),
            queue_config=cfg.limits.queue,
            scheduler=scheduler,
            ingest_runner=lambda: trigger_ingest(pool, ingest_config=cfg.limits.ingest, only_if=scheduler.is_due),
        )
        worker.run()
    finally:
        pool.close(timeout=2.0)


if __name__ == "__main__":
    main()
