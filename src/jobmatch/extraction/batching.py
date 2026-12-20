"""Batched LLM extraction with per-item validation, single-item retry, half-splitting, caching, and queue handling."""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from datetime import timedelta
from typing import Literal

from psycopg import Connection
from psycopg.rows import TupleRow
from psycopg_pool import ConnectionPool
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from jobmatch.config import FxConfig, LimitsConfig, load_fx, load_limits
from jobmatch.extraction.llm import (
    LLM_EXTRACTION_SYSTEM_INSTRUCTION,
    PROMPT_VERSION,
    LlmBatchEnvelope,
    LlmBatchItem,
    LlmPostingExtraction,
    build_batch_extraction_prompt,
    verify_and_convert_extraction,
)
from jobmatch.extraction.merge import (
    RULES_EXTRACTOR_NAME,
    apply_merged_fields,
    load_posting_for_extraction,
    merge_fields,
    save_posting_extraction,
    source_fields_from_posting,
)
from jobmatch.extraction.rules import extract_rules_from_posting
from jobmatch.llm.base import (
    LLMClient,
    LLMInvalidResponseError,
    LLMProviderError,
    LLMUnavailableError,
    ManagedLLMClient,
    PrivateDataRefusedError,
    QuotaExceededError,
)
from jobmatch.llm.cache import LlmCache
from jobmatch.logging import log_event
from jobmatch.models.extraction import ExtractedFields
from jobmatch.models.posting import NormalizedPosting
from jobmatch.queue.jobs import (
    ClaimedJob,
    Clock,
    complete_job,
    defer_job,
    ensure_utc,
    fail_job,
    has_job_lock,
    utc_now,
)

ItemStatus = Literal["ok", "cached", "failed", "quota_exceeded", "unavailable", "private_refused"]


class LlmBatchInput(BaseModel):
    """One posting submitted for batched LLM extraction, keyed by `item_id`."""

    model_config = ConfigDict(extra="forbid")

    item_id: str = Field(min_length=1)
    posting: NormalizedPosting
    posting_id: int | None = Field(default=None, gt=0)


class LlmItemOutcome(BaseModel):
    """Outcome for one item in an LLM extraction batch."""

    model_config = ConfigDict(extra="forbid")

    item_id: str
    posting_id: int | None = None
    status: ItemStatus
    raw_extraction: LlmPostingExtraction | None = None
    fields: ExtractedFields | None = None
    attempts: int = Field(default=0, ge=0)
    error: str | None = None
    retry_after_seconds: float | None = None
    quota_reason: str | None = None


class LlmBatchSummary(BaseModel):
    """Summary returned by `extract_batch_with_llm`."""

    model_config = ConfigDict(extra="forbid")

    model: str
    prompt_version: str
    extractor_name: str
    outcomes: dict[str, LlmItemOutcome]
    requests_made: int = Field(default=0, ge=0)
    cache_hits: int = Field(default=0, ge=0)
    quota_exceeded: bool = False
    retry_after_seconds: float | None = None


def _resolve_limits(client: LLMClient, limits: LimitsConfig | None) -> LimitsConfig:
    if limits is not None:
        return limits
    if isinstance(client, ManagedLLMClient):
        return client.limits
    return load_limits()


def _resolve_cache(client: LLMClient, cache: LlmCache | None) -> LlmCache | None:
    if cache is not None:
        return cache
    if isinstance(client, ManagedLLMClient):
        return client.cache
    return None


def _make_failure_outcome(
    item: LlmBatchInput,
    *,
    status: ItemStatus,
    attempts: int,
    error: str | None,
    retry_after_seconds: float | None = None,
    quota_reason: str | None = None,
) -> LlmItemOutcome:
    return LlmItemOutcome(
        item_id=item.item_id,
        posting_id=item.posting_id,
        status=status,
        attempts=attempts,
        error=error,
        retry_after_seconds=retry_after_seconds,
        quota_reason=quota_reason,
    )


def extract_batch_with_llm(
    items: Sequence[LlmBatchInput],
    client: LLMClient,
    *,
    fx: FxConfig | None = None,
    limits: LimitsConfig | None = None,
    cache: LlmCache | None = None,
    prompt_version: str = PROMPT_VERSION,
    model: str | None = None,
    batch_size: int | None = None,
    max_chars_per_posting: int | None = None,
    max_attempts: int | None = None,
) -> LlmBatchSummary:
    """Extract structured fields for `items` in batches of `extraction.batch_size`.

    - Checks `llm_cache` per posting on `(model, prompt_version, LlmPostingExtraction, content_hash)`.
    - Keys each batch request by `item_id` with posting text wrapped in delimiters.
    - Validates each returned item separately; failed, missing, or duplicate items are retried alone.
    - Splits unparsable batches in half down to single items, bounded by `extraction.max_attempts`.
    - Verifies salary and visa evidence quotes against the posting text before converting to `ExtractedFields`.
    """
    active_limits = _resolve_limits(client, limits)
    active_fx = load_fx() if fx is None else fx
    active_cache = _resolve_cache(client, cache)
    ext_cfg = active_limits.extraction

    resolved_model = active_limits.llm.default_model if model is None else model.strip()
    active_limits.llm.get_model_limits(resolved_model)
    resolved_batch_size = ext_cfg.batch_size if batch_size is None else batch_size
    resolved_max_chars = ext_cfg.max_chars_per_posting if max_chars_per_posting is None else max_chars_per_posting
    resolved_max_attempts = ext_cfg.max_attempts if max_attempts is None else max_attempts
    if resolved_batch_size <= 0:
        raise ValueError("batch_size must be > 0")
    if resolved_max_chars <= 0:
        raise ValueError("max_chars_per_posting must be > 0")
    if resolved_max_attempts <= 0:
        raise ValueError("max_attempts must be > 0")

    extractor_name = f"{resolved_model}/{prompt_version}"

    seen_ids: set[str] = set()
    for item in items:
        if item.item_id in seen_ids:
            raise ValueError(f"Duplicate item_id in batch input: {item.item_id!r}")
        seen_ids.add(item.item_id)

    outcomes: dict[str, LlmItemOutcome] = {}
    uncached: list[LlmBatchInput] = []
    cache_hits = 0

    for item in items:
        cached = (
            active_cache.get(
                LlmPostingExtraction,
                model=resolved_model,
                prompt_version=prompt_version,
                purpose="extract",
                content_hash=item.posting.content_hash,
                contains_user_text=False,
            )
            if active_cache is not None
            else None
        )
        if cached is not None:
            cache_hits += 1
            fields = verify_and_convert_extraction(
                cached,
                item.posting,
                fx=active_fx,
                extraction_config=ext_cfg,
            )
            outcomes[item.item_id] = LlmItemOutcome(
                item_id=item.item_id,
                posting_id=item.posting_id,
                status="cached",
                raw_extraction=cached,
                fields=fields,
                attempts=0,
            )
        else:
            uncached.append(item)

    if not uncached:
        return LlmBatchSummary(
            model=resolved_model,
            prompt_version=prompt_version,
            extractor_name=extractor_name,
            outcomes=outcomes,
            requests_made=0,
            cache_hits=cache_hits,
        )

    if not client.is_available:
        for item in uncached:
            outcomes[item.item_id] = _make_failure_outcome(
                item,
                status="unavailable",
                attempts=0,
                error="LLM client is unavailable (missing API key)",
            )
        return LlmBatchSummary(
            model=resolved_model,
            prompt_version=prompt_version,
            extractor_name=extractor_name,
            outcomes=outcomes,
            requests_made=0,
            cache_hits=cache_hits,
        )

    requests_made = 0
    attempts_by_id: dict[str, int] = {item.item_id: 0 for item in uncached}
    stop_state: dict[str, object] = {
        "status": None,
        "error": None,
        "retry_after": None,
        "quota_reason": None,
    }

    def _mark_stopped(item: LlmBatchInput) -> None:
        status_val = stop_state["status"]
        if status_val == "quota_exceeded":
            retry_raw = stop_state["retry_after"]
            retry_val = float(retry_raw) if isinstance(retry_raw, int | float) else None
            reason_raw = stop_state["quota_reason"]
            outcomes[item.item_id] = _make_failure_outcome(
                item,
                status="quota_exceeded",
                attempts=attempts_by_id[item.item_id],
                error=str(stop_state["error"] or "Quota exceeded"),
                retry_after_seconds=retry_val,
                quota_reason=str(reason_raw) if reason_raw is not None else None,
            )
        elif status_val == "private_refused":
            outcomes[item.item_id] = _make_failure_outcome(
                item,
                status="private_refused",
                attempts=attempts_by_id[item.item_id],
                error=str(stop_state["error"] or "Private data refused"),
            )
        else:
            outcomes[item.item_id] = _make_failure_outcome(
                item,
                status="unavailable",
                attempts=attempts_by_id[item.item_id],
                error=str(stop_state["error"] or "LLM client unavailable"),
            )

    def _invoke_once(chunk: Sequence[LlmBatchInput]) -> LlmBatchEnvelope:
        nonlocal requests_made
        prompt = build_batch_extraction_prompt(
            [(it.item_id, it.posting) for it in chunk],
            max_chars_per_posting=resolved_max_chars,
        )
        for it in chunk:
            attempts_by_id[it.item_id] += 1
        requests_made += 1
        result = client.generate_structured(
            LlmBatchEnvelope,
            prompt,
            "extract",
            prompt_version=prompt_version,
            system_instruction=LLM_EXTRACTION_SYSTEM_INSTRUCTION,
            model=resolved_model,
            contains_user_text=False,
            is_private=False,
            use_cache=False,
        )
        return result.data

    def _accept_item(item: LlmBatchInput, validated: LlmBatchItem) -> None:
        posting_ext = validated.to_posting_extraction()
        if active_cache is not None:
            active_cache.put(
                posting_ext,
                model=resolved_model,
                prompt_version=prompt_version,
                purpose="extract",
                content_hash=item.posting.content_hash,
                contains_user_text=False,
            )
        fields = verify_and_convert_extraction(
            posting_ext,
            item.posting,
            fx=active_fx,
            extraction_config=ext_cfg,
        )
        outcomes[item.item_id] = LlmItemOutcome(
            item_id=item.item_id,
            posting_id=item.posting_id,
            status="ok",
            raw_extraction=posting_ext,
            fields=fields,
            attempts=attempts_by_id[item.item_id],
        )

    def _extract_single(item: LlmBatchInput, *, max_single_calls: int) -> None:
        last_error: str | None = None
        for _ in range(max_single_calls):
            if stop_state["status"] is not None:
                _mark_stopped(item)
                return
            try:
                envelope = _invoke_once([item])
            except QuotaExceededError as exc:
                stop_state.update(
                    status="quota_exceeded",
                    error=str(exc),
                    retry_after=exc.retry_after_seconds,
                    quota_reason=exc.reason,
                )
                _mark_stopped(item)
                return
            except LLMUnavailableError as exc:
                stop_state.update(status="unavailable", error=str(exc))
                _mark_stopped(item)
                return
            except PrivateDataRefusedError as exc:
                stop_state.update(status="private_refused", error=str(exc))
                _mark_stopped(item)
                return
            except (LLMInvalidResponseError, LLMProviderError) as exc:
                last_error = f"{type(exc).__name__}: {exc}"
                continue

            matching = [
                raw
                for raw in envelope.items
                if isinstance(raw.get("item_id"), str) and raw.get("item_id", "").strip() == item.item_id
            ]
            if len(matching) != 1:
                last_error = f"Expected 1 item for item_id={item.item_id!r}, got {len(matching)}"
                continue
            try:
                validated = LlmBatchItem.model_validate(matching[0])
            except ValidationError as exc:
                last_error = f"ValidationError: {exc.errors()[0].get('msg', 'invalid item') if exc.errors() else exc}"
                continue

            _accept_item(item, validated)
            return

        outcomes[item.item_id] = _make_failure_outcome(
            item,
            status="failed",
            attempts=attempts_by_id[item.item_id],
            error=last_error or "Single-item LLM extraction failed",
        )

    def _process_chunk(chunk: Sequence[LlmBatchInput]) -> None:
        if not chunk:
            return
        if stop_state["status"] is not None:
            for item in chunk:
                _mark_stopped(item)
            return
        if len(chunk) == 1:
            _extract_single(chunk[0], max_single_calls=resolved_max_attempts)
            return

        try:
            envelope = _invoke_once(chunk)
        except QuotaExceededError as exc:
            stop_state.update(
                status="quota_exceeded",
                error=str(exc),
                retry_after=exc.retry_after_seconds,
                quota_reason=exc.reason,
            )
            for item in chunk:
                _mark_stopped(item)
            return
        except LLMUnavailableError as exc:
            stop_state.update(status="unavailable", error=str(exc))
            for item in chunk:
                _mark_stopped(item)
            return
        except PrivateDataRefusedError as exc:
            stop_state.update(status="private_refused", error=str(exc))
            for item in chunk:
                _mark_stopped(item)
            return
        except (LLMInvalidResponseError, LLMProviderError):
            mid = len(chunk) // 2
            _process_chunk(chunk[:mid])
            _process_chunk(chunk[mid:])
            return

        requested_by_id = {item.item_id: item for item in chunk}
        raw_by_id: dict[str, list[dict[str, object]]] = {}
        for raw_item in envelope.items:
            raw_id = raw_item.get("item_id")
            if isinstance(raw_id, str):
                cleaned_id = raw_id.strip()
                if cleaned_id in requested_by_id:
                    raw_by_id.setdefault(cleaned_id, []).append(raw_item)

        failed_items: list[tuple[LlmBatchInput, str]] = []
        for item in chunk:
            candidates = raw_by_id.get(item.item_id, [])
            if len(candidates) != 1:
                reason = (
                    f"Missing item_id={item.item_id!r} in batch response"
                    if not candidates
                    else f"Duplicate item_id={item.item_id!r} in batch response"
                )
                failed_items.append((item, reason))
                continue
            try:
                validated = LlmBatchItem.model_validate(candidates[0])
            except ValidationError as exc:
                msg = exc.errors()[0].get("msg", "invalid item") if exc.errors() else str(exc)
                failed_items.append((item, f"ValidationError: {msg}"))
                continue
            _accept_item(item, validated)

        single_retries = max(0, resolved_max_attempts - 1)
        for failed_item, reason in failed_items:
            if stop_state["status"] is not None:
                _mark_stopped(failed_item)
                continue
            if single_retries <= 0:
                outcomes[failed_item.item_id] = _make_failure_outcome(
                    failed_item,
                    status="failed",
                    attempts=attempts_by_id[failed_item.item_id],
                    error=reason,
                )
                continue
            _extract_single(failed_item, max_single_calls=single_retries)

    for offset in range(0, len(uncached), resolved_batch_size):
        batch = uncached[offset : offset + resolved_batch_size]
        _process_chunk(batch)

    return LlmBatchSummary(
        model=resolved_model,
        prompt_version=prompt_version,
        extractor_name=extractor_name,
        outcomes=outcomes,
        requests_made=requests_made,
        cache_hits=cache_hits,
        quota_exceeded=stop_state["status"] == "quota_exceeded",
        retry_after_seconds=(
            float(stop_state["retry_after"]) if isinstance(stop_state["retry_after"], int | float) else None
        ),
    )


def _extract_posting_id(payload: dict[str, object]) -> int:
    raw = payload.get("posting_id")
    if isinstance(raw, bool) or not isinstance(raw, int) or raw <= 0:
        raise ValueError(f"Extract job payload requires positive integer 'posting_id', got {raw!r}")
    return raw


def _persist_rules_step(
    conn: Connection[TupleRow],
    *,
    job: ClaimedJob,
    fx: FxConfig,
    limits: LimitsConfig,
) -> tuple[int, NormalizedPosting, ExtractedFields]:
    posting_id = _extract_posting_id(job.payload)
    posting = load_posting_for_extraction(conn, posting_id=posting_id)
    rules_fields = extract_rules_from_posting(posting, fx=fx)
    save_posting_extraction(
        conn,
        posting_id=posting_id,
        content_hash=posting.content_hash,
        extractor=RULES_EXTRACTOR_NAME,
        fields=rules_fields,
    )
    source_fields = source_fields_from_posting(posting, fx=fx)
    merged = merge_fields(
        source=source_fields,
        llm=None,
        rules=rules_fields,
        llm_fields_enabled=limits.extraction.llm_fields_enabled,
    )
    apply_merged_fields(conn, posting_id=posting_id, fields=merged.fields)
    return posting_id, posting, rules_fields


def process_extract_jobs(
    pool: ConnectionPool[Connection[TupleRow]],
    jobs: Sequence[ClaimedJob],
    *,
    worker_id: str,
    llm_client: LLMClient | None = None,
    fx: FxConfig | None = None,
    limits: LimitsConfig | None = None,
    clock: Clock | None = None,
) -> int:
    """Process claimed `extract` jobs: always commit rules first, then run batched LLM extraction.

    When no LLM client is available, rules values are kept and jobs complete.
    When the LLM daily budget is spent, rules values stay committed in use and jobs are deferred
    back to `queued` without burning attempts.
    """
    if not jobs:
        return 0

    active_limits = load_limits() if limits is None else limits
    active_fx = load_fx() if fx is None else fx
    max_attempts = active_limits.extraction.max_attempts
    handled = 0

    prepared: list[tuple[ClaimedJob, int, NormalizedPosting, ExtractedFields]] = []
    seen_posting_ids: set[int] = set()

    for job in jobs:
        try:
            with pool.connection() as conn, conn.transaction():
                if not has_job_lock(conn, job.id, worker=worker_id):
                    log_event(
                        "worker.job.lock_lost",
                        level=logging.WARNING,
                        job_id=job.id,
                        kind=job.kind,
                        attempts=job.attempts,
                        worker_id=worker_id,
                        phase="before_rules",
                    )
                    continue
                posting_id, posting, rules_fields = _persist_rules_step(
                    conn,
                    job=job,
                    fx=active_fx,
                    limits=active_limits,
                )
            prepared.append((job, posting_id, posting, rules_fields))
        except Exception as exc:
            sql_now = clock() if clock is not None else None
            with pool.connection() as conn, conn.transaction():
                fail_job(
                    conn,
                    job.id,
                    error=exc,
                    worker=worker_id,
                    max_attempts=max_attempts,
                    base_backoff_seconds=active_limits.queue.base_backoff_seconds,
                    max_backoff_seconds=active_limits.queue.max_backoff_seconds,
                    now=sql_now,
                )
            handled += 1

    if not prepared:
        return handled

    if llm_client is None or not llm_client.is_available:
        for job, _posting_id, _posting, _rules_fields in prepared:
            with pool.connection() as conn, conn.transaction():
                if complete_job(conn, job.id, worker=worker_id):
                    handled += 1
        return handled

    batch_inputs: list[LlmBatchInput] = []
    item_id_by_job_id: dict[int, str] = {}
    for job, posting_id, posting, _rules_fields in prepared:
        item_id = str(posting_id) if posting_id not in seen_posting_ids else f"{posting_id}:{job.id}"
        seen_posting_ids.add(posting_id)
        item_id_by_job_id[job.id] = item_id
        batch_inputs.append(LlmBatchInput(item_id=item_id, posting=posting, posting_id=posting_id))

    summary = extract_batch_with_llm(
        batch_inputs,
        llm_client,
        fx=active_fx,
        limits=active_limits,
    )

    for job, posting_id, posting, rules_fields in prepared:
        outcome = summary.outcomes[item_id_by_job_id[job.id]]
        if outcome.status in {"ok", "cached"} and outcome.fields is not None:
            with pool.connection() as conn, conn.transaction():
                if not has_job_lock(conn, job.id, worker=worker_id):
                    log_event(
                        "worker.job.lock_lost",
                        level=logging.WARNING,
                        job_id=job.id,
                        kind=job.kind,
                        attempts=job.attempts,
                        worker_id=worker_id,
                        phase="before_llm_persist",
                    )
                    continue
                save_posting_extraction(
                    conn,
                    posting_id=posting_id,
                    content_hash=posting.content_hash,
                    extractor=summary.extractor_name,
                    fields=outcome.fields,
                )
                merged = merge_fields(
                    source=source_fields_from_posting(posting, fx=active_fx),
                    llm=outcome.fields,
                    rules=rules_fields,
                    llm_fields_enabled=active_limits.extraction.llm_fields_enabled,
                )
                apply_merged_fields(conn, posting_id=posting_id, fields=merged.fields)
                if complete_job(conn, job.id, worker=worker_id):
                    handled += 1
        elif outcome.status == "quota_exceeded" and outcome.retry_after_seconds is not None:
            base_now = ensure_utc(clock()) if clock is not None else utc_now()
            run_after = base_now + timedelta(seconds=max(1.0, outcome.retry_after_seconds))
            with pool.connection() as conn, conn.transaction():
                if defer_job(
                    conn,
                    job.id,
                    worker=worker_id,
                    run_after=run_after,
                    last_error=outcome.error or f"QuotaExceededError: {outcome.quota_reason or 'budget_spent'}",
                ):
                    handled += 1
            log_event(
                "worker.extract.deferred_quota",
                level=logging.INFO,
                job_id=job.id,
                posting_id=posting_id,
                retry_after_seconds=outcome.retry_after_seconds,
                reason=outcome.quota_reason,
            )
        elif outcome.status == "unavailable":
            with pool.connection() as conn, conn.transaction():
                if complete_job(conn, job.id, worker=worker_id):
                    handled += 1
        else:
            sql_now = clock() if clock is not None else None
            with pool.connection() as conn, conn.transaction():
                fail_job(
                    conn,
                    job.id,
                    error=outcome.error or "LLM extraction failed",
                    worker=worker_id,
                    max_attempts=max_attempts,
                    base_backoff_seconds=active_limits.queue.base_backoff_seconds,
                    max_backoff_seconds=active_limits.queue.max_backoff_seconds,
                    now=sql_now,
                )
            handled += 1

    return handled


def make_extract_batch_handler(
    *,
    llm_client: LLMClient | None = None,
    fx: FxConfig | None = None,
    limits: LimitsConfig | None = None,
    clock: Clock | None = None,
) -> Callable[[ConnectionPool[Connection[TupleRow]], Sequence[ClaimedJob], str, Clock | None], int]:
    """Build a batch-capable queue handler for `extract` jobs."""

    def _handle_batch(
        pool: ConnectionPool[Connection[TupleRow]],
        jobs: Sequence[ClaimedJob],
        worker_id: str,
        runtime_clock: Clock | None = None,
    ) -> int:
        return process_extract_jobs(
            pool,
            jobs,
            worker_id=worker_id,
            llm_client=llm_client,
            fx=fx,
            limits=limits,
            clock=clock if clock is not None else runtime_clock,
        )

    return _handle_batch
