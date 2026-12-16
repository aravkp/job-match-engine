"""Idempotent posting upsert and conditional embed/extract job enqueueing."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence

from psycopg import Connection
from psycopg.rows import TupleRow
from pydantic import BaseModel, ConfigDict, Field

from jobmatch.db.sql import get_query
from jobmatch.extraction.merge import SOURCE_EXTRACTOR_NAME, save_posting_extraction
from jobmatch.models.extraction import ExtractedFields
from jobmatch.models.posting import NormalizedPosting

ENQUEUE_JOB_KINDS: tuple[str, ...] = ("extract", "embed")


class UpsertResult(BaseModel):
    """Outcome of upserting one normalised posting and enqueueing follow-up jobs."""

    model_config = ConfigDict(extra="forbid")

    posting_id: int = Field(gt=0)
    is_new: bool
    is_changed: bool
    # Content unchanged, but the board's structured fields (remote_type, pay) differ from the stored source row.
    is_source_changed: bool = False
    # Was expired before this run; its embedding may have been purged since.
    is_reactivated: bool = False
    jobs_enqueued: int = Field(ge=0)


class BatchUpsertSummary(BaseModel):
    """Aggregated counts for a batch of normalised postings upserted in one run."""

    model_config = ConfigDict(extra="forbid")

    fetched: int = Field(ge=0)
    inserted: int = Field(ge=0)
    changed: int = Field(ge=0)
    unchanged: int = Field(ge=0)
    reactivated: int = Field(default=0, ge=0)
    jobs_enqueued: int = Field(ge=0)
    results: list[UpsertResult]


def _enqueue_posting_jobs(
    conn: Connection[TupleRow],
    *,
    posting_id: int,
    content_hash_hex: str,
    kinds: Sequence[str] = ENQUEUE_JOB_KINDS,
    dedupe_suffix: str = "",
) -> int:
    enqueue_sql = get_query("enqueue_posting_job", "ingest.sql")
    dedupe_key = f"posting:{posting_id}:{content_hash_hex}{dedupe_suffix}"
    payload = json.dumps(
        {"posting_id": posting_id, "content_hash": content_hash_hex},
        separators=(",", ":"),
    )
    enqueued = 0
    for kind in kinds:
        row = conn.execute(
            enqueue_sql,
            {"kind": kind, "dedupe_key": dedupe_key, "payload": payload},
        ).fetchone()
        if row is not None:
            enqueued += 1
    return enqueued


def _source_fields(posting: NormalizedPosting) -> ExtractedFields:
    return ExtractedFields(remote_type=posting.remote_type, salary_text=posting.pay)


def _stored_source_fields(raw: object) -> ExtractedFields:
    """Parse the stored source provenance row; a missing row means the board gave no structured fields."""
    if raw is None:
        return ExtractedFields()
    if isinstance(raw, str):
        raw = json.loads(raw)
    return ExtractedFields.model_validate(raw)


def _source_digest(fields: ExtractedFields) -> str:
    """Short digest so a source-only re-extract is not swallowed by an extract job already running on old fields."""
    raw = json.dumps([fields.remote_type, fields.salary_text], separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def upsert_posting(
    conn: Connection[TupleRow],
    source_id: int,
    posting: NormalizedPosting,
) -> UpsertResult:
    """Upsert one posting on (source_id, external_id), advancing last_seen_at and queueing jobs if needed.

    Jobs are queued when the posting is new or its content changed (extract and embed), when only the board's
    structured fields changed (extract), and when an expired posting comes back (extract and embed, since its
    embedding may have been purged). An identical posting that was already active queues nothing.
    """
    if source_id <= 0:
        raise ValueError("source_id must be > 0")

    prev = conn.execute(
        get_query("get_posting_ingest_state", "ingest.sql"),
        {"source_id": source_id, "external_id": posting.external_id, "extractor": SOURCE_EXTRACTOR_NAME},
    ).fetchone()

    upsert_sql = get_query("upsert_posting")
    row = conn.execute(
        upsert_sql,
        {
            "source_id": source_id,
            "external_id": posting.external_id,
            "url": posting.url,
            "apply_url": posting.apply_url,
            "title": posting.title,
            "company": posting.company,
            "company_norm": posting.company_norm,
            "location_raw": posting.location_raw,
            "description": posting.description,
            "posted_at": posting.posted_at,
            "content_hash": posting.content_hash,
        },
    ).fetchone()
    if row is None:
        raise RuntimeError(f"upsert_posting returned no row for source_id={source_id}")

    posting_id = int(row[0])
    is_new = bool(row[1])
    is_changed = bool(row[2])
    is_reactivated = prev is not None and prev[1] == "expired"
    is_source_changed = False
    incoming_source = _source_fields(posting)

    jobs_enqueued = 0
    if is_new or is_changed:
        # On a change, write the row even when empty: the same content hash may carry a stale row from an
        # earlier round trip (A -> B -> A), and the extract worker reads the row for the current hash.
        if is_changed or posting.remote_type is not None or posting.pay is not None:
            save_posting_extraction(
                conn,
                posting_id=posting_id,
                content_hash=posting.content_hash,
                extractor=SOURCE_EXTRACTOR_NAME,
                fields=incoming_source,
            )
        jobs_enqueued = _enqueue_posting_jobs(
            conn,
            posting_id=posting_id,
            content_hash_hex=posting.content_hash_hex,
        )
    else:
        stored_source = _stored_source_fields(prev[2] if prev is not None else None)
        if (stored_source.remote_type, stored_source.salary_text) != (posting.remote_type, posting.pay):
            is_source_changed = True
            save_posting_extraction(
                conn,
                posting_id=posting_id,
                content_hash=posting.content_hash,
                extractor=SOURCE_EXTRACTOR_NAME,
                fields=incoming_source,
            )
            jobs_enqueued += _enqueue_posting_jobs(
                conn,
                posting_id=posting_id,
                content_hash_hex=posting.content_hash_hex,
                kinds=("extract",),
                dedupe_suffix=f":source:{_source_digest(incoming_source)}",
            )
        if is_reactivated:
            # The embed handler no-ops when the stored embedding is current, so this costs little when the
            # posting was expired for less than the purge window.
            jobs_enqueued += _enqueue_posting_jobs(
                conn,
                posting_id=posting_id,
                content_hash_hex=posting.content_hash_hex,
            )

    return UpsertResult(
        posting_id=posting_id,
        is_new=is_new,
        is_changed=is_changed,
        is_source_changed=is_source_changed,
        is_reactivated=is_reactivated,
        jobs_enqueued=jobs_enqueued,
    )


def _dedupe_by_external_id(postings: Sequence[NormalizedPosting]) -> list[NormalizedPosting]:
    """Keep one posting per external_id (last seen wins) so duplicates in one fetch do not thrash."""
    deduped: dict[str, NormalizedPosting] = {}
    for posting in postings:
        deduped[posting.external_id] = posting
    return list(deduped.values())


def upsert_postings(
    conn: Connection[TupleRow],
    source_id: int,
    postings: Sequence[NormalizedPosting],
) -> BatchUpsertSummary:
    """Upsert a sequence of normalised postings for one source and summarise counts."""
    if source_id <= 0:
        raise ValueError("source_id must be > 0")

    unique_postings = _dedupe_by_external_id(postings)
    results: list[UpsertResult] = []
    inserted = 0
    changed = 0
    unchanged = 0
    reactivated = 0
    jobs_enqueued = 0

    for posting in unique_postings:
        result = upsert_posting(conn, source_id, posting)
        results.append(result)
        jobs_enqueued += result.jobs_enqueued
        if result.is_reactivated:
            reactivated += 1
        if result.is_new:
            inserted += 1
        elif result.is_changed or result.is_source_changed:
            # Counted as changed so the run report shows that a stored field moved.
            changed += 1
        else:
            unchanged += 1

    return BatchUpsertSummary(
        fetched=len(unique_postings),
        inserted=inserted,
        changed=changed,
        unchanged=unchanged,
        reactivated=reactivated,
        jobs_enqueued=jobs_enqueued,
        results=results,
    )
