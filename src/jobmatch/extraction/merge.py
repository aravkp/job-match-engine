"""Field precedence merging (source > enabled LLM > rules) and posting_extractions persistence."""

from __future__ import annotations

import json
from collections.abc import Callable
from datetime import UTC, datetime
from typing import TYPE_CHECKING

from psycopg import Connection
from psycopg.rows import TupleRow

from jobmatch.config import FxConfig, LlmFieldsEnabled, load_fx, load_limits
from jobmatch.db.sql import get_query
from jobmatch.extraction.rules import extract_rules_from_posting, extract_salary
from jobmatch.models.extraction import ExtractedFields, ExtractionOrigin, MergeResult
from jobmatch.models.posting import NormalizedPosting, RawPosting, RemoteType, SourceKind

if TYPE_CHECKING:
    from jobmatch.queue.jobs import ClaimedJob

RULES_EXTRACTOR_NAME = "rules-v1"
SOURCE_EXTRACTOR_NAME = "source"
ExtractHandler = Callable[[Connection[TupleRow], "ClaimedJob"], None]

_SCALAR_OR_LIST_FIELDS: tuple[str, ...] = (
    "title_norm",
    "role_family",
    "seniority",
    "min_years",
    "remote_type",
    "countries",
    "cities",
    "eligible_countries",
    "visa_sponsorship",
)


def source_fields_from_posting(
    posting: RawPosting | NormalizedPosting,
    *,
    fx: FxConfig | None = None,
) -> ExtractedFields:
    """Build ExtractedFields from structured fields already carried by the source posting."""
    salary_min_inr: int | None = None
    salary_max_inr: int | None = None
    salary_text: str | None = None
    salary_currency: str | None = None
    salary_period: str | None = None

    if posting.pay:
        salary = extract_salary(posting.pay, fx=fx)
        salary_min_inr = salary.min_inr
        salary_max_inr = salary.max_inr
        salary_text = salary.original_text
        salary_currency = salary.currency
        salary_period = salary.period

    return ExtractedFields(
        remote_type=posting.remote_type,
        salary_min_inr=salary_min_inr,
        salary_max_inr=salary_max_inr,
        salary_text=salary_text,
        salary_currency=salary_currency,
        salary_period=salary_period,
    )


def _has_salary_bounds(fields: ExtractedFields | None) -> bool:
    return fields is not None and (fields.salary_min_inr is not None or fields.salary_max_inr is not None)


def merge_fields(
    *,
    source: ExtractedFields | None = None,
    llm: ExtractedFields | None = None,
    rules: ExtractedFields,
    llm_fields_enabled: LlmFieldsEnabled | None = None,
) -> MergeResult:
    """Merge extracted fields using precedence: source > enabled LLM > rules."""
    enabled = LlmFieldsEnabled() if llm_fields_enabled is None else llm_fields_enabled
    provenance: dict[str, ExtractionOrigin] = {}
    merged_values: dict[str, object] = {}

    for field_name in _SCALAR_OR_LIST_FIELDS:
        source_val = getattr(source, field_name) if source is not None else None
        if source_val is not None:
            merged_values[field_name] = source_val
            provenance[field_name] = "source"
            continue

        llm_val = getattr(llm, field_name) if llm is not None and enabled.is_enabled(field_name) else None
        if llm_val is not None:
            merged_values[field_name] = llm_val
            provenance[field_name] = "llm"
            continue

        rules_val = getattr(rules, field_name)
        merged_values[field_name] = rules_val
        if rules_val is not None:
            provenance[field_name] = "rules"

    # Skills: non-empty source beats enabled LLM, which beats rules.
    if source is not None and source.skills:
        merged_values["skills"] = list(source.skills)
        provenance["skills"] = "source"
    elif llm is not None and enabled.skills and llm.skills:
        merged_values["skills"] = list(llm.skills)
        provenance["skills"] = "llm"
    else:
        merged_values["skills"] = list(rules.skills)
        if rules.skills:
            provenance["skills"] = "rules"

    # Salary pair (min/max INR) moves as one unit alongside its original salary text metadata.
    salary_winner: ExtractedFields | None = None
    if _has_salary_bounds(source):
        salary_winner = source
        provenance["salary"] = "source"
    elif enabled.salary and _has_salary_bounds(llm):
        salary_winner = llm
        provenance["salary"] = "llm"
    elif _has_salary_bounds(rules):
        salary_winner = rules
        provenance["salary"] = "rules"

    if salary_winner is not None:
        merged_values["salary_min_inr"] = salary_winner.salary_min_inr
        merged_values["salary_max_inr"] = salary_winner.salary_max_inr
        merged_values["salary_text"] = salary_winner.salary_text
        merged_values["salary_currency"] = salary_winner.salary_currency
        merged_values["salary_period"] = salary_winner.salary_period
    else:
        merged_values["salary_min_inr"] = None
        merged_values["salary_max_inr"] = None
        # Preserve original salary text even when FX rate is null and annual INR bounds are unknown.
        text_candidates = [
            source,
            llm if enabled.salary else None,
            rules,
        ]
        for candidate in text_candidates:
            if candidate is not None and candidate.salary_text is not None:
                merged_values["salary_text"] = candidate.salary_text
                merged_values["salary_currency"] = candidate.salary_currency
                merged_values["salary_period"] = candidate.salary_period
                break

    return MergeResult(
        fields=ExtractedFields.model_validate(merged_values),
        provenance=provenance,
    )


def save_posting_extraction(
    conn: Connection[TupleRow],
    *,
    posting_id: int,
    content_hash: bytes,
    extractor: str,
    fields: ExtractedFields,
) -> None:
    """Upsert one extractor's output (including original salary text) into posting_extractions."""
    if posting_id <= 0:
        raise ValueError("posting_id must be > 0")
    if len(content_hash) != 32:
        raise ValueError("content_hash must be a 32-byte SHA-256 digest")
    cleaned_extractor = extractor.strip()
    if not cleaned_extractor:
        raise ValueError("extractor must not be empty")

    payload = json.dumps(fields.model_dump(mode="json"), separators=(",", ":"))
    row = conn.execute(
        get_query("upsert_posting_extraction", "extraction.sql"),
        {
            "posting_id": posting_id,
            "content_hash": content_hash,
            "extractor": cleaned_extractor,
            "fields": payload,
        },
    ).fetchone()
    if row is None:
        raise RuntimeError(f"upsert_posting_extraction returned no row for posting_id={posting_id}")


def apply_merged_fields(
    conn: Connection[TupleRow],
    *,
    posting_id: int,
    fields: ExtractedFields,
) -> None:
    """Write merged filter columns onto the postings row."""
    if posting_id <= 0:
        raise ValueError("posting_id must be > 0")
    row = conn.execute(
        get_query("update_posting_filter_columns", "extraction.sql"),
        {
            "posting_id": posting_id,
            "title_norm": fields.title_norm,
            "role_family": fields.role_family,
            "seniority": fields.seniority,
            "min_years": fields.min_years,
            "remote_type": fields.remote_type,
            "countries": fields.countries,
            "cities": fields.cities,
            "eligible_countries": fields.eligible_countries,
            "salary_min_inr": fields.salary_min_inr,
            "salary_max_inr": fields.salary_max_inr,
            "visa_sponsorship": fields.visa_sponsorship,
            "skills": fields.skills,
        },
    ).fetchone()
    if row is None:
        raise KeyError(f"Posting {posting_id} not found")


def extract_and_persist_posting(
    conn: Connection[TupleRow],
    *,
    posting_id: int,
    posting: NormalizedPosting,
    source: ExtractedFields | None = None,
    llm: ExtractedFields | None = None,
    fx: FxConfig | None = None,
    llm_fields_enabled: LlmFieldsEnabled | None = None,
    rules_extractor_name: str = RULES_EXTRACTOR_NAME,
) -> MergeResult:
    """Run rules extraction, save provenance in posting_extractions, merge, and update postings."""
    rules_fields = extract_rules_from_posting(posting, fx=fx)
    save_posting_extraction(
        conn,
        posting_id=posting_id,
        content_hash=posting.content_hash,
        extractor=rules_extractor_name,
        fields=rules_fields,
    )
    effective_source = source_fields_from_posting(posting, fx=fx) if source is None else source
    merged = merge_fields(
        source=effective_source,
        llm=llm,
        rules=rules_fields,
        llm_fields_enabled=llm_fields_enabled,
    )
    apply_merged_fields(conn, posting_id=posting_id, fields=merged.fields)
    return merged


def _extract_posting_id(payload: dict[str, object]) -> int:
    raw = payload.get("posting_id")
    if isinstance(raw, bool) or not isinstance(raw, int) or raw <= 0:
        raise ValueError(f"Extract job payload requires positive integer 'posting_id', got {raw!r}")
    return raw


def _as_source_kind(value: object) -> SourceKind | None:
    if value == "greenhouse":
        return "greenhouse"
    if value == "ashby":
        return "ashby"
    if value == "lever":
        return "lever"
    if value == "hn":
        return "hn"
    if value == "smartrecruiters":
        return "smartrecruiters"
    if value == "recruitee":
        return "recruitee"
    if value == "jobicy":
        return "jobicy"
    return None


def load_posting_extraction(
    conn: Connection[TupleRow],
    *,
    posting_id: int,
    extractor: str,
    content_hash: bytes,
) -> ExtractedFields | None:
    """Load one saved extraction row from posting_extractions, or return None."""
    row = conn.execute(
        get_query("get_posting_extraction", "extraction.sql"),
        {
            "posting_id": posting_id,
            "extractor": extractor,
            "content_hash": content_hash,
        },
    ).fetchone()
    if row is None:
        return None
    raw_fields = row[3]
    if isinstance(raw_fields, str):
        raw_fields = json.loads(raw_fields)
    return ExtractedFields.model_validate(raw_fields)


def _load_source_posting_hints(
    conn: Connection[TupleRow],
    *,
    posting_id: int,
    content_hash: bytes,
) -> tuple[RemoteType | None, str | None]:
    saved = load_posting_extraction(
        conn,
        posting_id=posting_id,
        extractor=SOURCE_EXTRACTOR_NAME,
        content_hash=content_hash,
    )
    if saved is None:
        return None, None
    return saved.remote_type, saved.salary_text


def load_posting_for_extraction(
    conn: Connection[TupleRow],
    *,
    posting_id: int,
) -> NormalizedPosting:
    """Load a NormalizedPosting (with stored source hints) for extraction by posting_id."""
    row = conn.execute(
        get_query("get_posting_for_extraction", "maintenance.sql"),
        {"posting_id": posting_id},
    ).fetchone()
    if row is None:
        raise KeyError(f"Posting {posting_id} not found")

    (
        _pid,
        external_id,
        url,
        apply_url,
        title,
        company,
        company_norm,
        location_raw,
        description,
        posted_at,
        content_hash,
        _merged_remote_type,
        raw_source_kind,
    ) = row

    effective_posted_at: datetime | None = None
    if isinstance(posted_at, datetime):
        effective_posted_at = posted_at.replace(tzinfo=UTC) if posted_at.tzinfo is None else posted_at.astimezone(UTC)

    content_hash_bytes = bytes(content_hash)
    source_remote_type, source_pay = _load_source_posting_hints(
        conn,
        posting_id=posting_id,
        content_hash=content_hash_bytes,
    )

    return NormalizedPosting(
        external_id=str(external_id),
        url=str(url),
        apply_url=str(apply_url) if apply_url is not None else None,
        title=str(title),
        company=str(company),
        company_norm=str(company_norm),
        location_raw=str(location_raw) if location_raw is not None else None,
        description=str(description),
        pay=source_pay,
        posted_at=effective_posted_at,
        source_kind=_as_source_kind(raw_source_kind),
        remote_type=source_remote_type,
        content_hash=content_hash_bytes,
    )


def make_extract_handler(
    *,
    fx: FxConfig | None = None,
    llm_fields_enabled: LlmFieldsEnabled | None = None,
) -> ExtractHandler:
    """Create a queue worker handler for `extract` jobs using the rules baseline."""

    def _handle(conn: Connection[TupleRow], job: ClaimedJob) -> None:
        posting_id = _extract_posting_id(job.payload)
        posting = load_posting_for_extraction(conn, posting_id=posting_id)
        active_fx = load_fx() if fx is None else fx
        active_flags = load_limits().extraction.llm_fields_enabled if llm_fields_enabled is None else llm_fields_enabled
        extract_and_persist_posting(
            conn,
            posting_id=posting_id,
            posting=posting,
            source=None,
            fx=active_fx,
            llm_fields_enabled=active_flags,
        )

    return _handle
