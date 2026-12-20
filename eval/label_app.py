"""Streamlit blind relevance-labelling app for evaluation queries and postings."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import secrets
import sys
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np
import streamlit as st
from pydantic import BaseModel, ConfigDict, Field, ValidationError

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from eval.extraction import (  # noqa: E402
    DEFAULT_EXTRACTION_LABELS_PATH,
    ExtractionLabel,
    load_extraction_labels,
)
from eval.pool import (  # noqa: E402
    DEFAULT_POOL_PATH,
    DEFAULT_QRELS_PATH,
    DEFAULT_QUERIES_PATH,
    EvalQuery,
    MissingQrelsError,
    MissingQueriesError,
    PoolEntry,
    QrelEntry,
    load_qrels,
    load_queries,
    read_pool_file,
)
from eval.snapshot import (  # noqa: E402
    DEFAULT_SNAPSHOT_MANIFEST_PATH,
    DEFAULT_SNAPSHOT_PARQUET_PATH,
    SnapshotIntegrityError,
    load_snapshot,
)
from jobmatch.config import PROJECT_ROOT  # noqa: E402
from jobmatch.models.profile import Profile  # noqa: E402
from jobmatch.models.search import Filters  # noqa: E402

QRELS_FIELDNAMES: tuple[str, ...] = ("query_id", "posting_id", "grade", "labelled_at", "round", "grader")
DEFAULT_REGRADE_FRACTION = 0.10
DEFAULT_GRADER = "author"

GRADE_DEFINITIONS: tuple[tuple[int, str, str], ...] = (
    (0, "Wrong", "Wrong field, or a hard blocker they cannot take"),
    (1, "Marginal", "Same broad field, clear mismatch in level or focus"),
    (2, "Good", "One soft mismatch; worth applying"),
    (3, "Ideal", "Right role, level, location, and skills match"),
)

LabelMode = Literal["label", "regrade", "extraction"]
_CONFIG_OVERRIDE_KEY = "label_config_overrides"


class AppConfig(BaseModel):
    """Runtime configuration resolved from CLI arguments and test overrides."""

    model_config = ConfigDict(extra="forbid")

    queries_path: Path = DEFAULT_QUERIES_PATH
    pool_path: Path = DEFAULT_POOL_PATH
    snapshot_path: Path = DEFAULT_SNAPSHOT_PARQUET_PATH
    manifest_path: Path = DEFAULT_SNAPSHOT_MANIFEST_PATH
    postings_path: Path | None = None
    qrels_path: Path = DEFAULT_QRELS_PATH
    extraction_labels_path: Path = DEFAULT_EXTRACTION_LABELS_PATH
    session_log_path: Path | None = None
    regrade_sample_path: Path | None = None
    grader: str = DEFAULT_GRADER
    seed: int | None = Field(default=None, ge=1)
    mode: LabelMode = "label"
    regrade_fraction: float = Field(default=DEFAULT_REGRADE_FRACTION, gt=0.0, le=1.0)


class PostingView(BaseModel):
    """Original posting fields only; excludes extracted fields, system, rank, and score."""

    model_config = ConfigDict(extra="forbid")

    posting_id: int = Field(gt=0)
    title: str
    company: str
    location_raw: str | None = None
    description: str
    is_synthetic: bool = False


class LabelPair(BaseModel):
    """Blind (query_id, posting_id) item queued for grading or regrading."""

    model_config = ConfigDict(extra="forbid")

    query_id: str = Field(min_length=1)
    posting_id: int = Field(gt=0)


class SessionRecord(BaseModel):
    """Recorded labelling session metadata including the random order seed."""

    model_config = ConfigDict(extra="forbid")

    recorded_at: str
    seed: int
    mode: LabelMode
    round: int = Field(ge=1)
    grader: str = Field(min_length=1)
    qrels_path: str


class RegradeSample(BaseModel):
    """Persisted fixed 10% round-2 sample so browser reloads and restarts resume cleanly."""

    model_config = ConfigDict(extra="forbid")

    created_at: str
    seed: int = Field(ge=1)
    fraction: float = Field(gt=0.0, le=1.0)
    pairs: list[LabelPair]


def _deterministic_rng(namespace: str, seed: int) -> np.random.Generator:
    digest = hashlib.sha256(f"{namespace}:{seed}".encode()).digest()
    return np.random.default_rng(int.from_bytes(digest, "big"))


def generate_session_seed() -> int:
    """Return a positive random 31-bit integer seed for a labelling session."""
    return secrets.randbelow(2**31 - 1) + 1


def default_session_log_path(
    qrels_path: Path,
    *,
    mode: LabelMode = "label",
    extraction_labels_path: Path | None = None,
) -> Path:
    """Choose a session-seed log path that keeps eval/ clean in git."""
    if mode == "extraction" and extraction_labels_path is not None:
        if extraction_labels_path.resolve() == DEFAULT_EXTRACTION_LABELS_PATH.resolve():
            return PROJECT_ROOT / "eval" / "private" / "extraction_sessions.jsonl"
        return extraction_labels_path.parent / f"{extraction_labels_path.stem}_sessions.jsonl"
    if qrels_path.resolve() == DEFAULT_QRELS_PATH.resolve():
        return PROJECT_ROOT / "eval" / "private" / "label_sessions.jsonl"
    return qrels_path.parent / f"{qrels_path.stem}_sessions.jsonl"


def default_regrade_sample_path(qrels_path: Path) -> Path:
    """Choose a persisted regrade-sample path that keeps eval/ clean in git."""
    if qrels_path.resolve() == DEFAULT_QRELS_PATH.resolve():
        return PROJECT_ROOT / "eval" / "private" / "regrade_sample.json"
    return qrels_path.parent / f"{qrels_path.stem}_regrade.json"


def record_session_seed(
    log_path: Path,
    *,
    seed: int,
    mode: LabelMode,
    grader: str,
    qrels_path: Path,
    recorded_at: datetime | None = None,
) -> SessionRecord:
    """Append the session's random seed and mode metadata to `log_path`."""
    ts = (recorded_at or datetime.now(UTC)).astimezone(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z")
    record = SessionRecord(
        recorded_at=ts,
        seed=seed,
        mode=mode,
        round=2 if mode == "regrade" else 1,
        grader=grader.strip() or DEFAULT_GRADER,
        qrels_path=str(qrels_path),
    )
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write(record.model_dump_json() + "\n")
    return record


def resolve_app_config(
    argv: Sequence[str] | None = None,
    overrides: dict[str, Any] | None = None,
) -> AppConfig:
    """Parse known CLI options and overlay optional programmatic overrides."""
    parser = argparse.ArgumentParser(add_help=False, exit_on_error=False)
    parser.add_argument("--queries", type=Path, default=None)
    parser.add_argument("--pool", type=Path, default=None)
    parser.add_argument("--snapshot", type=Path, default=None)
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--postings", type=Path, default=None)
    parser.add_argument("--qrels", type=Path, default=None)
    parser.add_argument("--extraction-labels", type=Path, default=None)
    parser.add_argument("--session-log", type=Path, default=None)
    parser.add_argument("--regrade-sample", type=Path, default=None)
    parser.add_argument("--grader", type=str, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--mode", choices=["label", "regrade", "extraction"], default=None)
    parser.add_argument("--regrade-fraction", type=float, default=None)

    raw_argv = list(sys.argv[1:]) if argv is None else list(argv)
    try:
        known, _ = parser.parse_known_args(raw_argv)
    except argparse.ArgumentError as exc:
        raise ValueError(str(exc)) from exc

    data: dict[str, Any] = {}
    if known.queries is not None:
        data["queries_path"] = known.queries
    if known.pool is not None:
        data["pool_path"] = known.pool
    if known.snapshot is not None:
        data["snapshot_path"] = known.snapshot
    if known.manifest is not None:
        data["manifest_path"] = known.manifest
    if known.postings is not None:
        data["postings_path"] = known.postings
    if known.qrels is not None:
        data["qrels_path"] = known.qrels
    if known.extraction_labels is not None:
        data["extraction_labels_path"] = known.extraction_labels
    if known.session_log is not None:
        data["session_log_path"] = known.session_log
    if known.regrade_sample is not None:
        data["regrade_sample_path"] = known.regrade_sample
    if known.grader is not None:
        data["grader"] = known.grader
    if known.seed is not None:
        data["seed"] = known.seed
    if known.mode is not None:
        data["mode"] = known.mode
    if known.regrade_fraction is not None:
        data["regrade_fraction"] = known.regrade_fraction

    if overrides:
        for key, value in overrides.items():
            if value is not None:
                data[key] = value

    return AppConfig.model_validate(data)


def load_posting_views(
    *,
    snapshot_path: Path = DEFAULT_SNAPSHOT_PARQUET_PATH,
    manifest_path: Path = DEFAULT_SNAPSHOT_MANIFEST_PATH,
    postings_path: Path | None = None,
) -> tuple[dict[int, PostingView], bool]:
    """Load original posting fields from a verified snapshot Parquet or JSONL smoke file."""
    if postings_path is not None:
        if not postings_path.is_file():
            raise FileNotFoundError(f"Postings file not found: {postings_path}")
        views: dict[int, PostingView] = {}
        is_synthetic = False
        for line in postings_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            raw = json.loads(line)
            synthetic_row = str(raw.get("source_kind") or "") == "synthetic"
            if synthetic_row:
                is_synthetic = True
            pid = int(raw["posting_id"])
            views[pid] = PostingView(
                posting_id=pid,
                title=str(raw["title"]),
                company=str(raw["company"]),
                location_raw=str(raw["location_raw"]) if raw.get("location_raw") is not None else None,
                description=str(raw["description"]),
                is_synthetic=synthetic_row,
            )
        return views, is_synthetic

    snapshot = load_snapshot(parquet_path=snapshot_path, manifest_path=manifest_path)
    is_synthetic = snapshot.manifest.is_synthetic
    views = {}
    for posting in snapshot.postings:
        synthetic_row = is_synthetic or posting.source_kind == "synthetic"
        if synthetic_row:
            is_synthetic = True
        views[posting.posting_id] = PostingView(
            posting_id=posting.posting_id,
            title=posting.title,
            company=posting.company,
            location_raw=posting.location_raw,
            description=posting.description,
            is_synthetic=synthetic_row,
        )
    return views, is_synthetic


def read_qrels_if_exists(qrels_path: Path) -> list[QrelEntry]:
    """Load existing qrels if `qrels_path` exists and is non-empty; return [] otherwise."""
    if not qrels_path.is_file():
        return []
    if qrels_path.stat().st_size == 0 or not qrels_path.read_text(encoding="utf-8").strip():
        return []
    return load_qrels(qrels_path)


def append_qrel_row(
    qrels_path: Path,
    *,
    query_id: str,
    posting_id: int,
    grade: int,
    round_num: int,
    grader: str,
    labelled_at: datetime | None = None,
) -> QrelEntry:
    """Validate and append one six-column relevance judgment row to `qrels_path`."""
    cleaned_grader = grader.strip()
    if not cleaned_grader:
        raise ValueError("grader must be non-empty")

    ts = (labelled_at or datetime.now(UTC)).astimezone(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z")
    entry = QrelEntry(
        query_id=query_id.strip(),
        posting_id=posting_id,
        grade=grade,
        labelled_at=ts,
        round=round_num,
        grader=cleaned_grader,
    )

    qrels_path.parent.mkdir(parents=True, exist_ok=True)
    need_header = not qrels_path.exists() or qrels_path.stat().st_size == 0
    with qrels_path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(QRELS_FIELDNAMES), lineterminator="\n")
        if need_header:
            writer.writeheader()
        writer.writerow(
            {
                "query_id": entry.query_id,
                "posting_id": entry.posting_id,
                "grade": entry.grade,
                "labelled_at": entry.labelled_at,
                "round": entry.round,
                "grader": entry.grader,
            }
        )
        handle.flush()
    return entry


def order_query_pool(
    *,
    query_id: str,
    pool_entries: Sequence[PoolEntry],
    qrels: Sequence[QrelEntry],
    seed: int,
) -> tuple[list[int], int, int]:
    """Return `(remaining_posting_ids, total_in_pool, judged_count)` in deterministic session order."""
    unique_ids = sorted({entry.posting_id for entry in pool_entries if entry.query_id == query_id})
    rng = _deterministic_rng(f"pool:{query_id}", seed)
    perm = rng.permutation(len(unique_ids))
    shuffled_ids = [unique_ids[int(idx)] for idx in perm]

    judged_ids = {entry.posting_id for entry in qrels if entry.query_id == query_id and entry.round == 1}
    remaining = [pid for pid in shuffled_ids if pid not in judged_ids]
    done_count = len(unique_ids) - len(remaining)
    return remaining, len(unique_ids), done_count


def select_initial_query_id(
    queries: Sequence[EvalQuery],
    pool_entries: Sequence[PoolEntry],
    qrels: Sequence[QrelEntry],
    seed: int,
) -> str | None:
    """Pick the first query that still has unjudged round-1 pairs, or the first query."""
    if not queries:
        return None
    for query in queries:
        remaining, _, _ = order_query_pool(
            query_id=query.id,
            pool_entries=pool_entries,
            qrels=qrels,
            seed=seed,
        )
        if remaining:
            return query.id
    return queries[0].id


def _draw_regrade_sample(
    *,
    qrels: Sequence[QrelEntry],
    seed: int,
    fraction: float = DEFAULT_REGRADE_FRACTION,
    available_query_ids: set[str] | None = None,
    available_posting_ids: set[int] | None = None,
) -> list[LabelPair]:
    """Draw a deterministic blind subset of round-1 judged pairs for regrading."""
    if fraction <= 0.0 or fraction > 1.0:
        raise ValueError("fraction must be in (0, 1]")

    round1_keys = sorted(
        {
            (entry.query_id, entry.posting_id)
            for entry in qrels
            if entry.round == 1
            and (available_query_ids is None or entry.query_id in available_query_ids)
            and (available_posting_ids is None or entry.posting_id in available_posting_ids)
        }
    )
    if not round1_keys:
        return []

    sample_size = min(len(round1_keys), max(1, round(len(round1_keys) * fraction)))
    rng = _deterministic_rng("regrade", seed)
    sampled_indices = [int(idx) for idx in rng.choice(len(round1_keys), size=sample_size, replace=False)]
    return [LabelPair(query_id=round1_keys[idx][0], posting_id=round1_keys[idx][1]) for idx in sampled_indices]


def sample_regrade_pairs(
    *,
    qrels: Sequence[QrelEntry],
    seed: int,
    fraction: float = DEFAULT_REGRADE_FRACTION,
    available_query_ids: set[str] | None = None,
    available_posting_ids: set[int] | None = None,
) -> tuple[list[LabelPair], int, int]:
    """Sample a blind random subset (~10%) of round-1 judged pairs, resuming round-2 progress."""
    sampled = _draw_regrade_sample(
        qrels=qrels,
        seed=seed,
        fraction=fraction,
        available_query_ids=available_query_ids,
        available_posting_ids=available_posting_ids,
    )
    if not sampled:
        return [], 0, 0

    round2_done = {(entry.query_id, entry.posting_id) for entry in qrels if entry.round == 2}
    remaining = [pair for pair in sampled if (pair.query_id, pair.posting_id) not in round2_done]
    done_count = len(sampled) - len(remaining)
    return remaining, len(sampled), done_count


def resolve_regrade_queue(
    *,
    qrels: Sequence[QrelEntry],
    regrade_sample_path: Path,
    session_seed: int,
    sample_seed: int | None = None,
    fraction: float = DEFAULT_REGRADE_FRACTION,
    available_query_ids: set[str] | None = None,
    available_posting_ids: set[int] | None = None,
    created_at: datetime | None = None,
) -> tuple[list[LabelPair], int, int]:
    """Load or persist one fixed round-2 sample for `regrade_sample_path`, ordered per session."""
    if regrade_sample_path.is_file() and regrade_sample_path.stat().st_size > 0:
        persisted = RegradeSample.model_validate_json(regrade_sample_path.read_text(encoding="utf-8"))
        sampled = [
            pair
            for pair in persisted.pairs
            if (available_query_ids is None or pair.query_id in available_query_ids)
            and (available_posting_ids is None or pair.posting_id in available_posting_ids)
        ]
    else:
        effective_seed = sample_seed if sample_seed is not None else session_seed
        sampled = _draw_regrade_sample(
            qrels=qrels,
            seed=effective_seed,
            fraction=fraction,
            available_query_ids=available_query_ids,
            available_posting_ids=available_posting_ids,
        )
        if not sampled:
            return [], 0, 0
        ts = (created_at or datetime.now(UTC)).astimezone(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z")
        record = RegradeSample(created_at=ts, seed=effective_seed, fraction=fraction, pairs=sampled)
        regrade_sample_path.parent.mkdir(parents=True, exist_ok=True)
        regrade_sample_path.write_text(record.model_dump_json(indent=2) + "\n", encoding="utf-8")

    if not sampled:
        return [], 0, 0

    # Shuffle the fixed sample using the session seed so display order varies per session while the subset stays fixed.
    rng = _deterministic_rng("regrade-order", session_seed)
    perm = rng.permutation(len(sampled))
    ordered_pairs = [sampled[int(idx)] for idx in perm]

    round2_done = {(entry.query_id, entry.posting_id) for entry in qrels if entry.round == 2}
    remaining = [pair for pair in ordered_pairs if (pair.query_id, pair.posting_id) not in round2_done]
    done_count = len(ordered_pairs) - len(remaining)
    return remaining, len(ordered_pairs), done_count


def format_query_intent(query: EvalQuery) -> str:
    """Return the query's human-readable intent text (falling back to search text)."""
    if query.intent and query.query:
        return f"{query.intent} — Search text: {query.query}"
    if query.intent:
        return query.intent
    if query.query:
        return query.query
    return "not stated"


def format_persona_constraints(profile: Profile) -> list[str]:
    """Format a persona's query constraints as plain human-readable lines."""
    lines: list[str] = []
    if profile.target_role:
        lines.append(f"Target role: {profile.target_role}")
    if profile.years_experience is not None:
        lines.append(f"Years of experience: {profile.years_experience}")
    if profile.seniority:
        lines.append("Target seniority: " + ", ".join(str(s) for s in profile.seniority))
    loc = profile.locations
    loc_parts: list[str] = []
    if loc.countries:
        loc_parts.append("Countries: " + ", ".join(loc.countries))
    if loc.cities:
        loc_parts.append("Cities: " + ", ".join(loc.cities))
    loc_parts.append("Remote OK" if loc.remote_ok else "No remote")
    lines.append("Location preferences: " + " | ".join(loc_parts))
    if profile.apply_from:
        apply_label = "Anywhere" if profile.apply_from == "*" else profile.apply_from
        lines.append(f"Applying from: {apply_label}")
    if profile.min_salary_inr is not None:
        lines.append(f"Minimum annual salary (INR): {profile.min_salary_inr:,}")
    if profile.skills:
        lines.append("Candidate stack: " + ", ".join(profile.skills))
    return lines


def format_query_filters(filters: Filters) -> list[str]:
    """Format hard query filters as plain human-readable lines."""
    lines: list[str] = []
    if filters.remote_types:
        lines.append("Remote types: " + ", ".join(str(rt) for rt in filters.remote_types))
    if filters.countries:
        lines.append("Countries: " + ", ".join(filters.countries))
    if filters.cities:
        lines.append("Cities: " + ", ".join(filters.cities))
    if filters.seniority:
        lines.append("Seniority: " + ", ".join(str(s) for s in filters.seniority))
    if filters.min_salary_inr is not None:
        lines.append(f"Minimum annual salary (INR): {filters.min_salary_inr:,}")
    if filters.apply_from:
        lines.append(f"Applying from: {filters.apply_from}")

    unknown_notes: list[str] = []
    if not filters.include_unknown:
        unknown_notes.append("unknown fields excluded by default")
    for label, override in (
        ("remote type", filters.include_unknown_remote_type),
        ("countries", filters.include_unknown_countries),
        ("cities", filters.include_unknown_cities),
        ("seniority", filters.include_unknown_seniority),
        ("salary", filters.include_unknown_salary),
        ("apply_from", filters.include_unknown_apply_from),
    ):
        if override is False:
            unknown_notes.append(f"exclude unknown {label}")
        elif override is True and not filters.include_unknown:
            unknown_notes.append(f"include unknown {label}")
    if unknown_notes:
        lines.append("Unknown handling: " + "; ".join(unknown_notes))

    if not lines:
        lines.append("None")
    return lines


def _record_grade_callback(
    *,
    qrels_path: Path,
    query_id: str,
    posting_id: int,
    grade: int,
    round_num: int,
    grader: str,
) -> None:
    try:
        append_qrel_row(
            qrels_path,
            query_id=query_id,
            posting_id=posting_id,
            grade=grade,
            round_num=round_num,
            grader=grader,
        )
        st.session_state["last_saved_notice"] = f"Saved grade {grade} for {query_id} / posting #{posting_id}."
        st.session_state["last_save_error"] = None
    except Exception as exc:  # pragma: no cover - surfaced in UI
        st.session_state["last_save_error"] = f"Could not save grade: {exc}"


def _render_grade_buttons(
    *,
    qrels_path: Path,
    query_id: str,
    posting_id: int,
    round_num: int,
    grader: str,
) -> None:
    cols = st.columns(4)
    for idx, (grade, label, help_text) in enumerate(GRADE_DEFINITIONS):
        with cols[idx]:
            st.button(
                f"{grade} — {label}",
                key=f"grade_btn_{grade}",
                help=help_text,
                shortcut=str(grade),
                width="stretch",
                disabled=not bool(grader.strip()),
                on_click=_record_grade_callback,
                kwargs={
                    "qrels_path": qrels_path,
                    "query_id": query_id,
                    "posting_id": posting_id,
                    "grade": grade,
                    "round_num": round_num,
                    "grader": grader,
                },
            )
    st.caption("Press keys 0–3 or click a button to record your grade and move to the next posting.")


def _render_query_and_posting(query: EvalQuery, posting: PostingView, *, progress_caption: str) -> None:
    query_col, posting_col = st.columns([2, 3], gap="medium")
    with query_col, st.container(border=True):
        st.subheader(f"Query {query.id} ({query.kind})")
        st.markdown("**Intent**")
        st.text(format_query_intent(query), width="stretch")
        st.markdown("**Notes**")
        st.text(query.notes if query.notes else "None", width="stretch")
        if query.profile is not None:
            with st.expander("Seeker profile (query constraints)", expanded=True):
                for line in format_persona_constraints(query.profile):
                    st.text(line, width="stretch")
        if query.filters is not None:
            with st.expander("Query filters", expanded=True):
                for line in format_query_filters(query.filters):
                    st.text(line, width="stretch")

    with posting_col, st.container(border=True):
        st.caption(progress_caption)
        st.markdown("**Original posting**")
        st.text(f"Title: {posting.title}", width="stretch")
        st.text(f"Company: {posting.company}", width="stretch")
        st.text(f"Location: {posting.location_raw if posting.location_raw else 'not stated'}", width="stretch")
        st.markdown("**Original posting text**")
        st.text(posting.description, width="stretch")


def read_extraction_labels_if_exists(labels_path: Path) -> list[ExtractionLabel]:
    """Load existing extraction labels if `labels_path` exists and is non-empty; return [] otherwise."""
    if not labels_path.is_file():
        return []
    if labels_path.stat().st_size == 0 or not labels_path.read_text(encoding="utf-8").strip():
        return []
    return load_extraction_labels(labels_path)


def order_extraction_postings(
    *,
    posting_ids: Sequence[int],
    existing_labels: Sequence[ExtractionLabel],
    seed: int,
) -> tuple[list[int], int, int]:
    """Return `(remaining_posting_ids, total_postings, labelled_count)` in deterministic session order."""
    unique_ids = sorted(set(posting_ids))
    if not unique_ids:
        return [], 0, 0
    rng = _deterministic_rng("extraction", seed)
    perm = rng.permutation(len(unique_ids))
    shuffled_ids = [unique_ids[int(idx)] for idx in perm]
    done_ids = {entry.posting_id for entry in existing_labels}
    remaining = [pid for pid in shuffled_ids if pid not in done_ids]
    done_count = len(unique_ids) - len(remaining)
    return remaining, len(unique_ids), done_count


def _split_csv_text(raw: str) -> list[str] | None:
    parts = [part.strip() for part in raw.split(",") if part.strip()]
    return parts or None


def _parse_optional_int(raw: str, *, field_name: str) -> int | None:
    cleaned = raw.strip()
    if not cleaned:
        return None
    try:
        return int(cleaned)
    except ValueError as exc:
        raise ValueError(f"{field_name} must be a whole number (got {raw!r})") from exc


def append_extraction_label_row(
    labels_path: Path,
    *,
    posting_id: int,
    title_norm: str | None = None,
    role_family: str | None = None,
    seniority: str | None = None,
    min_years: int | None = None,
    remote_type: str | None = None,
    countries: list[str] | None = None,
    cities: list[str] | None = None,
    eligible_countries: list[str] | None = None,
    salary_min_inr: int | None = None,
    salary_max_inr: int | None = None,
    visa_sponsorship: str | None = None,
    skills: list[str] | None = None,
    grader: str = DEFAULT_GRADER,
    labelled_at: datetime | None = None,
) -> ExtractionLabel:
    """Validate and append one hand-labelled extraction JSONL row to `labels_path`."""
    cleaned_grader = grader.strip()
    if not cleaned_grader:
        raise ValueError("grader must be non-empty")

    ts = (labelled_at or datetime.now(UTC)).astimezone(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z")
    entry = ExtractionLabel.model_validate(
        {
            "posting_id": posting_id,
            "title_norm": title_norm,
            "role_family": role_family,
            "seniority": None if seniority in (None, "", "unknown") else seniority,
            "min_years": min_years,
            "remote_type": None if remote_type in (None, "", "unknown") else remote_type,
            "countries": countries,
            "cities": cities,
            "eligible_countries": eligible_countries,
            "salary_min_inr": salary_min_inr,
            "salary_max_inr": salary_max_inr,
            "visa_sponsorship": None if visa_sponsorship in (None, "", "unknown") else visa_sponsorship,
            "skills": list(skills or ()),
            "labelled_at": ts,
            "grader": cleaned_grader,
        }
    )

    labels_path.parent.mkdir(parents=True, exist_ok=True)
    with labels_path.open("a", encoding="utf-8") as handle:
        handle.write(entry.model_dump_json() + "\n")
        handle.flush()
    return entry


def _render_extraction_mode(
    *,
    config: AppConfig,
    postings_by_id: dict[int, PostingView],
    seed: int,
    grader: str,
) -> None:
    """Render extraction-labelling mode showing original posting text only."""
    try:
        existing_labels = read_extraction_labels_if_exists(config.extraction_labels_path)
    except (ValueError, json.JSONDecodeError) as exc:
        st.error(f"Could not read extraction labels file {config.extraction_labels_path}: {exc}")
        st.stop()
        return

    remaining_ids, total_postings, done_count = order_extraction_postings(
        posting_ids=list(postings_by_id.keys()),
        existing_labels=existing_labels,
        seed=seed,
    )

    with st.sidebar:
        st.divider()
        st.metric("Extraction progress", f"{done_count} / {total_postings}")
        if total_postings > 0:
            st.progress(done_count / total_postings)

    if total_postings == 0:
        st.info("No postings loaded to label.")
        return
    if not remaining_ids:
        st.success(f"Extraction labelling complete ({done_count} / {total_postings} postings labelled).")
        return

    current_posting_id = remaining_ids[0]
    posting = postings_by_id[current_posting_id]

    posting_col, form_col = st.columns([3, 2], gap="medium")
    with posting_col, st.container(border=True):
        st.caption(
            f"Extraction item {done_count + 1} of {total_postings} | Posting #{posting.posting_id} | Seed {seed}"
        )
        st.markdown("**Original posting (text only)**")
        st.text(f"Title: {posting.title}", width="stretch")
        st.text(f"Company: {posting.company}", width="stretch")
        st.text(f"Location: {posting.location_raw if posting.location_raw else 'not stated'}", width="stretch")
        st.markdown("**Original posting text**")
        st.text(posting.description, width="stretch")

    with form_col, st.container(border=True):
        st.subheader("Hand extraction labels")
        st.caption("Leave any unstated field blank / unknown.")
        with st.form("extraction_label_form", clear_on_submit=True):
            title_norm_raw = st.text_input("Normalised title (optional)", key="ext_title_norm")
            role_family_raw = st.text_input("Role family (optional)", key="ext_role_family")
            seniority_choice = st.selectbox(
                "Seniority",
                options=["unknown", "intern", "entry", "mid", "senior", "staff_plus", "manager"],
                key="ext_seniority",
            )
            min_years_raw = st.text_input("Minimum years (optional integer)", key="ext_min_years")
            remote_choice = st.selectbox(
                "Remote type",
                options=["unknown", "remote", "hybrid", "onsite"],
                key="ext_remote_type",
            )
            countries_raw = st.text_input("Countries (comma-separated ISO-2, e.g. IN, US)", key="ext_countries")
            cities_raw = st.text_input("Cities (comma-separated)", key="ext_cities")
            eligible_raw = st.text_input(
                "Eligible countries (comma-separated ISO-2 or *)",
                key="ext_eligible_countries",
            )
            salary_min_raw = st.text_input("Annual salary min (INR, optional)", key="ext_salary_min_inr")
            salary_max_raw = st.text_input("Annual salary max (INR, optional)", key="ext_salary_max_inr")
            visa_choice = st.selectbox(
                "Visa sponsorship",
                options=["unknown", "yes", "no"],
                key="ext_visa",
            )
            skills_raw = st.text_input("Skills (comma-separated)", key="ext_skills")

            submitted = st.form_submit_button(
                "Save extraction label",
                disabled=not bool(grader.strip()),
                width="stretch",
            )

        if submitted:
            try:
                append_extraction_label_row(
                    config.extraction_labels_path,
                    posting_id=posting.posting_id,
                    title_norm=title_norm_raw.strip() or None,
                    role_family=role_family_raw.strip() or None,
                    seniority=seniority_choice,
                    min_years=_parse_optional_int(min_years_raw, field_name="Minimum years"),
                    remote_type=remote_choice,
                    countries=_split_csv_text(countries_raw),
                    cities=_split_csv_text(cities_raw),
                    eligible_countries=_split_csv_text(eligible_raw),
                    salary_min_inr=_parse_optional_int(salary_min_raw, field_name="Salary min INR"),
                    salary_max_inr=_parse_optional_int(salary_max_raw, field_name="Salary max INR"),
                    visa_sponsorship=visa_choice,
                    skills=_split_csv_text(skills_raw) or [],
                    grader=grader,
                )
            except (ValidationError, ValueError) as exc:
                st.error(f"Could not save extraction label: {exc}")
            else:
                st.session_state["last_saved_notice"] = f"Saved extraction label for posting #{posting.posting_id}."
                st.session_state["last_save_error"] = None
                st.rerun()


def _ensure_session_seed(config: AppConfig, *, grader: str, mode: LabelMode) -> int:
    if config.seed is not None and st.session_state.get("session_seed_override") != config.seed:
        st.session_state["session_seed"] = config.seed
        st.session_state["session_seed_override"] = config.seed
    elif "session_seed" not in st.session_state:
        st.session_state["session_seed"] = generate_session_seed()

    seed = int(st.session_state["session_seed"])
    log_path = config.session_log_path or default_session_log_path(
        config.qrels_path,
        mode=mode,
        extraction_labels_path=config.extraction_labels_path,
    )
    target_path = config.extraction_labels_path if mode == "extraction" else config.qrels_path
    logged_marker = (seed, mode, str(target_path), str(log_path))
    if st.session_state.get("logged_session_marker") != logged_marker:
        record_session_seed(
            log_path,
            seed=seed,
            mode=mode,
            grader=grader,
            qrels_path=target_path,
        )
        st.session_state["logged_session_marker"] = logged_marker
    return seed


def main() -> None:
    """Render the Streamlit blind relevance-labelling application."""
    st.set_page_config(page_title="JobMatch Blind Labelling", layout="wide")
    st.title("JobMatch Blind Labelling")

    overrides_raw = st.session_state.get(_CONFIG_OVERRIDE_KEY)
    overrides = overrides_raw if isinstance(overrides_raw, dict) else None
    try:
        config = resolve_app_config(overrides=overrides)
    except (ValidationError, ValueError) as exc:
        st.error(f"Invalid labelling app configuration: {exc}")
        st.stop()
        return

    try:
        postings_by_id, is_synthetic = load_posting_views(
            snapshot_path=config.snapshot_path,
            manifest_path=config.manifest_path,
            postings_path=config.postings_path,
        )
    except (FileNotFoundError, SnapshotIntegrityError, ValueError, json.JSONDecodeError) as exc:
        st.error(f"Could not load corpus postings: {exc}")
        st.stop()
        return

    if is_synthetic:
        st.warning("SYNTHETIC smoke data — made-up postings for harness testing only.")

    mode_labels: dict[LabelMode, str] = {
        "label": "Label (Round 1)",
        "regrade": "Regrade (Round 2, 10% blind)",
        "extraction": "Extraction (posting text only)",
    }

    with st.sidebar:
        st.header("Session")
        mode_options: tuple[LabelMode, ...] = ("label", "regrade", "extraction")
        default_mode_index = mode_options.index(config.mode)
        selected_mode = st.radio(
            "Mode",
            options=list(mode_options),
            index=default_mode_index,
            format_func=lambda m: mode_labels[m],
            key="label_mode_radio",
        )
        mode: LabelMode = selected_mode

        grader = st.text_input(
            "Grader",
            value=str(st.session_state.get("grader_name") or config.grader),
            key="grader_name_input",
        )
        st.session_state["grader_name"] = grader
        if not grader.strip():
            st.error("Enter a grader name before recording labels.")

        seed = _ensure_session_seed(config, grader=grader, mode=mode)
        st.text(f"Recorded seed: {seed}")
        if config.seed is None and st.button("New random seed", key="new_seed_btn"):
            st.session_state["session_seed"] = generate_session_seed()
            st.rerun()

        if mode == "extraction":
            st.text(f"Labels file: {config.extraction_labels_path.name}")
            st.divider()
            st.caption("Extraction mode shows original posting text only. Leave unstated fields blank or unknown.")
        else:
            st.text(f"Qrels file: {config.qrels_path.name}")
            st.divider()
            st.markdown("**Grade guide (docs/LABELLING.md)**")
            for grade_num, grade_name, grade_desc in GRADE_DEFINITIONS:
                st.caption(f"{grade_num} — {grade_name}: {grade_desc}")
            st.caption("Hard blocker = 0. Missing info is not a mismatch.")

    if st.session_state.get("last_save_error"):
        st.error(str(st.session_state["last_save_error"]))
    elif st.session_state.get("last_saved_notice"):
        st.toast(str(st.session_state["last_saved_notice"]))

    if mode == "extraction":
        _render_extraction_mode(
            config=config,
            postings_by_id=postings_by_id,
            seed=seed,
            grader=grader,
        )
        return

    try:
        queries = load_queries(config.queries_path, split="all")
    except (MissingQueriesError, ValueError) as exc:
        st.error(str(exc))
        st.stop()
        return

    queries_by_id = {q.id: q for q in queries}

    try:
        qrels = read_qrels_if_exists(config.qrels_path)
    except (MissingQrelsError, ValueError) as exc:
        st.error(f"Could not read qrels file {config.qrels_path}: {exc}")
        st.stop()
        return

    if mode == "regrade":
        regrade_sample_path = config.regrade_sample_path or default_regrade_sample_path(config.qrels_path)
        try:
            remaining_pairs, total_sampled, done_count = resolve_regrade_queue(
                qrels=qrels,
                regrade_sample_path=regrade_sample_path,
                session_seed=seed,
                sample_seed=config.seed,
                fraction=config.regrade_fraction,
                available_query_ids=set(queries_by_id.keys()),
                available_posting_ids=set(postings_by_id.keys()),
            )
        except (ValueError, json.JSONDecodeError) as exc:
            st.error(f"Could not load regrade sample {regrade_sample_path}: {exc}")
            st.stop()
            return
        with st.sidebar:
            st.divider()
            st.metric("Regrade progress", f"{done_count} / {total_sampled}")
            if total_sampled > 0:
                st.progress(done_count / total_sampled)

        if total_sampled == 0:
            st.info("No round-1 judged pairs found in qrels yet; nothing to regrade.")
            return
        if not remaining_pairs:
            st.success(f"Blind 10% regrade complete ({done_count} / {total_sampled} pairs graded in round 2).")
            return

        current_pair = remaining_pairs[0]
        query = queries_by_id[current_pair.query_id]
        posting = postings_by_id[current_pair.posting_id]
        _render_grade_buttons(
            qrels_path=config.qrels_path,
            query_id=current_pair.query_id,
            posting_id=current_pair.posting_id,
            round_num=2,
            grader=grader,
        )
        _render_query_and_posting(
            query,
            posting,
            progress_caption=(
                f"Regrade item {done_count + 1} of {total_sampled} | Posting #{posting.posting_id} | Round 2 (blind)"
            ),
        )
        return

    try:
        pool_entries = read_pool_file(config.pool_path)
    except (FileNotFoundError, ValueError, json.JSONDecodeError) as exc:
        st.error(
            f"Pool file missing or unreadable ({config.pool_path}): {exc}. "
            "Run `uv run jobmatch eval pool` to build blind pools first."
        )
        st.stop()
        return

    available_pool = [
        entry for entry in pool_entries if entry.query_id in queries_by_id and entry.posting_id in postings_by_id
    ]
    if not available_pool:
        st.info("No matching (query_id, posting_id) pairs found between the pool, queries, and postings.")
        return

    query_stats: dict[str, tuple[list[int], int, int]] = {}
    for q in queries:
        query_stats[q.id] = order_query_pool(
            query_id=q.id,
            pool_entries=available_pool,
            qrels=qrels,
            seed=seed,
        )

    queries_with_pool = [q for q in queries if query_stats[q.id][1] > 0]
    if not queries_with_pool:
        st.info("Pool contains no entries for the loaded queries.")
        return

    default_qid = select_initial_query_id(queries_with_pool, available_pool, qrels, seed)
    query_ids = [q.id for q in queries_with_pool]
    if st.session_state.get("selected_query_id") not in query_ids and default_qid is not None:
        st.session_state["selected_query_id"] = default_qid

    with st.sidebar:
        st.divider()
        selected_qid = st.selectbox(
            "Query",
            options=query_ids,
            format_func=lambda qid: f"{qid} ({query_stats[qid][2]}/{query_stats[qid][1]} done)",
            key="selected_query_id",
        )
        q_remaining, q_total, q_done = query_stats[selected_qid]
        st.metric("Query progress", f"{q_done} / {q_total}")
        if q_total > 0:
            st.progress(q_done / q_total)

    active_query = queries_by_id[selected_qid]
    remaining_ids, total_in_pool, done_in_query = query_stats[selected_qid]

    if not remaining_ids:
        unfinished = [qid for qid in query_ids if query_stats[qid][0]]
        if not unfinished:
            st.success("All queries in the pool are completely labelled.")
        else:
            st.success(f"Query {selected_qid} is complete ({done_in_query} / {total_in_pool}).")
            st.info(f"Next unfinished query: {unfinished[0]} (select it in the sidebar).")
        return

    current_posting_id = remaining_ids[0]
    posting = postings_by_id[current_posting_id]
    _render_grade_buttons(
        qrels_path=config.qrels_path,
        query_id=active_query.id,
        posting_id=current_posting_id,
        round_num=1,
        grader=grader,
    )
    _render_query_and_posting(
        active_query,
        posting,
        progress_caption=(f"Item {done_in_query + 1} of {total_in_pool} | Posting #{posting.posting_id} | Seed {seed}"),
    )


if __name__ == "__main__":
    main()
