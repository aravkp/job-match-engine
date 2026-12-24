"""SourceAdapter protocol, BoardConfig model, and shared adapter mapping helpers."""

from __future__ import annotations

import math
from collections.abc import Iterable
from datetime import UTC, datetime
from typing import Literal, Protocol, runtime_checkable

from pydantic import AliasChoices, BaseModel, ConfigDict, Field, field_validator

from jobmatch.ingest.http import PoliteHttpClient
from jobmatch.ingest.normalize import html_to_text, normalize_whitespace
from jobmatch.models.posting import RawPosting, RemoteType

BoardRegion = Literal["global", "eu"]


class AdapterPayloadError(ValueError):
    """Raised when an ATS response payload does not match the expected JSON shape."""


class BoardConfig(BaseModel):
    """Configuration for a single job board to be fetched by a SourceAdapter."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    kind: str
    slug: str = Field(validation_alias=AliasChoices("slug", "board_token", "token"))
    name: str
    hires_in_india: bool | None = None
    region: BoardRegion = "global"
    enabled: bool = True
    # Two-letter code. Limits a SmartRecruiters board, which needs one request per posting, to one country.
    country: str | None = Field(default=None, pattern=r"^[a-z]{2}$")

    @field_validator("kind", mode="before")
    @classmethod
    def _normalize_kind(cls, value: object) -> object:
        if isinstance(value, str):
            return value.strip().lower()
        return value

    @field_validator("kind", "slug", "name")
    @classmethod
    def _validate_non_empty(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("BoardConfig text fields must not be empty")
        return cleaned

    @field_validator("region", mode="before")
    @classmethod
    def _normalize_region(cls, value: object) -> object:
        if value is None:
            return "global"
        if isinstance(value, str):
            cleaned = value.strip().lower()
            return cleaned if cleaned else "global"
        return value

    @property
    def board_token(self) -> str:
        """Alias for slug matching the sources.board_token database column."""
        return self.slug

    @property
    def board_key(self) -> str:
        """Canonical unique identifier for one board within an ingestion run."""
        return f"{self.kind}:{self.slug}"


@runtime_checkable
class SourceAdapter(Protocol):
    """Protocol implemented by every job-board source adapter."""

    kind: str

    def fetch_board(self, board: BoardConfig, client: PoliteHttpClient) -> list[RawPosting]:
        """Fetch and convert postings for one board without persisting to Postgres."""
        ...


def parse_iso_datetime_utc(value: object) -> datetime | None:
    """Parse an ISO-8601 timestamp into a UTC datetime, or return None when absent/blank."""
    if value is None or not isinstance(value, str):
        return None
    cleaned = value.strip()
    if not cleaned:
        return None
    dt = datetime.fromisoformat(cleaned)
    if dt.tzinfo is None or dt.utcoffset() is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def parse_timestamp_utc(value: object) -> datetime | None:
    """Parse an epoch (ms or s) or ISO-8601 timestamp into a UTC datetime, or return None."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int | float):
        if not math.isfinite(value):
            return None
        # Lever returns millisecond epochs (~1.7e12); handle seconds cleanly too.
        seconds = value / 1000.0 if abs(value) > 1e11 else float(value)
        return datetime.fromtimestamp(seconds, tz=UTC)
    return parse_iso_datetime_utc(value)


def map_workplace_type(value: object) -> RemoteType | None:
    """Map ATS workplaceType strings onto the canonical RemoteType enum."""
    if not isinstance(value, str):
        return None
    normalized = value.strip().lower().replace("_", "").replace("-", "").replace(" ", "")
    if normalized == "remote":
        return "remote"
    if normalized == "hybrid":
        return "hybrid"
    if normalized == "onsite":
        return "onsite"
    return None


def clean_inline_text(value: object) -> str | None:
    """Convert raw/escaped HTML or text to single-line plain text; return None if blank."""
    if not isinstance(value, str):
        return None
    cleaned = normalize_whitespace(html_to_text(value), preserve_newlines=False)
    return cleaned or None


def clean_block_text(value: object) -> str:
    """Convert raw/escaped HTML or text to multi-line plain text."""
    if not isinstance(value, str):
        return ""
    return normalize_whitespace(html_to_text(value), preserve_newlines=True)


def dedupe_strings(values: Iterable[str | None]) -> list[str]:
    """Strip values, drop blanks, and preserve first-seen order without case duplicates."""
    seen: set[str] = set()
    result: list[str] = []
    for raw in values:
        if raw is None:
            continue
        cleaned = normalize_whitespace(raw, preserve_newlines=False)
        if not cleaned:
            continue
        key = cleaned.casefold()
        if key not in seen:
            seen.add(key)
            result.append(cleaned)
    return result


def _as_finite_number(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    num = float(value)
    return num if math.isfinite(num) else None


def _format_number(value: float) -> str:
    if value.is_integer():
        return str(int(value))
    return f"{value:g}"


def format_salary_range(
    *,
    currency: object = None,
    min_value: object = None,
    max_value: object = None,
    interval: object = None,
) -> str | None:
    """Format structured salary bounds, currency, and interval into a readable pay string."""
    # Boards send 0 when no pay is given, so 0 is not a salary.
    min_num = _as_finite_number(min_value) or None
    max_num = _as_finite_number(max_value) or None
    if min_num is None and max_num is None:
        return None

    if min_num is not None and max_num is not None:
        amount_str = (
            _format_number(min_num) if min_num == max_num else f"{_format_number(min_num)} - {_format_number(max_num)}"
        )
    elif min_num is not None:
        amount_str = _format_number(min_num)
    elif max_num is not None:
        amount_str = f"up to {_format_number(max_num)}"
    else:
        return None

    parts: list[str] = []
    if isinstance(currency, str) and currency.strip():
        parts.append(currency.strip().upper())
    parts.append(amount_str)
    if isinstance(interval, str):
        cleaned_interval = interval.strip()
        if cleaned_interval and cleaned_interval.upper() != "NONE":
            parts.append(f"({cleaned_interval})")
    return " ".join(parts)
