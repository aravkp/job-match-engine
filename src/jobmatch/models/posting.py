"""Pydantic boundary models for raw and normalised job postings."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Literal
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, field_validator

SourceKind = Literal["greenhouse", "ashby", "lever", "hn", "smartrecruiters", "recruitee", "jobicy"]
RemoteType = Literal["remote", "hybrid", "onsite"]


def _validate_http_url(value: str) -> str:
    cleaned = value.strip()
    parts = urlsplit(cleaned)
    if parts.scheme not in {"http", "https"} or not parts.netloc:
        raise ValueError("URL must be an http or https URL with a host")
    return cleaned


def _validate_non_empty_text(value: str, field_name: str) -> str:
    cleaned = value.strip()
    if not cleaned:
        raise ValueError(f"{field_name} must not be empty")
    return cleaned


def _normalize_optional_text(value: object) -> object:
    if isinstance(value, str):
        cleaned = value.strip()
        return cleaned if cleaned else None
    return value


def _ensure_utc(value: datetime | None) -> datetime | None:
    if value is None:
        return None
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("posted_at must be timezone-aware (UTC)")
    return value.astimezone(UTC)


class RawPosting(BaseModel):
    """Un-normalised posting produced by a source adapter at the ingestion boundary."""

    model_config = ConfigDict(extra="forbid")

    external_id: str
    url: str
    apply_url: str | None = None
    title: str
    company: str
    location: str | None = None
    description: str
    pay: str | None = None
    posted_at: datetime | None = None
    source_kind: SourceKind | None = None
    remote_type: RemoteType | None = None

    @field_validator("external_id")
    @classmethod
    def _validate_external_id(cls, value: str) -> str:
        return _validate_non_empty_text(value, "external_id")

    @field_validator("title")
    @classmethod
    def _validate_title(cls, value: str) -> str:
        return _validate_non_empty_text(value, "title")

    @field_validator("company")
    @classmethod
    def _validate_company(cls, value: str) -> str:
        return _validate_non_empty_text(value, "company")

    @field_validator("url")
    @classmethod
    def _validate_url(cls, value: str) -> str:
        return _validate_http_url(value)

    @field_validator("apply_url", mode="before")
    @classmethod
    def _clean_apply_url(cls, value: object) -> object:
        return _normalize_optional_text(value)

    @field_validator("apply_url")
    @classmethod
    def _validate_apply_url(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return _validate_http_url(value)

    @field_validator("location", "pay", mode="before")
    @classmethod
    def _clean_optional_text(cls, value: object) -> object:
        return _normalize_optional_text(value)

    @field_validator("posted_at")
    @classmethod
    def _validate_posted_at(cls, value: datetime | None) -> datetime | None:
        return _ensure_utc(value)


class NormalizedPosting(BaseModel):
    """Normalised, redacted, content-hashed posting ready for storage and queuing."""

    model_config = ConfigDict(extra="forbid", ser_json_bytes="hex")

    external_id: str = Field(min_length=1)
    url: str
    apply_url: str | None = None
    title: str = Field(min_length=1)
    company: str = Field(min_length=1)
    company_norm: str = Field(min_length=1)
    location_raw: str | None = None
    description: str
    pay: str | None = None
    posted_at: datetime | None = None
    source_kind: SourceKind | None = None
    remote_type: RemoteType | None = None
    content_hash: bytes

    @field_validator("url")
    @classmethod
    def _validate_url(cls, value: str) -> str:
        return _validate_http_url(value)

    @field_validator("apply_url")
    @classmethod
    def _validate_apply_url(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return _validate_http_url(value)

    @field_validator("posted_at")
    @classmethod
    def _validate_posted_at(cls, value: datetime | None) -> datetime | None:
        return _ensure_utc(value)

    @field_validator("content_hash")
    @classmethod
    def _validate_content_hash(cls, value: bytes) -> bytes:
        if len(value) != 32:
            raise ValueError("content_hash must be a 32-byte SHA-256 digest")
        return value

    @property
    def content_hash_hex(self) -> str:
        """Return the hexadecimal representation of the SHA-256 content hash."""
        return self.content_hash.hex()
