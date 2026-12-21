"""Pydantic request and response schemas for the HTTP API."""

from __future__ import annotations

from datetime import datetime
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator

from jobmatch.ingest.dedup import DedupRunSummary
from jobmatch.ingest.expire import SourceRunStatus
from jobmatch.models.extraction import Seniority, VisaSponsorship
from jobmatch.models.posting import RemoteType, SourceKind
from jobmatch.models.profile import Profile
from jobmatch.models.search import Filters, SearchResult
from jobmatch.profile.feedback import FeedbackKind


class CreateUserRequest(BaseModel):
    """Payload for POST /v1/users account sign-up."""

    model_config = ConfigDict(extra="forbid")

    is_adult: bool
    consent_version: str = Field(min_length=1, max_length=64)

    @field_validator("consent_version")
    @classmethod
    def _strip_consent_version(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("consent_version must not be empty")
        return cleaned


class CreateUserResponse(BaseModel):
    """Response returned once on POST /v1/users; api_key is never stored in plaintext."""

    model_config = ConfigDict(extra="forbid")

    user_id: UUID
    api_key: str
    consent_version: str
    consent_at: datetime
    is_adult: bool
    agent_enabled: bool


class HealthResponse(BaseModel):
    """Liveness response for GET /healthz."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["ok"] = "ok"


class ComponentStatus(BaseModel):
    """Health status of one dependency checked by /readyz."""

    model_config = ConfigDict(extra="forbid")

    ok: bool
    detail: str | None = None
    model: str | None = None


class IngestReadinessStatus(BaseModel):
    """Last successful ingestion status and age checked by /readyz."""

    model_config = ConfigDict(extra="forbid")

    ok: bool
    status: Literal["ok", "never_run", "stale", "unknown"]
    last_ingest_at: datetime | None = None
    last_ingest_age_seconds: float | None = None
    max_age_hours: float


class ReadinessResponse(BaseModel):
    """Readiness payload for GET /readyz."""

    model_config = ConfigDict(extra="forbid")

    ready: bool
    request_id: str | None = None
    database: ComponentStatus
    embedder: ComponentStatus
    last_ingest_at: datetime | None = None
    last_ingest_age_seconds: float | None = None
    ingest: IngestReadinessStatus


class SearchRequest(BaseModel):
    """Request payload for POST /v1/search."""

    model_config = ConfigDict(extra="forbid")

    query: str | None = Field(default=None, max_length=1000)
    use_profile: bool = False
    filters: Filters = Field(default_factory=Filters)
    k: int = Field(default=10, ge=1, le=50)
    debug: bool = False

    @field_validator("query")
    @classmethod
    def _clean_query(cls, value: str | None) -> str | None:
        if value is None:
            return None
        stripped = value.strip()
        return stripped if stripped else None


class SearchApiResponse(BaseModel):
    """Response payload for POST /v1/search."""

    model_config = ConfigDict(extra="forbid")

    search_id: UUID
    results: list[SearchResult] = Field(default_factory=list)
    degraded: list[str] = Field(default_factory=list)
    stage_ms: dict[str, float] = Field(default_factory=dict)


class JobDetail(BaseModel):
    """Stored posting details returned by GET /v1/jobs/{id} and POST /v1/jobs/compare."""

    model_config = ConfigDict(extra="forbid")

    posting_id: int = Field(gt=0)
    title: str
    company: str
    location: str | None = None
    source_url: str
    apply_url: str | None = None
    source_kind: SourceKind | str
    source_name: str
    status: Literal["active", "expired"]
    canonical_id: int | None = None
    posted_at: datetime | None = None
    first_seen_at: datetime
    last_seen_at: datetime
    description: str
    title_norm: str | None = None
    role_family: str | None = None
    seniority: Seniority | None = None
    min_years: int | None = None
    remote_type: RemoteType | None = None
    countries: list[str] | None = None
    cities: list[str] | None = None
    eligible_countries: list[str] | None = None
    salary_min_inr: int | None = None
    salary_max_inr: int | None = None
    visa_sponsorship: VisaSponsorship | None = None
    skills: list[str] = Field(default_factory=list)


class CompareJobsRequest(BaseModel):
    """Request payload for POST /v1/jobs/compare (2-4 distinct posting IDs)."""

    model_config = ConfigDict(extra="forbid")

    ids: list[int] = Field(min_length=2, max_length=4)

    @field_validator("ids")
    @classmethod
    def _validate_ids(cls, value: list[int]) -> list[int]:
        if any(item <= 0 for item in value):
            raise ValueError("All job ids must be positive integers")
        if len(set(value)) != len(value):
            raise ValueError("Provide 2 to 4 distinct job ids")
        return value


class CompareJobsResponse(BaseModel):
    """Side-by-side comparison response for POST /v1/jobs/compare."""

    model_config = ConfigDict(extra="forbid")

    jobs: list[JobDetail]


class AdminIngestResponse(BaseModel):
    """Summary returned by POST /admin/ingest."""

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
    jobs_enqueued_total: int = Field(ge=0)
    dedup_summary: DedupRunSummary | None = None
    lexeme_df_count: int = Field(ge=0)
    expired_embeddings_deleted: int = Field(ge=0)


class AdminSourceRunItem(BaseModel):
    """One source_runs row joined with its source metadata for GET /admin/runs."""

    model_config = ConfigDict(extra="forbid")

    id: int = Field(gt=0)
    source_id: int = Field(gt=0)
    source_kind: str
    board_token: str
    display_name: str
    started_at: datetime
    finished_at: datetime | None = None
    status: SourceRunStatus
    fetched: int = Field(ge=0)
    inserted: int = Field(ge=0)
    changed: int = Field(ge=0)
    expired: int = Field(ge=0)
    expiry_skipped: bool
    error: str | None = None


class AdminRunsResponse(BaseModel):
    """Response returned by GET /admin/runs."""

    model_config = ConfigDict(extra="forbid")

    runs: list[AdminSourceRunItem]


class ProfileResponse(BaseModel):
    """GET/PUT /v1/profile: the saved profile, or null when none is saved."""

    model_config = ConfigDict(extra="forbid")

    profile: Profile | None = None
    updated_at: datetime | None = None


class ResumeDraftResponse(BaseModel):
    """POST /v1/profile/resume: a draft for the user to review. Nothing is stored."""

    model_config = ConfigDict(extra="forbid")

    draft: Profile
    filled: list[str]
    pages_read: int | None = None
    stored: Literal[False] = False


class FeedbackRequest(BaseModel):
    """Request payload for POST /v1/feedback."""

    model_config = ConfigDict(extra="forbid")

    posting_id: int = Field(gt=0)
    kind: FeedbackKind
    search_id: UUID | None = None
    rank: int | None = Field(default=None, ge=1, le=32767)


class FeedbackResponse(BaseModel):
    """Response payload for POST /v1/feedback."""

    model_config = ConfigDict(extra="forbid")

    id: int = Field(gt=0)
    posting_id: int = Field(gt=0)
    kind: FeedbackKind
    search_id: UUID | None = None
    rank: int | None = None
    created_at: datetime
    embedding_updated: bool
