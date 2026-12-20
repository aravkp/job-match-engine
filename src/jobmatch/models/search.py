"""Pydantic models for search filters, stage scores, match features, and results."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from jobmatch.models.extraction import Seniority, _clean_country_list, _clean_optional_str, _clean_text_list
from jobmatch.models.posting import RemoteType
from jobmatch.models.profile import MAX_SALARY_INR

FilterField = Literal["remote_type", "countries", "cities", "seniority", "salary", "apply_from"]


class Filters(BaseModel):
    """Structured hard filters with explicit handling of unknown (NULL) posting columns."""

    model_config = ConfigDict(extra="forbid")

    remote_types: list[RemoteType] | None = None
    countries: list[str] | None = None
    cities: list[str] | None = None
    seniority: list[Seniority] | None = None
    min_salary_inr: int | None = Field(default=None, ge=0, le=MAX_SALARY_INR)
    apply_from: str | None = None

    include_unknown: bool = True
    include_unknown_remote_type: bool | None = None
    include_unknown_countries: bool | None = None
    include_unknown_cities: bool | None = None
    include_unknown_seniority: bool | None = None
    include_unknown_salary: bool | None = None
    include_unknown_apply_from: bool | None = None

    @field_validator("remote_types")
    @classmethod
    def _dedup_remote_types(cls, value: list[RemoteType] | None) -> list[RemoteType] | None:
        if value is None:
            return None
        seen: set[RemoteType] = set()
        deduped: list[RemoteType] = []
        for item in value:
            if item not in seen:
                seen.add(item)
                deduped.append(item)
        return deduped or None

    @field_validator("countries")
    @classmethod
    def _validate_countries(cls, value: list[str] | None) -> list[str] | None:
        return _clean_country_list(value, allow_wildcard=False)

    @field_validator("cities")
    @classmethod
    def _validate_cities(cls, value: list[str] | None) -> list[str] | None:
        return _clean_text_list(value)

    @field_validator("seniority")
    @classmethod
    def _dedup_seniority(cls, value: list[Seniority] | None) -> list[Seniority] | None:
        if value is None:
            return None
        seen: set[Seniority] = set()
        deduped: list[Seniority] = []
        for item in value:
            if item not in seen:
                seen.add(item)
                deduped.append(item)
        return deduped or None

    @field_validator("apply_from", mode="before")
    @classmethod
    def _clean_apply_from(cls, value: object) -> object:
        return _clean_optional_str(value)

    @field_validator("apply_from")
    @classmethod
    def _validate_apply_from(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = _clean_country_list([value], allow_wildcard=False)
        return cleaned[0] if cleaned else None

    def allows_unknown(self, field: FilterField) -> bool:
        """Return whether postings with an unknown (NULL) value for `field` are included."""
        override_map: dict[FilterField, bool | None] = {
            "remote_type": self.include_unknown_remote_type,
            "countries": self.include_unknown_countries,
            "cities": self.include_unknown_cities,
            "seniority": self.include_unknown_seniority,
            "salary": self.include_unknown_salary,
            "apply_from": self.include_unknown_apply_from,
        }
        override = override_map[field]
        return self.include_unknown if override is None else override


class RetrieverHit(BaseModel):
    """Single candidate returned by full-text or vector retrieval."""

    model_config = ConfigDict(extra="forbid")

    posting_id: int = Field(gt=0)
    score: float
    rank: int = Field(ge=1)


class StageScores(BaseModel):
    """Per-stage retrieval and ranking scores, included only when debug=True."""

    model_config = ConfigDict(extra="forbid")

    fulltext_score: float | None = None
    fulltext_rank: int | None = Field(default=None, ge=1)
    vector_score: float | None = None
    vector_rank: int | None = Field(default=None, ge=1)
    rrf_score: float
    rrf_rank: int = Field(ge=1)
    rerank_score: float | None = None
    rerank_rank: int | None = Field(default=None, ge=1)


class MatchFeatures(BaseModel):
    """Deterministic features computed for one candidate posting."""

    model_config = ConfigDict(extra="forbid")

    matched_skills: list[str] = Field(default_factory=list)
    skill_overlap_count: int = Field(default=0, ge=0)
    skill_overlap_ratio: float | None = Field(default=None, ge=0.0, le=1.0)
    posting_min_years: int | None = Field(default=None, ge=0)
    user_years: int | None = Field(default=None, ge=0)
    years_gap: int | None = None
    posting_seniority: Seniority | None = None
    seniority_match: bool | None = None
    posting_remote_type: RemoteType | None = None
    remote_match: bool | None = None
    location_match: bool | None = None
    eligibility_match: bool | None = None
    salary_match: bool | None = None
    not_stated: list[str] = Field(default_factory=list)


class SearchResult(BaseModel):
    """Single ranked job result returned by `search/service.py`."""

    model_config = ConfigDict(extra="forbid")

    posting_id: int = Field(gt=0)
    title: str
    company: str
    location: str | None = None
    source_url: str
    apply_url: str | None = None
    remote_type: RemoteType | None = None
    seniority: Seniority | None = None
    min_years: int | None = None
    salary_min_inr: int | None = None
    salary_max_inr: int | None = None
    skills: list[str] = Field(default_factory=list)
    posted_at: datetime | None = None
    not_stated: list[str] = Field(default_factory=list)
    reasons: list[str] = Field(default_factory=list)
    features: MatchFeatures
    stage_scores: StageScores | None = None


class SearchResponse(BaseModel):
    """Complete search output from `search/service.py`."""

    model_config = ConfigDict(extra="forbid")

    results: list[SearchResult] = Field(default_factory=list)
    degraded: list[str] = Field(default_factory=list)
    stage_ms: dict[str, float] = Field(default_factory=dict)
    effective_query: str
