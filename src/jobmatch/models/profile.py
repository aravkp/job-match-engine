"""Pydantic models for user search profiles and location preferences."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, field_validator

from jobmatch.extraction.skills import canonicalize_skill
from jobmatch.models.extraction import Seniority, _clean_country_list, _clean_optional_str, _clean_text_list

MAX_SALARY_INR = 10**15  # far above any real salary, well inside Postgres bigint


class ProfileLocations(BaseModel):
    """Preferred work countries, cities, and remote willingness."""

    model_config = ConfigDict(extra="forbid")

    countries: list[str] = Field(default_factory=list)
    cities: list[str] = Field(default_factory=list)
    remote_ok: bool = False

    @field_validator("countries")
    @classmethod
    def _validate_countries(cls, value: list[str]) -> list[str]:
        cleaned = _clean_country_list(value, allow_wildcard=False)
        return cleaned if cleaned is not None else []

    @field_validator("cities")
    @classmethod
    def _validate_cities(cls, value: list[str]) -> list[str]:
        cleaned = _clean_text_list(value)
        return cleaned if cleaned is not None else []


class Profile(BaseModel):
    """Structured job seeker profile (stored without PII or raw resume text)."""

    model_config = ConfigDict(extra="forbid")

    skills: list[str] = Field(default_factory=list)
    years_experience: int | None = Field(default=None, ge=0, le=50)
    seniority: list[Seniority] = Field(default_factory=list)
    locations: ProfileLocations = Field(default_factory=ProfileLocations)
    min_salary_inr: int | None = Field(default=None, ge=0, le=MAX_SALARY_INR)
    target_role: str | None = None
    apply_from: str | None = None

    @field_validator("skills")
    @classmethod
    def _normalize_skills(cls, value: list[str]) -> list[str]:
        seen: set[str] = set()
        normalized: list[str] = []
        for item in value:
            collapsed = " ".join(item.split()).strip()
            if not collapsed:
                continue
            canonical = canonicalize_skill(collapsed) or collapsed.casefold()
            if canonical not in seen:
                seen.add(canonical)
                normalized.append(canonical)
        return normalized

    @field_validator("seniority")
    @classmethod
    def _dedup_seniority(cls, value: list[Seniority]) -> list[Seniority]:
        seen: set[Seniority] = set()
        deduped: list[Seniority] = []
        for item in value:
            if item not in seen:
                seen.add(item)
                deduped.append(item)
        return deduped

    @field_validator("target_role", mode="before")
    @classmethod
    def _clean_target_role(cls, value: object) -> object:
        return _clean_optional_str(value)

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
