"""Pydantic models for structured posting extraction and field precedence."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from jobmatch.models.posting import RemoteType

Seniority = Literal["intern", "entry", "mid", "senior", "staff_plus", "manager"]
VisaSponsorship = Literal["yes", "no"]
ExtractionOrigin = Literal["source", "llm", "rules"]


def _clean_optional_str(value: object) -> object:
    if isinstance(value, str):
        cleaned = value.strip()
        return cleaned if cleaned else None
    return value


def _clean_country_list(value: list[str] | None, *, allow_wildcard: bool) -> list[str] | None:
    if value is None:
        return None
    seen: set[str] = set()
    cleaned: list[str] = []
    for item in value:
        code = item.strip().upper()
        if not code:
            continue
        if code == "*":
            if not allow_wildcard:
                raise ValueError("Wildcard '*' is only allowed in eligible_countries")
            return ["*"]
        if len(code) != 2 or not code.isalpha():
            raise ValueError(f"Country code must be ISO 3166-1 alpha-2, got {item!r}")
        if code not in seen:
            seen.add(code)
            cleaned.append(code)
    return cleaned or None


def _clean_text_list(value: list[str] | None) -> list[str] | None:
    if value is None:
        return None
    seen: set[str] = set()
    cleaned: list[str] = []
    for item in value:
        text = " ".join(item.split()).strip()
        if not text:
            continue
        key = text.casefold()
        if key not in seen:
            seen.add(key)
            cleaned.append(text)
    return cleaned or None


class SalaryExtraction(BaseModel):
    """Extracted salary bounds in annual INR alongside original text and unit metadata."""

    model_config = ConfigDict(extra="forbid")

    min_inr: int | None = Field(default=None, ge=0)
    max_inr: int | None = Field(default=None, ge=0)
    original_text: str | None = None
    currency: str | None = None
    period: str | None = None
    raw_min: float | None = Field(default=None, ge=0.0)
    raw_max: float | None = Field(default=None, ge=0.0)

    @field_validator("original_text", "currency", "period", mode="before")
    @classmethod
    def _clean_strings(cls, value: object) -> object:
        return _clean_optional_str(value)

    @model_validator(mode="after")
    def _validate_bounds(self) -> SalaryExtraction:
        if self.min_inr is not None and self.max_inr is not None and self.min_inr > self.max_inr:
            raise ValueError("min_inr must be <= max_inr")
        if self.raw_min is not None and self.raw_max is not None and self.raw_min > self.raw_max:
            raise ValueError("raw_min must be <= raw_max")
        return self


class ExtractedFields(BaseModel):
    """Structured filter fields extracted from a job posting (NULL/None means unknown)."""

    model_config = ConfigDict(extra="forbid")

    title_norm: str | None = None
    role_family: str | None = None
    seniority: Seniority | None = None
    min_years: int | None = Field(default=None, ge=0, le=50)
    remote_type: RemoteType | None = None
    countries: list[str] | None = None
    cities: list[str] | None = None
    eligible_countries: list[str] | None = None
    salary_min_inr: int | None = Field(default=None, ge=0)
    salary_max_inr: int | None = Field(default=None, ge=0)
    salary_text: str | None = None
    salary_currency: str | None = None
    salary_period: str | None = None
    visa_sponsorship: VisaSponsorship | None = None
    skills: list[str] = Field(default_factory=list)

    @field_validator(
        "title_norm",
        "role_family",
        "salary_text",
        "salary_currency",
        "salary_period",
        mode="before",
    )
    @classmethod
    def _clean_text_fields(cls, value: object) -> object:
        return _clean_optional_str(value)

    @field_validator("countries")
    @classmethod
    def _validate_countries(cls, value: list[str] | None) -> list[str] | None:
        return _clean_country_list(value, allow_wildcard=False)

    @field_validator("eligible_countries")
    @classmethod
    def _validate_eligible_countries(cls, value: list[str] | None) -> list[str] | None:
        return _clean_country_list(value, allow_wildcard=True)

    @field_validator("cities")
    @classmethod
    def _validate_cities(cls, value: list[str] | None) -> list[str] | None:
        return _clean_text_list(value)

    @field_validator("skills")
    @classmethod
    def _validate_skills(cls, value: list[str]) -> list[str]:
        cleaned = _clean_text_list(value)
        return cleaned if cleaned is not None else []

    @model_validator(mode="after")
    def _validate_salary_range(self) -> ExtractedFields:
        if (
            self.salary_min_inr is not None
            and self.salary_max_inr is not None
            and self.salary_min_inr > self.salary_max_inr
        ):
            raise ValueError("salary_min_inr must be <= salary_max_inr")
        return self


class MergeResult(BaseModel):
    """Merged filter fields together with per-field provenance (source, llm, or rules)."""

    model_config = ConfigDict(extra="forbid")

    fields: ExtractedFields
    provenance: dict[str, ExtractionOrigin]
