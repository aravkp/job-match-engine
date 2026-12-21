"""Deterministic match feature computation and reason formatting (no LLM)."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field

from jobmatch.extraction.skills import canonicalize_skill, format_skill_display
from jobmatch.models.extraction import Seniority
from jobmatch.models.posting import RemoteType
from jobmatch.models.profile import Profile
from jobmatch.models.search import Filters, MatchFeatures


class PostingRecord(BaseModel):
    """Stored posting row hydrated from Postgres for feature calculation and SearchResult output."""

    model_config = ConfigDict(extra="forbid")

    posting_id: int = Field(gt=0)
    title: str
    company: str
    location: str | None = None
    source_url: str
    apply_url: str | None = None
    remote_type: RemoteType | None = None
    countries: list[str] | None = None
    cities: list[str] | None = None
    eligible_countries: list[str] | None = None
    seniority: Seniority | None = None
    min_years: int | None = None
    salary_min_inr: int | None = None
    salary_max_inr: int | None = None
    skills: list[str] = Field(default_factory=list)
    posted_at: datetime | None = None


def _norm_skill_key(raw: str) -> str:
    return canonicalize_skill(raw) or " ".join(raw.strip().casefold().split())


def _collect_target_skills(query_skills: Sequence[str], profile: Profile | None) -> list[str]:
    ordered: list[str] = []
    seen: set[str] = set()
    sources = [*(profile.skills if profile is not None else ()), *query_skills]
    for skill in sources:
        key = _norm_skill_key(skill)
        if key and key not in seen:
            seen.add(key)
            ordered.append(key)
    return ordered


def _compute_location_match(
    posting: PostingRecord,
    *,
    target_countries: Sequence[str],
    target_cities: Sequence[str],
) -> bool | None:
    if not target_countries and not target_cities:
        return None
    checks: list[bool] = []
    if target_countries:
        if not posting.countries:
            return None
        posting_countries = {c.upper() for c in posting.countries}
        checks.append(any(c.upper() in posting_countries for c in target_countries))
    if target_cities:
        if not posting.cities:
            return None
        posting_cities = {c.casefold() for c in posting.cities}
        checks.append(any(c.casefold() in posting_cities for c in target_cities))
    return all(checks) if checks else None


def _compute_not_stated(posting: PostingRecord) -> list[str]:
    unknown: list[str] = []
    if posting.remote_type is None:
        unknown.append("remote_type")
    if not posting.countries:
        unknown.append("countries")
    if not posting.cities:
        unknown.append("cities")
    if posting.seniority is None:
        unknown.append("seniority")
    if posting.min_years is None:
        unknown.append("min_years")
    if posting.salary_min_inr is None and posting.salary_max_inr is None:
        unknown.append("salary")
    if not posting.eligible_countries:
        unknown.append("eligible_countries")
    return unknown


def compute_match_features(
    posting: PostingRecord,
    *,
    query_skills: Sequence[str] = (),
    profile: Profile | None = None,
    filters: Filters | None = None,
) -> MatchFeatures:
    """Compute structured match features solely from stored posting columns, query skills, profile, and filters."""
    target_skills = _collect_target_skills(query_skills, profile)
    posting_skill_keys = {_norm_skill_key(skill) for skill in posting.skills}
    matched_skills = [skill for skill in target_skills if skill in posting_skill_keys]
    overlap_ratio = (len(matched_skills) / len(target_skills)) if target_skills else None

    user_years = profile.years_experience if profile is not None else None
    years_gap = (posting.min_years - user_years) if (posting.min_years is not None and user_years is not None) else None

    requested_seniority: list[Seniority] = []
    if filters is not None and filters.seniority:
        requested_seniority = list(filters.seniority)
    elif profile is not None and profile.seniority:
        requested_seniority = list(profile.seniority)
    seniority_match: bool | None = None
    if requested_seniority and posting.seniority is not None:
        seniority_match = posting.seniority in requested_seniority

    requested_remote: list[RemoteType] = []
    if filters is not None and filters.remote_types:
        requested_remote = list(filters.remote_types)
    elif profile is not None and profile.locations.remote_ok:
        requested_remote = ["remote"]
    remote_match: bool | None = None
    if requested_remote and posting.remote_type is not None:
        remote_match = posting.remote_type in requested_remote

    target_countries = (
        list(filters.countries)
        if filters is not None and filters.countries
        else (list(profile.locations.countries) if profile is not None else [])
    )
    target_cities = (
        list(filters.cities)
        if filters is not None and filters.cities
        else (list(profile.locations.cities) if profile is not None else [])
    )
    location_match = _compute_location_match(
        posting,
        target_countries=target_countries,
        target_cities=target_cities,
    )

    apply_from = (
        filters.apply_from
        if filters is not None and filters.apply_from is not None
        else (profile.apply_from if profile is not None else None)
    )
    eligibility_match: bool | None = None
    if apply_from is not None and posting.eligible_countries:
        allowed = {code.upper() for code in posting.eligible_countries}
        eligibility_match = "*" in allowed or apply_from.upper() in allowed

    min_salary = (
        filters.min_salary_inr
        if filters is not None and filters.min_salary_inr is not None
        else (profile.min_salary_inr if profile is not None else None)
    )
    salary_match: bool | None = None
    if min_salary is not None:
        effective_salary = posting.salary_max_inr if posting.salary_max_inr is not None else posting.salary_min_inr
        if effective_salary is not None:
            salary_match = effective_salary >= min_salary

    return MatchFeatures(
        matched_skills=matched_skills,
        skill_overlap_count=len(matched_skills),
        skill_overlap_ratio=overlap_ratio,
        posting_min_years=posting.min_years,
        user_years=user_years,
        years_gap=years_gap,
        posting_seniority=posting.seniority,
        seniority_match=seniority_match,
        posting_remote_type=posting.remote_type,
        remote_match=remote_match,
        location_match=location_match,
        eligibility_match=eligibility_match,
        salary_match=salary_match,
        not_stated=_compute_not_stated(posting),
    )


def _year_word(years: int) -> str:
    return "year" if years == 1 else "years"


def build_reasons(
    features: MatchFeatures,
    *,
    filters: Filters | None = None,
    profile: Profile | None = None,
) -> list[str]:
    """Build deterministic human-readable match reasons exclusively from MatchFeatures."""
    reasons: list[str] = []

    if features.matched_skills:
        labels = [format_skill_display(skill) for skill in features.matched_skills]
        reasons.append(f"matches {', '.join(labels)}")

    if features.posting_min_years is not None and features.user_years is not None:
        reasons.append(
            f"asks for {features.posting_min_years} {_year_word(features.posting_min_years)}, "
            f"you have {features.user_years}"
        )
    elif features.posting_min_years is not None:
        reasons.append(f"asks for {features.posting_min_years} {_year_word(features.posting_min_years)}")
    else:
        reasons.append("experience: not stated")

    wants_remote = bool(
        (filters is not None and filters.remote_types) or (profile is not None and profile.locations.remote_ok)
    )
    if wants_remote:
        if features.remote_match is True and features.posting_remote_type is not None:
            reasons.append(f"workplace: {features.posting_remote_type}")
        elif "remote_type" in features.not_stated:
            reasons.append("remote type: not stated")

    wants_location = bool(
        (filters is not None and (filters.countries or filters.cities))
        or (profile is not None and (profile.locations.countries or profile.locations.cities))
    )
    if wants_location:
        if features.location_match is True:
            reasons.append("location matches")
        elif "countries" in features.not_stated or "cities" in features.not_stated:
            reasons.append("location: not stated")

    wants_apply_from = bool(
        (filters is not None and filters.apply_from is not None)
        or (profile is not None and profile.apply_from is not None)
    )
    if wants_apply_from:
        if features.eligibility_match is True:
            reasons.append("eligible to apply")
        elif "eligible_countries" in features.not_stated:
            reasons.append("eligibility: not stated")

    wants_seniority = bool((filters is not None and filters.seniority) or (profile is not None and profile.seniority))
    if wants_seniority:
        if features.posting_seniority is not None:
            reasons.append(f"seniority: {features.posting_seniority}")
        elif "seniority" in features.not_stated:
            reasons.append("seniority: not stated")

    wants_salary = bool(
        (filters is not None and filters.min_salary_inr is not None)
        or (profile is not None and profile.min_salary_inr is not None)
    )
    if wants_salary:
        if features.salary_match is True:
            reasons.append("salary meets minimum")
        elif features.salary_match is False:
            reasons.append("salary below minimum")
        elif "salary" in features.not_stated:
            reasons.append("salary: not stated")
    elif "salary" in features.not_stated:
        reasons.append("salary: not stated")

    return reasons


def format_inr_digits(amount: int) -> str:
    """Format an integer INR amount with Indian digit grouping."""
    if amount < 0:
        return f"-{format_inr_digits(-amount)}"
    digits = str(amount)
    if len(digits) <= 3:
        return f"₹{digits}"
    last_three = digits[-3:]
    rest = digits[:-3]
    groups: list[str] = []
    while len(rest) > 2:
        groups.append(rest[-2:])
        rest = rest[:-2]
    if rest:
        groups.append(rest)
    grouped = ",".join(reversed(groups))
    return f"₹{grouped},{last_three}"


def format_salary_range(min_inr: int | None, max_inr: int | None) -> str:
    """Format annual INR salary bounds, returning 'not stated' when both are unknown."""
    if min_inr is None and max_inr is None:
        return "not stated"
    if min_inr is not None and max_inr is not None:
        if min_inr == max_inr:
            return f"{format_inr_digits(min_inr)} / yr"
        return f"{format_inr_digits(min_inr)} – {format_inr_digits(max_inr)} / yr"
    if min_inr is not None:
        return f"From {format_inr_digits(min_inr)} / yr"
    if max_inr is not None:
        return f"Up to {format_inr_digits(max_inr)} / yr"
    return "not stated"
