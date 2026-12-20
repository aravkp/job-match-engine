"""Deterministic template converting a structured Profile into query text."""

from __future__ import annotations

from jobmatch.extraction.skills import format_skill_display
from jobmatch.models.extraction import Seniority
from jobmatch.models.profile import Profile

_SENIORITY_LABELS: dict[Seniority, str] = {
    "intern": "Intern",
    "entry": "Entry-level",
    "mid": "Mid-level",
    "senior": "Senior",
    "staff_plus": "Staff",
    "manager": "Engineering Manager",
}


def _years_to_seniority_label(years: int) -> str:
    if years == 0:
        return "Entry-level"
    if years <= 2:
        return "Junior"
    if years <= 5:
        return "Mid-level"
    return "Senior"


def profile_to_query(profile: Profile) -> str:
    """Convert a Profile into a fixed-template search string for retrieval and reranking."""
    parts: list[str] = []

    role = profile.target_role or "software engineer"
    if profile.seniority:
        sen_label = ", ".join(_SENIORITY_LABELS[item] for item in profile.seniority)
        parts.append(f"{sen_label} {role}.")
    elif profile.target_role is not None:
        parts.append(f"{profile.target_role}.")
    elif profile.years_experience is not None:
        parts.append(f"{_years_to_seniority_label(profile.years_experience)} {role}.")

    if profile.skills:
        skill_text = ", ".join(format_skill_display(skill) for skill in profile.skills)
        parts.append(f"Skills: {skill_text}.")

    place_tokens = [*profile.locations.cities, *profile.locations.countries]
    if place_tokens and profile.locations.remote_ok:
        parts.append(f"{', '.join(place_tokens)} or remote.")
    elif place_tokens:
        parts.append(f"{', '.join(place_tokens)}.")
    elif profile.locations.remote_ok:
        parts.append("Remote.")

    if not parts:
        raise ValueError("Cannot build search query from an empty Profile")

    return " ".join(parts)
