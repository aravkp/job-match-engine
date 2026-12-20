"""Profile form state and parsing for the /profile page. Values arrive by POST only, never in a URL."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

from pydantic import ValidationError

from jobmatch.models.profile import MAX_SALARY_INR, Profile, ProfileLocations

_MAX_DIGITS = len(str(MAX_SALARY_INR))

_FIELD_LABELS = {
    "skills": "Skills",
    "years_experience": "Years of experience",
    "seniority": "Seniority",
    "locations": "Locations",
    "countries": "Countries",
    "cities": "Cities",
    "min_salary_inr": "Minimum annual salary",
    "target_role": "Target role",
    "apply_from": "I can apply from",
}


@dataclass
class ProfileFormState:
    skills_text: str = ""
    years_text: str = ""
    seniority: list[str] = field(default_factory=list)
    countries_text: str = ""
    cities_text: str = ""
    remote_ok: bool = False
    min_salary_text: str = ""
    target_role: str = ""
    apply_from: str = ""


def profile_to_form_state(profile: Profile | None) -> ProfileFormState:
    if profile is None:
        return ProfileFormState()
    return ProfileFormState(
        skills_text=", ".join(profile.skills),
        years_text="" if profile.years_experience is None else str(profile.years_experience),
        seniority=list(profile.seniority),
        countries_text=", ".join(profile.locations.countries),
        cities_text=", ".join(profile.locations.cities),
        remote_ok=profile.locations.remote_ok,
        min_salary_text="" if profile.min_salary_inr is None else str(profile.min_salary_inr),
        target_role=profile.target_role or "",
        apply_from=profile.apply_from or "",
    )


def _csv(raw: str) -> list[str]:
    return [part.strip() for part in raw.split(",") if part.strip()]


def parse_whole_number(raw: str, label: str, errors: list[str]) -> int | None:
    """Any non-negative whole number, written with or without thousands separators; blank means not set."""
    cleaned = raw.strip().replace(",", "").replace("_", "").replace(" ", "")
    if not cleaned:
        return None
    # ASCII digits only: str.isdigit() also accepts characters such as "²" that int() rejects.
    if not (cleaned.isascii() and cleaned.isdigit()):
        errors.append(f"{label} must be a whole number of 0 or more.")
        return None
    if len(cleaned.lstrip("0")) > _MAX_DIGITS:  # checked before int(), which refuses very long strings
        errors.append(f"{label} is too large.")
        return None
    return int(cleaned)


def parse_profile_form(
    *,
    skills: str = "",
    years_experience: str = "",
    seniority: Sequence[str] = (),
    countries: str = "",
    cities: str = "",
    remote_ok: bool = False,
    min_salary_inr: str = "",
    target_role: str = "",
    apply_from: str = "",
) -> tuple[Profile | None, ProfileFormState, list[str]]:
    """Validate the submitted form into a Profile. Error messages name fields, never echo their values."""
    state = ProfileFormState(
        skills_text=skills,
        years_text=years_experience,
        seniority=list(seniority),
        countries_text=countries,
        cities_text=cities,
        remote_ok=remote_ok,
        min_salary_text=min_salary_inr,
        target_role=target_role,
        apply_from=apply_from,
    )
    errors: list[str] = []
    years = parse_whole_number(years_experience, "Years of experience", errors)
    salary = parse_whole_number(min_salary_inr, "Minimum annual salary", errors)
    if errors:
        return None, state, errors
    try:
        profile = Profile.model_validate(
            {
                "skills": _csv(skills),
                "years_experience": years,
                "seniority": list(seniority),
                "locations": ProfileLocations.model_validate(
                    {"countries": _csv(countries), "cities": _csv(cities), "remote_ok": remote_ok}
                ),
                "min_salary_inr": salary,
                "target_role": target_role.strip() or None,
                "apply_from": apply_from.strip() or None,
            }
        )
    except ValidationError as exc:
        for err in exc.errors():
            names = [str(part) for part in err["loc"] if isinstance(part, str)]
            label = next((_FIELD_LABELS[n] for n in reversed(names) if n in _FIELD_LABELS), "A field")
            message = f"{label}: {err['msg']}"
            if message not in errors:
                errors.append(message)
        return None, state, errors
    return profile, profile_to_form_state(profile), []
