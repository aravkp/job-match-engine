"""Unit tests for Filters, Profile, and profile_to_query."""

from __future__ import annotations

import pytest

from jobmatch.models.profile import Profile, ProfileLocations
from jobmatch.models.search import Filters
from jobmatch.profile.to_query import profile_to_query


def test_filters_unknown_defaults_and_per_field_overrides() -> None:
    default_filters = Filters(remote_types=["remote"], countries=["in"])
    assert default_filters.countries == ["IN"]
    assert default_filters.allows_unknown("remote_type") is True
    assert default_filters.allows_unknown("countries") is True
    assert default_filters.allows_unknown("salary") is True

    global_exclude = Filters(remote_types=["remote"], include_unknown=False)
    assert global_exclude.allows_unknown("remote_type") is False
    assert global_exclude.allows_unknown("apply_from") is False

    per_field = Filters(
        remote_types=["remote"],
        countries=["IN"],
        include_unknown=True,
        include_unknown_remote_type=False,
    )
    assert per_field.allows_unknown("remote_type") is False
    assert per_field.allows_unknown("countries") is True

    override_include = Filters(
        remote_types=["remote"],
        apply_from="in",
        include_unknown=False,
        include_unknown_apply_from=True,
    )
    assert override_include.apply_from == "IN"
    assert override_include.allows_unknown("remote_type") is False
    assert override_include.allows_unknown("apply_from") is True


def test_filters_reject_wildcard_and_invalid_country_codes() -> None:
    with pytest.raises(ValueError, match="Wildcard"):
        Filters(countries=["*"])
    with pytest.raises(ValueError, match="Wildcard"):
        Filters(apply_from="*")
    with pytest.raises(ValueError, match="alpha-2"):
        Filters(apply_from="IND")


def test_profile_normalizes_skills_and_builds_fixed_template_query() -> None:
    profile = Profile(
        skills=["Python", "pytorch", "Postgres", "SQL", "python"],
        years_experience=0,
        seniority=["entry", "intern"],
        locations=ProfileLocations(countries=["in"], cities=["Bengaluru"], remote_ok=True),
        min_salary_inr=800000,
        target_role="machine learning engineer",
    )
    assert profile.skills == ["python", "pytorch", "postgresql", "sql"]
    assert profile.locations.countries == ["IN"]

    query_text = profile_to_query(profile)
    assert query_text == (
        "Entry-level, Intern machine learning engineer. "
        "Skills: Python, PyTorch, PostgreSQL, SQL. "
        "Bengaluru, IN or remote."
    )
    assert len(query_text.split()) >= 10


def test_empty_profile_raises_on_profile_to_query() -> None:
    with pytest.raises(ValueError, match="empty Profile"):
        profile_to_query(Profile())
