"""Unit tests for deterministic feature computation and feature-only match reasons."""

from __future__ import annotations

from jobmatch.models.profile import Profile, ProfileLocations
from jobmatch.models.search import Filters
from jobmatch.search.features import PostingRecord, build_reasons, compute_match_features


def test_reasons_name_matched_skills_and_years_gap() -> None:
    posting = PostingRecord(
        posting_id=1,
        title="Backend Engineer",
        company="Examplecorp",
        location="Bengaluru, India",
        source_url="https://example.invalid/1",
        apply_url="https://example.invalid/1/apply",
        remote_type="hybrid",
        countries=["IN"],
        cities=["Bengaluru"],
        eligible_countries=["IN"],
        seniority="entry",
        min_years=3,
        salary_min_inr=900_000,
        salary_max_inr=1_200_000,
        skills=["python", "sql", "docker"],
    )
    profile = Profile(
        skills=["python", "sql", "pytorch"],
        years_experience=0,
        seniority=["entry"],
        locations=ProfileLocations(countries=["IN"], cities=["Bengaluru"], remote_ok=False),
        min_salary_inr=800_000,
    )
    features = compute_match_features(posting, profile=profile)
    assert features.matched_skills == ["python", "sql"]
    assert features.skill_overlap_count == 2
    assert features.years_gap == 3
    assert features.not_stated == []

    reasons = build_reasons(features, profile=profile)
    joined = "; ".join(reasons)
    assert "matches Python, SQL" in joined
    assert "asks for 3 years, you have 0" in joined
    assert "not stated" not in joined.lower()


def test_reasons_say_not_stated_for_unknown_values() -> None:
    posting = PostingRecord(
        posting_id=2,
        title="Software Engineer",
        company="Acme Labs",
        location=None,
        source_url="https://example.invalid/2",
        remote_type=None,
        countries=None,
        cities=None,
        eligible_countries=None,
        seniority=None,
        min_years=None,
        salary_min_inr=None,
        salary_max_inr=None,
        skills=["python"],
    )
    filters = Filters(
        remote_types=["remote"],
        apply_from="IN",
        min_salary_inr=800_000,
        seniority=["entry"],
    )
    features = compute_match_features(posting, query_skills=["python"], filters=filters)
    assert set(features.not_stated) == {
        "remote_type",
        "countries",
        "cities",
        "seniority",
        "min_years",
        "salary",
        "eligible_countries",
    }

    reasons = build_reasons(features, filters=filters)
    joined = "; ".join(reasons).lower()
    assert "matches python" in joined
    assert "experience: not stated" in joined
    assert "remote type: not stated" in joined
    assert "eligibility: not stated" in joined
    assert "seniority: not stated" in joined
    assert "salary: not stated" in joined


def test_reasons_come_from_features_only_and_ignore_unextracted_text() -> None:
    posting = PostingRecord(
        posting_id=3,
        title="Engineer (asks for 99 years in title only)",
        company="Synthworks",
        location="Remote",
        source_url="https://example.invalid/3",
        remote_type="remote",
        min_years=1,
        skills=["c++"],
    )
    profile = Profile(skills=["c++", "rust"], years_experience=1)
    features = compute_match_features(posting, profile=profile)
    reasons = build_reasons(features, profile=profile)
    assert reasons[0] == "matches C++"
    assert reasons[1] == "asks for 1 year, you have 1"
    assert all("99" not in reason for reason in reasons)
