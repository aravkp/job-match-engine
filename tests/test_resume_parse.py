"""Unit tests for profile/resume_parse.py: rules-based drafts, limits, and typed errors that never echo content."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from jobmatch.config import ProfileConfig
from jobmatch.profile.resume_parse import ResumeError, draft_profile_from_pdf, draft_profile_from_text, read_pdf_text
from tests._pdf import make_pdf

NOW = datetime(2026, 12, 21, tzinfo=UTC)
SENTINEL = "ResumeSentinelZQ4471"

RESUME = f"""SYNTHETIC {SENTINEL} Example
{SENTINEL}@example.invalid | Bengaluru, India | +91 90000 00000
Open to remote roles.

Summary
Backend engineer. Skills: Python, Django, PostgreSQL, Docker, {SENTINEL}.

Experience
Backend Engineer
Examplecorp   2022 - Present
Built {SENTINEL} services in Python.
Software Intern
Sampleco   2021 - 2022

Education
B.Tech Computer Science   2017 - 2021
"""


def test_text_resume_becomes_a_draft_by_rules() -> None:
    draft = draft_profile_from_text(RESUME, now=NOW)
    profile = draft.profile
    assert profile.skills == ["django", "docker", "postgresql", "python"]
    assert profile.years_experience == 5  # 2021-2026 in the Experience section; education years are not counted
    assert profile.seniority == ["senior"]
    assert (profile.locations.countries, profile.locations.cities) == (["IN"], ["Bengaluru"])
    assert profile.locations.remote_ok is True
    assert profile.min_salary_inr is None and profile.target_role is None
    assert draft.filled == ["skills", "years_experience", "seniority", "countries", "cities", "remote_ok"]


def test_the_draft_holds_only_vocabulary_values_never_resume_text() -> None:
    draft = draft_profile_from_text(RESUME, now=NOW)
    assert SENTINEL.casefold() not in draft.profile.model_dump_json().casefold()


def test_an_explicit_years_statement_wins_over_date_ranges() -> None:
    draft = draft_profile_from_text(
        "SYNTHETIC. 3 years of professional experience with Go.\nExperience\n2010 - 2024", now=NOW
    )
    assert draft.profile.years_experience == 3
    assert draft.profile.seniority == ["mid"]


def test_a_job_title_line_does_not_end_the_experience_section() -> None:
    text = "Experience\nBackend Engineer\n2019 - 2021\nData Engineer\n2021 - 2023\nEducation\n2015 - 2019"
    assert draft_profile_from_text(text, now=NOW).profile.years_experience == 4


def test_without_an_experience_section_years_stay_unknown() -> None:
    draft = draft_profile_from_text("SYNTHETIC. Python and SQL. 2018 - 2022", now=NOW)
    assert draft.profile.years_experience is None and draft.profile.seniority == []


def test_pdf_resume_becomes_the_same_draft_as_its_text() -> None:
    lines = RESUME.splitlines()
    from_pdf = draft_profile_from_pdf(make_pdf(lines), now=NOW)
    assert from_pdf.profile == draft_profile_from_text(RESUME, now=NOW).profile
    assert from_pdf.pages_read == 1


@pytest.mark.parametrize(
    ("data", "config", "code"),
    [
        (make_pdf(["x"], pad_bytes=3000), ProfileConfig(resume_max_bytes=2000), "resume_too_large"),
        (f"Not a PDF {SENTINEL}".encode(), ProfileConfig(), "resume_not_pdf"),
        (make_pdf([SENTINEL], pages=3), ProfileConfig(resume_max_pages=2), "resume_too_many_pages"),
        (make_pdf([]), ProfileConfig(), "resume_no_text"),
    ],
)
def test_pdf_limits_and_problems_raise_typed_errors_without_content(
    data: bytes, config: ProfileConfig, code: str
) -> None:
    with pytest.raises(ResumeError) as excinfo:
        read_pdf_text(data, config)
    assert excinfo.value.code == code
    assert SENTINEL not in str(excinfo.value)


@pytest.mark.parametrize(
    "data",
    [
        b"%PDF-1.7\n" + SENTINEL.encode() * 50 + b"\n1 0 obj << /Type /Catalog /Pages 9 0 R",
        make_pdf([SENTINEL])[:-200],  # truncated: no xref or trailer
        b"%PDF-1.4\n%%EOF\n",
    ],
)
def test_malformed_pdfs_raise_a_typed_error_that_does_not_echo_the_file(
    data: bytes, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level("DEBUG")
    with pytest.raises(ResumeError) as excinfo:
        read_pdf_text(data)
    error = excinfo.value
    assert error.code in {"resume_unreadable", "resume_no_text"}
    assert SENTINEL not in str(error) and SENTINEL not in error.message
    assert error.__cause__ is None and error.__suppress_context__ is True
    assert SENTINEL not in caplog.text


def test_long_text_is_refused_and_pdf_text_is_capped() -> None:
    cfg = ProfileConfig(resume_max_chars=100)
    with pytest.raises(ResumeError) as excinfo:
        draft_profile_from_text("python " * 50, config=cfg)
    assert excinfo.value.code == "resume_too_long"
    text, _ = read_pdf_text(make_pdf(["python developer " * 4] * 20), cfg)
    assert len(text) <= 100


def test_blank_text_is_refused() -> None:
    with pytest.raises(ResumeError) as excinfo:
        draft_profile_from_text("   \n ")
    assert excinfo.value.code == "resume_empty"
