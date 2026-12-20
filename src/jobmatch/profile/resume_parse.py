"""Turn a resume (PDF bytes or pasted text) into a draft Profile with rules, in memory only.

CLAUDE.md rule 2: resume text never leaves the process. This module never logs, stores or sends the text, and its
errors carry no resume content. The draft is built only from fixed vocabularies (canonical skills, known cities and
countries, the seniority enum) and small numbers, so no free text from the resume can reach the saved profile.
"""

from __future__ import annotations

import io
import logging
import re
from dataclasses import dataclass
from datetime import UTC, datetime

from jobmatch.config import ProfileConfig, load_limits
from jobmatch.extraction.rules import read_location
from jobmatch.extraction.skills import extract_skills
from jobmatch.logging import log_event
from jobmatch.models.extraction import Seniority
from jobmatch.models.profile import Profile, ProfileLocations

# pypdf reports problems through the logging module; keep it silent so no fragment of a file reaches a log.
logging.getLogger("pypdf").setLevel(logging.CRITICAL + 1)

_PDF_MAGIC = b"%PDF-"
_MAX_YEARS = 50
_HEADER_LINES = 15
_HEADER_SPLIT_RE = re.compile(r"\s*(?:[|•·;]|\s-\s|\t)\s*")
_EXPLICIT_YEARS_RE = re.compile(
    r"\b(\d{1,2})(?:\.\d)?\s*\+?\s*(?:years?|yrs?)(?:\s+of)?\s+(?:\w+\s+){0,3}?(?:experience|exp)\b",
    re.IGNORECASE,
)
_RANGE_RE = re.compile(
    r"\b((?:19|20)\d{2})\s*(?:-|–|—|to)\s*((?:19|20)\d{2}|present|current|now|today)\b",
    re.IGNORECASE,
)
_HEADING_RE = re.compile(r"^\s*([A-Za-z][A-Za-z &/]{2,40}?)\s*:?\s*$")
_EXPERIENCE_HEADINGS = ("experience", "work experience", "professional experience", "employment", "work history")
_OTHER_HEADINGS = (
    "education",
    "projects",
    "personal projects",
    "skills",
    "technical skills",
    "certifications",
    "awards",
    "achievements",
    "publications",
    "summary",
    "profile",
    "objective",
    "interests",
    "languages",
    "volunteering",
    "references",
    "contact",
    "courses",
    "activities",
    "leadership",
)
_OPEN_TO_REMOTE_RE = re.compile(
    r"\b(?:open\s+to|prefer(?:s|red)?|seeking|willing\s+to\s+work)\s+(?:a\s+)?remote(?:ly)?\b|\bremote\s*(?:ok|friendly)\b",
    re.IGNORECASE,
)


class ResumeError(ValueError):
    """A resume could not be read. `code` and the message never contain resume content."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass(frozen=True)
class ResumeDraft:
    """A draft for the user to review. `filled` names the fields the rules set; nothing here is stored."""

    profile: Profile
    filled: list[str]
    pages_read: int | None


def read_pdf_text(data: bytes, config: ProfileConfig | None = None) -> tuple[str, int]:
    """Return the text of an in-memory PDF and its page count, or raise ResumeError."""
    cfg = load_limits().profile if config is None else config
    if len(data) > cfg.resume_max_bytes:
        raise ResumeError("resume_too_large", f"The file is larger than {cfg.resume_max_bytes // 1_000_000} MB.")
    if not data.startswith(_PDF_MAGIC):
        raise ResumeError("resume_not_pdf", "The file is not a PDF.")

    from pypdf import PdfReader

    try:
        reader = PdfReader(io.BytesIO(data), strict=False)
        if reader.is_encrypted:
            raise ResumeError("resume_encrypted", "The PDF is password-protected. Paste the text instead.")
        pages = len(reader.pages)
        if pages > cfg.resume_max_pages:
            raise ResumeError("resume_too_many_pages", f"The PDF has more than {cfg.resume_max_pages} pages.")
        chunks: list[str] = []
        total = 0
        for page in reader.pages:
            chunk = page.extract_text() or ""
            chunks.append(chunk)
            total += len(chunk)
            if total >= cfg.resume_max_chars:
                break
    except ResumeError:
        raise
    except Exception as exc:  # any parser failure; the message may quote the file, so it is dropped
        log_event("profile.resume.unreadable", error_type=type(exc).__name__)
        raise ResumeError("resume_unreadable", "The PDF could not be read. Paste the text instead.") from None
    text = "\n".join(chunks)[: cfg.resume_max_chars]
    if not text.strip():
        raise ResumeError("resume_no_text", "No text was found in the PDF (it may be scanned). Paste the text instead.")
    return text, pages


def _experience_section(lines: list[str]) -> str | None:
    start: int | None = None
    for i, line in enumerate(lines):
        match = _HEADING_RE.match(line)
        if match is None:
            continue
        heading = match.group(1).strip().casefold()
        if start is None and heading in _EXPERIENCE_HEADINGS:
            start = i + 1
        elif start is not None and heading in _OTHER_HEADINGS:
            return "\n".join(lines[start:i])
    return "\n".join(lines[start:]) if start is not None else None


def _years_from_ranges(section: str, today_year: int) -> int | None:
    covered: set[int] = set()
    for start_raw, end_raw in _RANGE_RE.findall(section):
        start = int(start_raw)
        end = today_year if not end_raw[:1].isdigit() else int(end_raw)
        if start > end or start < 1950 or end > today_year:
            continue
        covered.update(range(start, end))
    return min(len(covered), _MAX_YEARS) if covered else None


def _years(text: str, lines: list[str], today_year: int) -> int | None:
    explicit = [int(m) for m in _EXPLICIT_YEARS_RE.findall(text) if int(m) <= _MAX_YEARS]
    if explicit:
        return max(explicit)
    section = _experience_section(lines)
    return _years_from_ranges(section, today_year) if section else None


def _seniority(years: int | None) -> list[Seniority]:
    if years is None:
        return []
    if years <= 1:
        return ["entry"]
    if years <= 4:
        return ["mid"]
    return ["senior"]


def _locations(lines: list[str]) -> tuple[list[str], list[str]]:
    countries: list[str] = []
    cities: list[str] = []
    for line in lines[:_HEADER_LINES]:
        for piece in [line, *_HEADER_SPLIT_RE.split(line)]:
            if not piece.strip() or len(piece) > 80:
                continue
            found = read_location("", piece)
            for code in found.countries or []:
                if code not in countries:
                    countries.append(code)
            for city in found.cities or []:
                if city not in cities:
                    cities.append(city)
    return countries, cities


def draft_profile_from_text(
    text: str, *, config: ProfileConfig | None = None, now: datetime | None = None, pages_read: int | None = None
) -> ResumeDraft:
    """Build a draft profile from resume text with rules. The text is not kept."""
    cfg = load_limits().profile if config is None else config
    if not text or not text.strip():
        raise ResumeError("resume_empty", "The resume text is empty.")
    if len(text) > cfg.resume_max_chars:
        raise ResumeError("resume_too_long", f"The text is longer than {cfg.resume_max_chars} characters.")
    today_year = (now or datetime.now(UTC)).year
    lines = [line.strip() for line in text.splitlines()]

    skills = extract_skills(text)
    years = _years(text, lines, today_year)
    countries, cities = _locations(lines)
    remote_ok = _OPEN_TO_REMOTE_RE.search(text) is not None

    profile = Profile(
        skills=skills,
        years_experience=years,
        seniority=_seniority(years),
        locations=ProfileLocations(countries=countries, cities=cities, remote_ok=remote_ok),
    )
    filled = [
        name
        for name, value in (
            ("skills", skills),
            ("years_experience", years is not None),
            ("seniority", profile.seniority),
            ("countries", countries),
            ("cities", cities),
            ("remote_ok", remote_ok),
        )
        if value
    ]
    return ResumeDraft(profile=profile, filled=filled, pages_read=pages_read)


def draft_profile_from_pdf(
    data: bytes, *, config: ProfileConfig | None = None, now: datetime | None = None
) -> ResumeDraft:
    """Read an in-memory PDF and build a draft profile. Neither the bytes nor the text are kept."""
    cfg = load_limits().profile if config is None else config
    text, pages = read_pdf_text(data, cfg)
    return draft_profile_from_text(text, config=cfg, now=now, pages_read=pages)
