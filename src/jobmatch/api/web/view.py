"""Formatting helpers, safe URL checks, and view models for the web UI."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import urlsplit

from pydantic import ValidationError

from jobmatch.api.schemas import JobDetail, SearchRequest
from jobmatch.models.extraction import Seniority
from jobmatch.models.posting import RemoteType
from jobmatch.models.search import Filters, SearchResult
from jobmatch.search.features import format_inr_digits as format_inr_digits
from jobmatch.search.features import format_salary_range as format_salary_range

WEB_DIR = Path(__file__).resolve().parent
WEB_TEMPLATES_DIR = WEB_DIR / "templates"
WEB_STATIC_DIR = WEB_DIR / "static"

WEB_CONSENT_VERSION = "v1"

# Exact sign-up notice from docs/PRIVACY.md ("Text for the app").
SIGNUP_PRIVACY_TEXT = (
    "We store the skills and preferences you enter, your searches, and the jobs you save or dismiss, "
    "to rank jobs for you. We do not ask for your name or email. If you upload a resume, it is read on "
    "our server to pre-fill the form and is then discarded. You can export or delete everything at any time. "
    "You must be 18 or older."
)
SIGNUP_NO_RECOVERY_TEXT = "There is no email or name, so a lost key cannot be recovered."

# Exact assistant opt-in notice from docs/PRIVACY.md ("Text for the app").
AGENT_OPT_IN_TEXT = (
    "The assistant uses Google's Gemini free tier. Google may use what you type to improve its products, "
    "and people may read it. Do not type your name, contact details or anything private. "
    "Confirm that you are not in the EEA, Switzerland or the UK."
)

REMOTE_TYPE_OPTIONS: tuple[tuple[RemoteType, str], ...] = (
    ("remote", "Remote"),
    ("hybrid", "Hybrid"),
    ("onsite", "On-site"),
)

SENIORITY_OPTIONS: tuple[tuple[Seniority, str], ...] = (
    ("intern", "Intern"),
    ("entry", "Entry"),
    ("mid", "Mid"),
    ("senior", "Senior"),
    ("staff_plus", "Staff+"),
    ("manager", "Manager"),
)

K_OPTIONS: tuple[int, ...] = (10, 20, 50)

_NOT_STATED_LABELS: dict[str, str] = {
    "remote_type": "workplace",
    "countries": "country",
    "cities": "city",
    "seniority": "seniority",
    "min_years": "min years",
    "salary": "salary",
    "eligible_countries": "eligibility",
}

_REMOTE_LABELS: dict[str, str] = {
    "remote": "Remote",
    "hybrid": "Hybrid",
    "onsite": "On-site",
}

_SENIORITY_LABELS: dict[str, str] = {
    "intern": "Intern",
    "entry": "Entry",
    "mid": "Mid",
    "senior": "Senior",
    "staff_plus": "Staff+",
    "manager": "Manager",
}


def sanitize_external_url(raw_url: str | None) -> str | None:
    """Allow only http/https external URLs in href attributes so untrusted posting data cannot inject scripts."""
    if raw_url is None:
        return None
    cleaned = raw_url.strip()
    if not cleaned:
        return None
    try:
        parsed = urlsplit(cleaned)
    except ValueError:
        return None
    if parsed.scheme.lower() not in {"http", "https"} or not parsed.netloc:
        return None
    return cleaned


def source_link_label(url: str | None) -> str:
    """Name the job site a link goes to. Jobicy's terms require the credit."""
    host = (urlsplit(url).hostname or "").lower() if url else ""
    if host == "jobicy.com" or host.endswith(".jobicy.com"):
        return "View on Jobicy"
    if host == "news.ycombinator.com":
        return "View on Hacker News"
    return "Original posting"


def format_min_years(min_years: int | None) -> str:
    """Format minimum years of experience or 'not stated'."""
    if min_years is None:
        return "not stated"
    unit = "year" if min_years == 1 else "years"
    return f"{min_years}+ {unit}"


def format_utc_date(dt: datetime | None) -> str:
    """Format a UTC timestamp for display or 'not stated' when absent."""
    if dt is None:
        return "not stated"
    utc_dt = dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt.astimezone(UTC)
    return utc_dt.strftime("%Y-%m-%d %H:%M UTC")


def format_short_date(dt: datetime | None) -> str | None:
    """Format a UTC date for a card, such as '3 Dec 2026', or None when absent."""
    if dt is None:
        return None
    utc_dt = dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt.astimezone(UTC)
    return f"{utc_dt.day} {utc_dt.strftime('%b %Y')}"


def reasons_for_card(reasons: Sequence[str]) -> list[str]:
    """Drop reasons that only repeat a fact or "not stated" value the card already shows elsewhere."""
    kept: list[str] = []
    for reason in reasons:
        repeats_fact = reason.startswith(("workplace: ", "seniority: ")) or (
            reason.startswith("asks for ") and "you have" not in reason
        )
        if repeats_fact or reason.endswith(": not stated"):
            continue
        kept.append(reason[:1].upper() + reason[1:])
    return kept


def format_not_stated_list(fields: Sequence[str]) -> list[str]:
    """Map internal not_stated field keys to human-readable labels."""
    return [_NOT_STATED_LABELS.get(item, item.replace("_", " ")) for item in fields]


def format_eligible_countries(eligible_countries: Sequence[str] | None) -> str:
    """Format eligible applicant countries, rendering the '*' wildcard as 'Anywhere'."""
    if not eligible_countries:
        return "not stated"
    if "*" in eligible_countries:
        return "Anywhere"
    return ", ".join(eligible_countries)


@dataclass(frozen=True)
class JobCardView:
    """Display model for one search result card."""

    posting_id: int
    title: str
    company: str
    location_display: str
    remote_display: str
    seniority_display: str
    min_years_display: str
    salary_display: str
    posted_display: str
    reasons: list[str]
    not_stated_labels: list[str]
    skills: list[str]
    source_url: str | None
    apply_url: str | None
    rank: int | None = None
    feedback_state: str | None = None
    posted_short: str | None = None
    source_label: str = "Original posting"


@dataclass(frozen=True)
class JobPageView:
    """Display model for the full job detail page."""

    posting_id: int
    title: str
    company: str
    status: str
    location_display: str
    remote_display: str
    seniority_display: str
    min_years_display: str
    salary_display: str
    countries_display: str
    cities_display: str
    eligible_display: str
    visa_display: str
    posted_display: str
    first_seen_display: str
    last_seen_display: str
    source_name: str
    source_kind: str
    skills: list[str]
    description: str
    source_url: str | None
    apply_url: str | None
    not_stated_labels: list[str]
    feedback_state: str | None = None
    source_label: str = "Original posting"


def to_job_card_view(
    result: SearchResult,
    *,
    rank: int | None = None,
    feedback_state: str | None = None,
) -> JobCardView:
    """Build an autoescape-ready JobCardView from a SearchResult."""
    return JobCardView(
        posting_id=result.posting_id,
        title=result.title,
        company=result.company,
        location_display=result.location if result.location else "not stated",
        remote_display=_REMOTE_LABELS[result.remote_type] if result.remote_type else "not stated",
        seniority_display=_SENIORITY_LABELS[result.seniority] if result.seniority else "not stated",
        min_years_display=format_min_years(result.min_years),
        salary_display=format_salary_range(result.salary_min_inr, result.salary_max_inr),
        posted_display=format_utc_date(result.posted_at),
        reasons=reasons_for_card(result.reasons),
        not_stated_labels=format_not_stated_list(result.not_stated),
        skills=list(result.skills),
        source_url=sanitize_external_url(result.source_url),
        apply_url=sanitize_external_url(result.apply_url),
        rank=rank,
        feedback_state=feedback_state,
        posted_short=format_short_date(result.posted_at),
        source_label=source_link_label(result.source_url),
    )


def to_job_page_view(detail: JobDetail, *, feedback_state: str | None = None) -> JobPageView:
    """Build an autoescape-ready JobPageView from a JobDetail."""
    missing: list[str] = []
    if detail.remote_type is None:
        missing.append("remote_type")
    if not detail.countries:
        missing.append("countries")
    if not detail.cities:
        missing.append("cities")
    if detail.seniority is None:
        missing.append("seniority")
    if detail.min_years is None:
        missing.append("min_years")
    if detail.salary_min_inr is None and detail.salary_max_inr is None:
        missing.append("salary")
    if not detail.eligible_countries:
        missing.append("eligible_countries")
    if detail.visa_sponsorship is None:
        missing.append("visa_sponsorship")

    return JobPageView(
        posting_id=detail.posting_id,
        title=detail.title,
        company=detail.company,
        status=detail.status,
        location_display=detail.location if detail.location else "not stated",
        remote_display=_REMOTE_LABELS[detail.remote_type] if detail.remote_type else "not stated",
        seniority_display=_SENIORITY_LABELS[detail.seniority] if detail.seniority else "not stated",
        min_years_display=format_min_years(detail.min_years),
        salary_display=format_salary_range(detail.salary_min_inr, detail.salary_max_inr),
        countries_display=", ".join(detail.countries) if detail.countries else "not stated",
        cities_display=", ".join(detail.cities) if detail.cities else "not stated",
        eligible_display=format_eligible_countries(detail.eligible_countries),
        visa_display=detail.visa_sponsorship if detail.visa_sponsorship else "not stated",
        posted_display=format_utc_date(detail.posted_at),
        first_seen_display=format_utc_date(detail.first_seen_at),
        last_seen_display=format_utc_date(detail.last_seen_at),
        source_name=detail.source_name,
        source_kind=detail.source_kind,
        skills=list(detail.skills),
        description=detail.description,
        source_url=sanitize_external_url(detail.source_url),
        apply_url=sanitize_external_url(detail.apply_url),
        not_stated_labels=format_not_stated_list(missing),
        feedback_state=feedback_state,
        source_label=source_link_label(detail.source_url),
    )


@dataclass(frozen=True)
class SearchFormState:
    """Preserved HTML form values for rendering the search form."""

    query: str = ""
    remote_types: tuple[str, ...] = field(default_factory=tuple)
    seniority: tuple[str, ...] = field(default_factory=tuple)
    countries_text: str = ""
    cities_text: str = ""
    apply_from: str = ""
    min_salary_inr_text: str = ""
    exclude_unknown: bool = False
    k: int = 10
    india_only: bool = False

    @property
    def has_more_filters(self) -> bool:
        """True when a filter inside the collapsed "More filters" section is set, so the section starts open."""
        return bool(
            self.seniority
            or self.countries_text
            or self.cities_text
            or self.apply_from
            or self.min_salary_inr_text
            or self.exclude_unknown
            or self.k != 10
        )


def _split_csv_values(raw: str) -> list[str] | None:
    parts = [part.strip() for part in raw.split(",")]
    cleaned = [part for part in parts if part]
    return cleaned or None


def _parse_bool_flag(raw: str | None) -> bool | None:
    if raw is None:
        return None
    lowered = raw.strip().lower()
    if lowered in {"true", "1", "on", "yes"}:
        return True
    if lowered in {"false", "0", "off", "no"}:
        return False
    return None


def _format_validation_error(exc: ValidationError) -> str:
    messages: list[str] = []
    for err in exc.errors():
        loc = ".".join(str(part) for part in err.get("loc", ()))
        msg = str(err.get("msg", "Invalid value"))
        messages.append(f"{loc}: {msg}" if loc else msg)
    return "; ".join(messages) if messages else "Invalid search filter values."


def _clean_form_text(raw: str) -> str:
    return raw.replace("\x00", "").strip()


def parse_search_form(
    *,
    query: str = "",
    remote_types: Sequence[str] = (),
    seniority: Sequence[str] = (),
    countries_text: str = "",
    cities_text: str = "",
    apply_from: str = "",
    min_salary_inr_text: str = "",
    exclude_unknown_raw: str | None = None,
    include_unknown_raw: str | None = None,
    k_raw: str = "10",
    india_only_raw: str | None = None,
) -> tuple[SearchFormState, SearchRequest | None, str | None]:
    """Parse HTML form inputs into SearchFormState and a validated SearchRequest."""
    exclude_flag = _parse_bool_flag(exclude_unknown_raw)
    include_flag = _parse_bool_flag(include_unknown_raw)
    exclude_unknown = exclude_flag is True or include_flag is False
    india_only = _parse_bool_flag(india_only_raw) is True

    try:
        parsed_k = int(k_raw)
    except ValueError:
        parsed_k = 10
    parsed_k = max(1, min(50, parsed_k))

    raw_inputs = (query, countries_text, cities_text, apply_from, min_salary_inr_text, *remote_types, *seniority)
    has_nul = any("\x00" in item for item in raw_inputs)

    state = SearchFormState(
        query=_clean_form_text(query),
        remote_types=tuple(_clean_form_text(item) for item in remote_types if _clean_form_text(item)),
        seniority=tuple(_clean_form_text(item) for item in seniority if _clean_form_text(item)),
        countries_text=_clean_form_text(countries_text),
        cities_text=_clean_form_text(cities_text),
        apply_from=_clean_form_text(apply_from),
        min_salary_inr_text=_clean_form_text(min_salary_inr_text),
        exclude_unknown=exclude_unknown,
        k=parsed_k,
        india_only=india_only,
    )

    if has_nul:
        return state, None, "Search query and filters cannot contain NUL characters."

    min_salary_inr: int | None = None
    if state.min_salary_inr_text:
        normalized_salary = state.min_salary_inr_text.replace(",", "").replace(" ", "")
        try:
            min_salary_inr = int(normalized_salary)
        except ValueError:
            return state, None, "Minimum annual salary (INR) must be a whole number."

    try:
        filters = Filters.model_validate(
            {
                "remote_types": list(state.remote_types) or None,
                "seniority": list(state.seniority) or None,
                "countries": ["IN"] if state.india_only else _split_csv_values(state.countries_text),
                "cities": _split_csv_values(state.cities_text),
                "apply_from": state.apply_from or None,
                "min_salary_inr": min_salary_inr,
                "include_unknown": not state.exclude_unknown,
                # "India only" hides postings with no known country, but keeps unknown salary, seniority and so on.
                "include_unknown_countries": False if state.india_only else None,
            }
        )
        search_req = SearchRequest(
            query=state.query or None,
            use_profile=False,
            filters=filters,
            k=state.k,
            debug=False,
        )
    except ValidationError as exc:
        return state, None, _format_validation_error(exc)

    if search_req.query is None:
        return state, None, "Enter a search query (for example: python backend engineer)."

    return state, search_req, None
