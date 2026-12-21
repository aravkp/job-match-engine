"""Validation of `final_answer` citations and stored-field claims, plus safe templated fallbacks (PRD 6.5)."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any

from pydantic import ValidationError

from jobmatch.agent.tools import FinalAnswerArgs, ToolContext
from jobmatch.extraction.rules import _AMBIGUOUS_CITIES, _CITIES, _COUNTRY_NAMES
from jobmatch.extraction.skills import canonicalize_skill
from jobmatch.models.search import SearchResult
from jobmatch.search.features import PostingRecord, format_salary_range
from jobmatch.search.service import load_postings_map

# ---------- id extraction ----------

_URL_ID_RE = re.compile(r"/jobs/(\d+)\b", re.IGNORECASE)
_LABELED_ID_RE = re.compile(r"\b(?:job|posting)\s*(?:id|#)\s*:?\s*#?(\d+)\b", re.IGNORECASE)
_POSTING_NUM_RE = re.compile(r"\bposting\s+(\d+)\b", re.IGNORECASE)
_EXPLICIT_ID_RE = re.compile(r"\b(?:job_id|id)\s*[:#]\s*(\d+)\b", re.IGNORECASE)
_HASH_ID_RE = re.compile(r"(?<![A-Za-z0-9_])#(\d+)\b")
_ORDINAL_PREFIXES: frozenset[str] = frozenset(
    {"ranked", "top", "option", "choice", "item", "step", "priority", "no.", "number", "#"}
)

# ---------- salary extraction ----------

_INR_CUR = r"₹|rs\.?|inr"
_FOREIGN_CUR = r"\$|usd|€|eur|£|gbp"
_ANY_CUR = rf"(?:{_INR_CUR}|{_FOREIGN_CUR})"
_NUM = r"\d{1,3}(?:,\d{2,3})*(?:\.\d+)?|\d+(?:\.\d+)?"
_SCALE = r"lpa|lakhs?|lacs?|crores?|cr|l|k"
_PERIOD = r"(?:/\s*(?:yr|year|annum|mo|month)|per\s+(?:year|annum|month)|p\.?\s?a\.?|annually|yearly|monthly)"

_SALARY_WITH_CUR_RE = re.compile(
    rf"(?P<cur>{_ANY_CUR})\s*(?P<n1>{_NUM})\s*(?P<s1>{_SCALE})?(?![A-Za-z])"
    rf"(?:\s*(?:-|–|—|to)\s*(?:(?P<cur2>{_ANY_CUR})\s*)?(?P<n2>{_NUM})\s*(?P<s2>{_SCALE})?(?![A-Za-z]))?"
    rf"(?:\s*(?P<period>{_PERIOD}))?",
    re.IGNORECASE,
)
_SALARY_UNIT_RE = re.compile(
    rf"(?<![A-Za-z0-9₹$€£.])(?P<n1>{_NUM})\s*"
    rf"(?:\s*(?:-|–|—|to)\s*(?P<n2>{_NUM})\s*)?"
    rf"(?P<s1>lpa|lakhs?|lacs?|crores?|inr)\b"
    rf"(?:\s*(?P<period>{_PERIOD}))?",
    re.IGNORECASE,
)
_SALARY_CONTEXT_RE = re.compile(
    rf"\b(?:salary|compensation|pay|pays|paying|ctc|package|stipend)\b[^.\n;:]{{0,24}}?"
    rf"(?P<n1>{_NUM})\s*(?P<s1>cr|l|k)?\s*(?P<period>{_PERIOD})?",
    re.IGNORECASE,
)
_USER_ECHO_CLAUSE_RE = re.compile(
    r"\b(?:you\s+(?:asked|requested|mentioned|wanted|specified)|your\s+(?:target|minimum|min|budget|preference|search|filter|query))\b[^.!?\n;]*",
    re.IGNORECASE,
)

_SCALE_FACTORS: dict[str, float] = {
    "k": 1_000.0,
    "l": 100_000.0,
    "lac": 100_000.0,
    "lacs": 100_000.0,
    "lakh": 100_000.0,
    "lakhs": 100_000.0,
    "lpa": 100_000.0,
    "cr": 10_000_000.0,
    "crore": 10_000_000.0,
    "crores": 10_000_000.0,
}

# ---------- company extraction ----------

_COMPANY_STOP_WORDS: frozenset[str] = frozenset(
    {
        "the",
        "a",
        "an",
        "this",
        "that",
        "these",
        "those",
        "it",
        "there",
        "here",
        "they",
        "we",
        "you",
        "i",
        "someone",
        "anyone",
        "none",
        "no",
        "not",
        "unknown",
        "not stated",
        "unspecified",
        "remote",
        "hybrid",
        "onsite",
        "on-site",
        "full-time",
        "part-time",
        "job",
        "role",
        "position",
        "opening",
        "company",
        "employer",
        "least",
        "most",
        "best",
        "first",
        "last",
        "present",
        "scale",
        "all",
        "any",
        "home",
        "work",
        "night",
    }
)
_LEGAL_SUFFIXES: frozenset[str] = frozenset(
    {
        "inc",
        "incorporated",
        "ltd",
        "limited",
        "pvt",
        "private",
        "llc",
        "llp",
        "corp",
        "corporation",
        "co",
        "gmbh",
        "plc",
    }
)
_COMPANY_LABEL_RE = re.compile(
    r"\b(?:company|employer)\s*(?::|is)\s*([A-Z][A-Za-z0-9&.'-]*(?:\s+[A-Z][A-Za-z0-9&.'-]*){0,4})",
)
_COMPANY_AT_RE = re.compile(
    r"(?<!^)\bat\s+([A-Z][A-Za-z0-9&.'-]*(?:\s+(?:&\s+)?[A-Z][A-Za-z0-9&.'-]*){0,3})"
    r"(?=\s*(?:[,.;:()\[\]—\-/\n]|\b(?:in|on|for|with|from|paying|offering|requiring|based|located|"
    r"and|or|that|which|where|who|is|are|has|have|offers|pays)\b|$))"
)
_COMPANY_VERB_RE = re.compile(
    r"(?:^|[.!?]\s+|\n|-\s+|\*\s*)([A-Z][A-Za-z0-9&.'-]*(?:\s+[A-Z][A-Za-z0-9&.'-]*){0,3})\s+"
    r"(?:is\s+hiring|are\s+hiring|offers|is\s+offering|pays|is\s+paying|has\s+an?\s+(?:opening|role|position))\b"
)

# ---------- location / remote extraction ----------

_CITY_ALIASES_BY_CANON: dict[str, set[str]] = {}
_ALIAS_TO_CANON_CITY: dict[str, str] = {}
for _canon, (_aliases, _country) in _CITIES.items():
    _alias_set = {_canon.casefold(), *(a.casefold() for a in _aliases)}
    _CITY_ALIASES_BY_CANON[_canon.casefold()] = _alias_set
    for _alias in _alias_set:
        _ALIAS_TO_CANON_CITY[_alias] = _canon.casefold()
for _ambig in _AMBIGUOUS_CITIES:
    _key = _ambig.casefold()
    _CITY_ALIASES_BY_CANON.setdefault(_key, {_key})
    _ALIAS_TO_CANON_CITY.setdefault(_key, _key)

_COUNTRY_CODE_NAMES: dict[str, set[str]] = {}
for _cname, _ccode in _COUNTRY_NAMES.items():
    _COUNTRY_CODE_NAMES.setdefault(_ccode.upper(), {_ccode.casefold()}).add(_cname.casefold())

_KNOWN_PLACES_SORTED: tuple[str, ...] = tuple(
    sorted(
        {
            *_ALIAS_TO_CANON_CITY.keys(),
            *(name.casefold() for name in _COUNTRY_NAMES if len(name) > 2),
        },
        key=len,
        reverse=True,
    )
)
_KNOWN_PLACE_RE = re.compile(
    r"\b(?:" + "|".join(re.escape(p) for p in _KNOWN_PLACES_SORTED) + r")\b",
    re.IGNORECASE,
)
_EXPLICIT_LOC_RE = re.compile(
    r"\b(?:(?:location|city|cities|country|countries)\s*(?::|\bis\b|\bin\b)|"
    r"(?:based|located|headquartered|office)\s+in)\s*"
    r"([A-Za-z][A-Za-z0-9 .,'/-]{1,80}?)"
    r"(?=$|[.;!\n()]|\s+\b(?:with|paying|offering|for|and\s+(?:pays|offers|requires|salary|remote|hybrid|onsite))\b)",
    re.IGNORECASE,
)
_IN_PROPER_PLACE_RE = re.compile(
    r"\b(?:located\s+at|based\s+at)\s+([A-Z][A-Za-z.-]+(?:\s+[A-Z][A-Za-z.-]+){0,2})"
    r"(?:\s*,\s*([A-Z][A-Za-z.-]+(?:\s+[A-Z][A-Za-z.-]+){0,2}))?"
)
_IN_CITY_COUNTRY_RE = re.compile(
    r"\bin\s+(?:the\s+)?([A-Z][A-Za-z.-]+(?:\s+[A-Z][A-Za-z.-]+){0,2})\s*,\s*([A-Z][A-Za-z.-]+(?:\s+[A-Z][A-Za-z.-]+){0,2})\b"
)
_UPPER_COUNTRY_IN_RE = re.compile(r"\b(?:in\s+(?:the\s+)?(US|UK|UAE|USA)|(?:US|UK|UAE|USA)-based)\b")
_NOT_PLACE_WORDS: frozenset[str] = frozenset(
    {
        "inr",
        "usd",
        "eur",
        "gbp",
        "lpa",
        "ctc",
        "python",
        "java",
        "rust",
        "go",
        "sql",
        "postgresql",
        "postgres",
        "fastapi",
        "django",
        "flask",
        "react",
        "typescript",
        "javascript",
        "kubernetes",
        "docker",
        "aws",
        "gcp",
        "azure",
        "english",
        "hindi",
        "january",
        "february",
        "march",
        "april",
        "may",
        "june",
        "july",
        "august",
        "september",
        "october",
        "november",
        "december",
        "remote",
        "hybrid",
        "onsite",
        "india",  # handled as place, listed separately
    }
)
_MONTHS_AND_NON_PLACES: frozenset[str] = frozenset(
    {
        "inr",
        "usd",
        "eur",
        "gbp",
        "lpa",
        "ctc",
        "english",
        "january",
        "february",
        "march",
        "april",
        "may",
        "june",
        "july",
        "august",
        "september",
        "october",
        "november",
        "december",
        "monday",
        "tuesday",
        "wednesday",
        "thursday",
        "friday",
        "saturday",
        "sunday",
        "api",
        "apis",
        "ai",
        "ml",
        "llm",
        "llms",
        "backend",
        "frontend",
        "fullstack",
        "devops",
        "sre",
        "cloud",
        "data",
        "search",
        "tech",
        "engineering",
        "software",
        "systems",
        "production",
        "general",
        "total",
        "particular",
        "summary",
        "addition",
        "short",
    }
)

_REMOTE_CLAIM_RE = re.compile(
    r"(?<!not\s)\b(?:workplace\s*:\s*remote|fully\s+remote|100%\s+remote|is\s+(?:a\s+)?remote\s+(?:role|job|position))\b",
    re.IGNORECASE,
)
_ONSITE_CLAIM_RE = re.compile(
    r"(?<!not\s)\b(?:workplace\s*:\s*on-?site|fully\s+on-?site|is\s+(?:an?\s+)?on-?site\s+(?:role|job|position))\b",
    re.IGNORECASE,
)


def _extract_referenced_job_ids(text: str) -> list[int]:
    found: list[int] = []
    seen: set[int] = set()
    for pattern in (_URL_ID_RE, _LABELED_ID_RE, _POSTING_NUM_RE, _EXPLICIT_ID_RE):
        for match in pattern.finditer(text):
            val = int(match.group(1))
            if val not in seen:
                seen.add(val)
                found.append(val)
    for match in _HASH_ID_RE.finditer(text):
        prefix_tokens = text[: match.start()].rstrip().rsplit(None, 1)
        if prefix_tokens and prefix_tokens[-1].casefold() in _ORDINAL_PREFIXES:
            continue
        val = int(match.group(1))
        if val not in seen:
            seen.add(val)
            found.append(val)
    return found


def _split_segments(text: str) -> list[str]:
    segments: list[str] = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        parts = re.split(
            r"(?<!Rs)(?<!St)(?<!Dr)(?<!Mr)(?<!Ms)(?<!p\.a)(?<!e\.g)(?<!i\.e)[.!?]\s+(?=[A-Z0-9*•-])",
            stripped,
        )
        for part in parts:
            cleaned = part.strip()
            if cleaned:
                segments.append(cleaned)
    return segments


def _norm_company(name: str) -> str:
    cleaned = re.sub(r"[,.;:]+", " ", name.casefold())
    tokens = [tok for tok in cleaned.split() if tok not in _LEGAL_SUFFIXES]
    return " ".join(tokens)


def _company_matches(stated: str, stored: str) -> bool:
    s_raw = " ".join(stated.casefold().split())
    t_raw = " ".join(stored.casefold().split())
    if s_raw == t_raw:
        return True
    s_norm = _norm_company(stated)
    t_norm = _norm_company(stored)
    if not s_norm or not t_norm:
        return False
    if s_norm == t_norm:
        return True
    s_tokens = s_norm.split()
    t_tokens = t_norm.split()
    return len(s_tokens) >= 1 and len(s_norm) >= 3 and all(tok in t_tokens for tok in s_tokens)


def _strip_user_echo(segment: str) -> str:
    return _USER_ECHO_CLAUSE_RE.sub(" ", segment)


def _scope_records(segment: str, cited_records: Sequence[PostingRecord]) -> list[PostingRecord]:
    if len(cited_records) <= 1:
        return list(cited_records)
    seg_ids = set(_extract_referenced_job_ids(segment))
    by_id = [r for r in cited_records if r.posting_id in seg_ids]
    if by_id:
        return by_id

    seg_lower = segment.casefold()
    by_company = [r for r in cited_records if r.company.casefold() in seg_lower]
    if len(by_company) == 1:
        return by_company

    by_title = [r for r in cited_records if r.title.casefold() in seg_lower]
    if len(by_title) == 1:
        return by_title
    return list(cited_records)


def _amount_matches_stored(amount: int, stored: int | None) -> bool:
    if stored is None:
        return False
    tol = max(1000, int(0.01 * stored))
    return abs(amount - stored) <= tol


def _salary_matches_posting(
    low: int,
    high: int | None,
    posting: PostingRecord,
) -> bool:
    if posting.salary_min_inr is None and posting.salary_max_inr is None:
        return False
    if high is None or high == low:
        return _amount_matches_stored(low, posting.salary_min_inr) or _amount_matches_stored(
            low, posting.salary_max_inr
        )
    if posting.salary_min_inr is None or posting.salary_max_inr is None:
        return False
    return _amount_matches_stored(low, posting.salary_min_inr) and _amount_matches_stored(high, posting.salary_max_inr)


def _parse_salary_number(raw: str, scale: str | None, period: str | None) -> int | None:
    try:
        base = float(raw.replace(",", ""))
    except ValueError:
        return None
    factor = _SCALE_FACTORS.get((scale or "").casefold(), 1.0)
    annual = base * factor
    if period and any(tok in period.casefold() for tok in ("mo", "month")):
        annual *= 12.0
    if annual < 1000:
        return None
    return round(annual)


def _check_salaries(segment: str, target_records: Sequence[PostingRecord]) -> str | None:
    cleaned = _strip_user_echo(segment)
    # Remove URLs/job ids so numbers inside them aren't inspected.
    cleaned = _URL_ID_RE.sub(" ", cleaned)

    extracted: list[tuple[bool, int | None, int | None]] = []
    covered_spans: list[tuple[int, int]] = []

    for match in _SALARY_WITH_CUR_RE.finditer(cleaned):
        cur = (match.group("cur") or "").casefold().rstrip(".")
        is_inr = cur in {"₹", "rs", "inr"}
        s1 = match.group("s1")
        s2 = match.group("s2")
        if match.group("n2") and not s1 and s2:
            s1 = s2
        period = match.group("period")
        v1 = _parse_salary_number(match.group("n1"), s1, period)
        v2 = _parse_salary_number(match.group("n2"), s2 or s1, period) if match.group("n2") else None
        if v1 is None:
            continue
        covered_spans.append(match.span())
        extracted.append((is_inr, v1, v2))

    for match in _SALARY_UNIT_RE.finditer(cleaned):
        if any(s <= match.start() < e for s, e in covered_spans):
            continue
        unit = match.group("s1")
        period = match.group("period")
        v1 = _parse_salary_number(match.group("n1"), unit, period)
        v2 = _parse_salary_number(match.group("n2"), unit, period) if match.group("n2") else None
        if v1 is None:
            continue
        covered_spans.append(match.span())
        extracted.append((True, v1, v2))

    for match in _SALARY_CONTEXT_RE.finditer(cleaned):
        if any(s <= match.start() < e for s, e in covered_spans):
            continue
        v1 = _parse_salary_number(match.group("n1"), match.group("s1"), match.group("period"))
        if v1 is None:
            continue
        extracted.append((True, v1, None))

    for is_inr, v1, v2 in extracted:
        if not is_inr:
            return (
                "Salary must be stated in annual INR matching the cited posting's stored salary_min_inr / "
                "salary_max_inr fields, or marked not stated."
            )
        if v1 is None:
            continue
        if not any(_salary_matches_posting(v1, v2, p) for p in target_records):
            return (
                "Stated salary does not match the cited posting's stored salary fields. "
                "Quote the exact stored INR values or state that salary is not stated."
            )
    return None


def _place_matches_posting(place: str, posting: PostingRecord) -> bool:
    norm = " ".join(place.casefold().split()).strip(" .,-")
    if not norm or norm in {
        "not stated",
        "is not stated",
        "are not stated",
        "unknown",
        "unspecified",
        "n/a",
        "na",
    }:
        return True
    if norm in {"remote", "worldwide", "anywhere", "global"}:
        if posting.remote_type == "remote":
            return True
        if posting.eligible_countries and "*" in posting.eligible_countries:
            return True
        return bool(
            posting.location and any(w in posting.location.casefold() for w in ("remote", "worldwide", "anywhere"))
        )

    # Check raw location text
    if posting.location:
        loc_lower = posting.location.casefold()
        if re.search(rf"(?<![A-Za-z0-9]){re.escape(norm)}(?![A-Za-z0-9])", loc_lower):
            return True

    # Check cities (including aliases like Bangalore <-> Bengaluru)
    canon_city = _ALIAS_TO_CANON_CITY.get(norm, norm)
    city_aliases = _CITY_ALIASES_BY_CANON.get(canon_city, {norm})
    if posting.cities:
        stored_cities = {c.casefold() for c in posting.cities}
        if any(alias in stored_cities for alias in city_aliases) or any(
            _ALIAS_TO_CANON_CITY.get(c, c) == canon_city for c in stored_cities
        ):
            return True

    # Check countries (ISO code or full name)
    country_code = _COUNTRY_NAMES.get(norm) or (norm.upper() if len(norm) == 2 and norm.isalpha() else None)
    if country_code and posting.countries and country_code.upper() in {c.upper() for c in posting.countries}:
        return True
    if posting.countries:
        for stored_code in posting.countries:
            names = _COUNTRY_CODE_NAMES.get(stored_code.upper(), {stored_code.casefold()})
            if norm in names:
                return True

    # Check city -> country fallback when posting only stores country or raw location has alias
    if posting.location:
        loc_lower = posting.location.casefold()
        if any(re.search(rf"(?<![A-Za-z0-9]){re.escape(alias)}(?![A-Za-z0-9])", loc_lower) for alias in city_aliases):
            return True
    return False


def _location_phrase_matches_posting(phrase: str, posting: PostingRecord) -> bool:
    cleaned = phrase.strip(" .,-:;")
    if not cleaned:
        return True
    if cleaned.casefold() in {"not stated", "unknown", "unspecified"}:
        return True
    # Strip trailing parenthetical e.g. "Bengaluru, India (Remote)"
    parts = [p.strip() for p in re.split(r"[,/|]+|\band\b", cleaned) if p.strip()]
    if not parts:
        return True
    return all(_place_matches_posting(part, posting) for part in parts)


def _is_skill_or_company(token: str, target_records: Sequence[PostingRecord]) -> bool:
    low = token.casefold().strip()
    if low in _MONTHS_AND_NON_PLACES:
        return True
    if canonicalize_skill(low) is not None:
        return True
    for p in target_records:
        if _company_matches(token, p.company):
            return True
        if any(s.casefold() == low for s in p.skills):
            return True
    return False


def _check_companies(segment: str, target_records: Sequence[PostingRecord]) -> str | None:
    cleaned = _strip_user_echo(segment)
    candidates: list[str] = []

    for match in _COMPANY_LABEL_RE.finditer(cleaned):
        candidates.append(match.group(1).strip())
    for match in _COMPANY_AT_RE.finditer(cleaned):
        candidates.append(match.group(1).strip())
    for match in _COMPANY_VERB_RE.finditer(cleaned):
        candidates.append(match.group(1).strip())

    for cand in candidates:
        low = cand.casefold().strip()
        if not low or low in _COMPANY_STOP_WORDS:
            continue
        # If the phrase after "at" is actually a location of one of the target postings, allow it.
        if any(
            _place_matches_posting(cand, p) and (p.location is not None or p.cities or p.countries)
            for p in target_records
        ):
            continue
        if not any(_company_matches(cand, p.company) for p in target_records):
            return f"Company statement '{cand}' does not match the cited posting's stored company field."
    return None


def _check_locations(segment: str, target_records: Sequence[PostingRecord]) -> str | None:
    cleaned = _strip_user_echo(segment)

    for match in _EXPLICIT_LOC_RE.finditer(cleaned):
        phrase = match.group(1).strip()
        if not phrase or _is_skill_or_company(phrase, target_records):
            continue
        if not any(_location_phrase_matches_posting(phrase, p) for p in target_records):
            return f"Location statement '{phrase}' does not match the cited posting's stored location fields."

    for match in _KNOWN_PLACE_RE.finditer(cleaned):
        place = match.group(0).strip()
        # Skip if the place word is part of a cited posting's company name or title (e.g. "IndiaTech Labs")
        if any(
            place.casefold() in p.company.casefold() or place.casefold() in p.title.casefold() for p in target_records
        ):
            continue
        if not any(_place_matches_posting(place, p) for p in target_records):
            return f"Location '{place}' does not match the cited posting's stored location fields."

    for match in _UPPER_COUNTRY_IN_RE.finditer(cleaned):
        code = match.group(1)
        if code and not any(_place_matches_posting(code, p) for p in target_records):
            return f"Location '{code}' does not match the cited posting's stored location fields."

    for pattern in (_IN_PROPER_PLACE_RE, _IN_CITY_COUNTRY_RE):
        for match in pattern.finditer(cleaned):
            first = match.group(1).strip()
            second = match.group(2).strip() if match.group(2) else None
            for place in [first, second] if second else [first]:
                if _is_skill_or_company(place, target_records):
                    continue
                if any(
                    place.casefold() in p.title.casefold() or place.casefold() in p.company.casefold()
                    for p in target_records
                ):
                    continue
                if not any(_place_matches_posting(place, p) for p in target_records):
                    return f"Location '{place}' does not match the cited posting's stored location fields."
    return None


def _check_remote_type(segment: str, target_records: Sequence[PostingRecord]) -> str | None:
    cleaned = _strip_user_echo(segment)
    if _REMOTE_CLAIM_RE.search(cleaned) and not any(
        p.remote_type == "remote" or (p.location is not None and "remote" in p.location.casefold())
        for p in target_records
    ):
        return "Remote workplace statement does not match the cited posting's stored remote_type."
    if _ONSITE_CLAIM_RE.search(cleaned) and not any(p.remote_type == "onsite" for p in target_records):
        return "On-site workplace statement does not match the cited posting's stored remote_type."
    return None


def validate_final_answer(
    args: Mapping[str, Any],
    ctx: ToolContext,
    *,
    allowed_job_ids: set[int] | None = None,
) -> tuple[FinalAnswerArgs | None, str | None]:
    """Validate `final_answer` schema, citations against tool outputs, and salary/company/location claims."""
    try:
        parsed = FinalAnswerArgs.model_validate(dict(args))
    except ValidationError as exc:
        return None, "final_answer arguments are invalid: " + "; ".join(e["msg"] for e in exc.errors()[:3])

    deduped_ids: list[int] = []
    seen_cited: set[int] = set()
    for pid in parsed.cited_job_ids:
        if pid <= 0:
            return None, f"Invalid job id {pid}: cited_job_ids must contain positive integers."
        if pid not in seen_cited:
            seen_cited.add(pid)
            deduped_ids.append(pid)
    parsed = parsed.model_copy(update={"cited_job_ids": deduped_ids})

    allowed = set(ctx.seen_job_ids)
    if allowed_job_ids:
        allowed.update(allowed_job_ids)

    for pid in parsed.cited_job_ids:
        if pid not in allowed:
            return None, (
                f"Job {pid} was not returned by a tool in this conversation. "
                "Call search_jobs or get_job first, and only cite job ids returned by tools."
            )

    text_to_scan = parsed.text if not parsed.follow_up else f"{parsed.text}\n{parsed.follow_up}"
    for ref_id in _extract_referenced_job_ids(text_to_scan):
        if ref_id not in allowed:
            return None, (
                f"Job {ref_id} was not returned by a tool in this conversation. "
                "Remove that id or call a tool that returns it."
            )
        if ref_id not in seen_cited:
            return None, (
                f"Job {ref_id} is referenced in the answer text but missing from cited_job_ids. "
                f"Include {ref_id} in cited_job_ids."
            )

    if not parsed.cited_job_ids:
        return parsed, None

    records_map = load_postings_map(ctx.conn, parsed.cited_job_ids)
    missing = [pid for pid in parsed.cited_job_ids if pid not in records_map]
    if missing:
        missing_str = ", ".join(str(pid) for pid in missing)
        return None, f"Job {missing_str} is no longer active and cannot be cited."

    cited_records = [records_map[pid] for pid in parsed.cited_job_ids]
    for seg in _split_segments(parsed.text):
        targets = _scope_records(seg, cited_records)
        for checker in (_check_salaries, _check_companies, _check_locations, _check_remote_type):
            problem = checker(seg, targets)
            if problem is not None:
                return None, problem

    return parsed, None


def format_templated_postings(postings: Sequence[PostingRecord], *, header: str) -> FinalAnswerArgs:
    """Build a deterministic, strictly stored-field answer when generation or validation fails."""
    if not postings:
        return FinalAnswerArgs(
            text=f"{header} No matching active postings were found for that request.",
            cited_job_ids=[],
            follow_up="Try adjusting your skills, location, or salary filters.",
        )

    lines = [header]
    cited_ids: list[int] = []
    for p in postings:
        cited_ids.append(p.posting_id)
        loc = p.location if p.location else "not stated"
        salary = format_salary_range(p.salary_min_inr, p.salary_max_inr)
        remote = p.remote_type if p.remote_type else "not stated"
        lines.append(
            f"- {p.title} at {p.company} — Location: {loc} · Workplace: {remote} · "
            f"Salary: {salary} (/jobs/{p.posting_id})"
        )
    return FinalAnswerArgs(
        text="\n".join(lines),
        cited_job_ids=cited_ids,
        follow_up="Would you like to narrow these results by location, seniority, or salary?",
    )


def postings_from_search_results(results: Sequence[SearchResult]) -> list[PostingRecord]:
    """Convert SearchResult items into PostingRecord objects for templated fallback formatting."""
    return [
        PostingRecord(
            posting_id=r.posting_id,
            title=r.title,
            company=r.company,
            location=r.location,
            source_url=r.source_url,
            apply_url=r.apply_url,
            remote_type=r.remote_type,
            seniority=r.seniority,
            min_years=r.min_years,
            salary_min_inr=r.salary_min_inr,
            salary_max_inr=r.salary_max_inr,
            skills=list(r.skills),
            posted_at=r.posted_at,
        )
        for r in results
    ]
