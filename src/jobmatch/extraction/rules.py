"""Rule-based structured extractor for all posting filter columns."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from functools import lru_cache
from typing import cast

from jobmatch.config import ExtractionConfig, FxConfig, load_fx, load_limits
from jobmatch.extraction.skills import extract_skills
from jobmatch.models.extraction import (
    ExtractedFields,
    SalaryExtraction,
    Seniority,
    VisaSponsorship,
)
from jobmatch.models.posting import NormalizedPosting, RawPosting, RemoteType


@lru_cache(maxsize=1)
def _default_extraction_config() -> ExtractionConfig:
    return load_limits().extraction


# Standard ISO 3166-1 alpha-2 regional sets for remote eligibility.
EU_COUNTRIES: tuple[str, ...] = (
    "AT",
    "BE",
    "BG",
    "CY",
    "CZ",
    "DE",
    "DK",
    "EE",
    "ES",
    "FI",
    "FR",
    "GR",
    "HR",
    "HU",
    "IE",
    "IT",
    "LT",
    "LU",
    "LV",
    "MT",
    "NL",
    "PL",
    "PT",
    "RO",
    "SE",
    "SI",
    "SK",
)

EUROPE_COUNTRIES: tuple[str, ...] = tuple(
    sorted(set(EU_COUNTRIES) | {"AL", "BA", "CH", "GB", "IS", "MD", "ME", "MK", "NO", "RS", "UA"})
)

EMEA_COUNTRIES: tuple[str, ...] = tuple(
    sorted(
        set(EUROPE_COUNTRIES)
        | {
            "AE",
            "BH",
            "EG",
            "GH",
            "IL",
            "JO",
            "KE",
            "KW",
            "LB",
            "MA",
            "NG",
            "OM",
            "QA",
            "RW",
            "SA",
            "TN",
            "TR",
            "ZA",
        }
    )
)

APAC_COUNTRIES: tuple[str, ...] = (
    "AU",
    "BD",
    "CN",
    "HK",
    "ID",
    "IN",
    "JP",
    "KR",
    "LK",
    "MY",
    "NZ",
    "PH",
    "PK",
    "SG",
    "TH",
    "TW",
    "VN",
)

LATAM_COUNTRIES: tuple[str, ...] = (
    "AR",
    "BO",
    "BR",
    "CL",
    "CO",
    "CR",
    "DO",
    "EC",
    "GT",
    "HN",
    "MX",
    "NI",
    "PA",
    "PE",
    "PY",
    "SV",
    "UY",
)

NORTH_AMERICA_COUNTRIES: tuple[str, ...] = ("CA", "MX", "US")

# ---------- Title normalisation ----------

# Longer titles are not titles; every title-derived field is unknown for them, which also bounds regex work.
_MAX_TITLE_CHARS = 300

_TITLE_PARENS_TAG_RE = re.compile(
    r"\s*[\(\[]"
    r"(?:m\s*/\s*f\s*/\s*d|f\s*/\s*m\s*/\s*d|m\s*/\s*w\s*/\s*d|f\s*/\s*m\s*/\s*x|all\s+genders?|"
    r"remote[^)\]]*|hybrid[^)\]]*|on[- ]?site[^)\]]*|full[- ]?time|part[- ]?time|contract|"
    r"req[- ]?#?\d+|#\d+|us(?:\s+only)?|usa|india|uk|eu|emea|apac|latam)"
    r"[\)\]]",
    re.IGNORECASE,
)
_TITLE_TRAILING_META_RE = re.compile(
    r"\s*(?:-|–|—|\||/)\s*"
    r"(?:remote(?:\s*\([^)]*\))?|hybrid|on[- ]?site|full[- ]?time|part[- ]?time|contract|"
    r"us\s+only|usa|india|uk|emea|apac|bengaluru|bangalore|mumbai|hyderabad|pune|"
    r"delhi|san\s+francisco|new\s+york|london|berlin|singapore)\s*$",
    re.IGNORECASE,
)
_TITLE_ABBREV_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bsr(?:\.(?!\w)|\b)", re.IGNORECASE), "senior"),
    (re.compile(r"\bjr(?:\.(?!\w)|\b)", re.IGNORECASE), "junior"),
    (re.compile(r"\bswe\b", re.IGNORECASE), "software engineer"),
    (re.compile(r"\bsde\b", re.IGNORECASE), "software development engineer"),
    (re.compile(r"\bmle\b", re.IGNORECASE), "machine learning engineer"),
    (re.compile(r"\beng(?:\.(?!\w)|\b)", re.IGNORECASE), "engineer"),
    (re.compile(r"\bmgr(?:\.(?!\w)|\b)", re.IGNORECASE), "manager"),
    (re.compile(r"\bdev\b", re.IGNORECASE), "developer"),
)


def extract_title_norm(title: str) -> str | None:
    """Normalise a posting title by removing metadata tags and expanding standard abbreviations."""
    if not title or not title.strip() or len(title) > _MAX_TITLE_CHARS:
        return None
    cleaned = _TITLE_PARENS_TAG_RE.sub(" ", title)
    # Strip trailing location/remote suffixes iteratively (e.g. "Engineer - Bengaluru - Remote").
    for _ in range(3):
        updated = _TITLE_TRAILING_META_RE.sub("", cleaned)
        if updated == cleaned:
            break
        cleaned = updated
    cleaned = " ".join(cleaned.split()).strip(" -–—|/,:")
    if not cleaned:
        return None
    for pattern, replacement in _TITLE_ABBREV_PATTERNS:
        cleaned = pattern.sub(replacement, cleaned)
    normalized = " ".join(cleaned.casefold().split())
    return normalized or None


# ---------- Role family & seniority (closed positive title-head shapes) ----------

_TITLE_ANY_BRACKET_RE = re.compile(r"\s*[\(\[][^()\[\]]{0,120}[\)\]]")
_TITLE_CLAUSE_SPLIT_RE = re.compile(r"\s+[-–—|/]\s+|[–—|]|,\s*|:\s*")

_TITLE_PREFIX_LEVELS: tuple[tuple[str, Seniority], ...] = (
    ("senior staff", "staff_plus"),
    ("entry-level", "entry"),
    ("entry level", "entry"),
    ("mid-level", "mid"),
    ("mid level", "mid"),
    ("new graduate", "entry"),
    ("new grad", "entry"),
    ("tech lead", "senior"),
    ("distinguished", "staff_plus"),
    ("principal", "staff_plus"),
    ("staff", "staff_plus"),
    ("senior", "senior"),
    ("lead", "senior"),
    ("intermediate", "mid"),
    ("associate", "entry"),
    ("graduate", "entry"),
    ("junior", "entry"),
    ("fresher", "entry"),
    ("intern", "intern"),
)

_SENIORITY_RANK: dict[Seniority, int] = {
    "intern": 0,
    "entry": 1,
    "mid": 2,
    "senior": 3,
    "staff_plus": 4,
    "manager": 5,
}

_TITLE_SUFFIX_LEVEL_RE = re.compile(
    r"^(?P<body>.+?)(?:[\s-]+(?P<suffix>internship|intern|co-op|coop|apprentice|"
    r"level\s+[123]|ic[456]|l[3-7]|iii|iv|ii|i|1|2))$",
    re.IGNORECASE,
)

_SUFFIX_LEVEL_MAP: dict[str, Seniority] = {
    "intern": "intern",
    "internship": "intern",
    "co-op": "intern",
    "coop": "intern",
    "apprentice": "intern",
    "i": "entry",
    "1": "entry",
    "level 1": "entry",
    "l3": "entry",
    "ii": "mid",
    "2": "mid",
    "level 2": "mid",
    "l4": "mid",
    "iii": "senior",
    "iv": "senior",
    "level 3": "senior",
    "l5": "senior",
    "ic4": "senior",
    "l6": "staff_plus",
    "l7": "staff_plus",
    "ic5": "staff_plus",
    "ic6": "staff_plus",
}

_ROLE_FAMILY_BODY_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "engineering_management",
        re.compile(
            r"engineering\s+manager|engineer\s+manager|software\s+development\s+manager|"
            r"vp(?:\s+of)?\s+engineering|vice\s+president(?:\s+of)?\s+engineering|"
            r"director(?:\s+of)?\s+engineering|head\s+of\s+engineering|tech\s+lead\s+manager|"
            r"cto|chief\s+technology\s+officer"
        ),
    ),
    (
        "ml_ai",
        re.compile(
            r"(?:machine\s+learning|ml|ai|llm|nlp|computer\s+vision|deep\s+learning|generative\s+ai)"
            r"\s+(?:engineer|developer|scientist|researcher|architect)|"
            r"applied\s+scientist|research\s+scientist|ai\s+researcher"
        ),
    ),
    (
        "data_engineering",
        re.compile(r"(?:data|analytics|data\s+platform|etl|big\s+data)\s+(?:engineer|developer)"),
    ),
    (
        "data_science",
        re.compile(r"(?:data|decision)\s+scientist|quantitative\s+(?:researcher|analyst)"),
    ),
    (
        "data_analytics",
        re.compile(
            r"(?:data|bi|business\s+intelligence|product)\s+analyst|"
            r"business\s+intelligence\s+engineer|analytics\s+specialist"
        ),
    ),
    (
        "devops_sre",
        re.compile(
            r"(?:devops|site\s+reliability|infrastructure|cloud|platform|release|build)"
            r"\s+(?:engineer|architect|developer)|sre"
        ),
    ),
    (
        "security",
        re.compile(
            r"(?:security|application\s+security|appsec|infosec|cybersecurity|detection)"
            r"\s+(?:engineer|architect|analyst|specialist)|penetration\s+tester"
        ),
    ),
    (
        "qa_test",
        re.compile(
            r"(?:qa(?:\s+automation)?|quality\s+assurance|test|automation)\s+(?:engineer|analyst|tester)|"
            r"sdet|software\s+tester"
        ),
    ),
    (
        "embedded_firmware",
        re.compile(r"(?:embedded(?:\s+(?:software|firmware))?|firmware|fpga|asic|rtos)\s+(?:engineer|developer)"),
    ),
    (
        "mobile",
        re.compile(r"(?:ios|android|mobile(?:\s+software)?|react\s+native|flutter)\s+(?:engineer|developer)"),
    ),
    (
        "fullstack",
        re.compile(r"full[-\s]?stack(?:\s+(?:software\s+)?(?:engineer|developer))?"),
    ),
    (
        "frontend",
        re.compile(
            r"front[-\s]?end(?:\s+(?:software\s+)?(?:engineer|developer))?|ui\s+(?:software\s+)?(?:engineer|developer)"
        ),
    ),
    (
        "backend",
        re.compile(
            r"back[-\s]?end(?:\s+(?:software\s+)?(?:engineer|developer))?|"
            r"server[-\s]?side\s+(?:engineer|developer)|api\s+(?:engineer|developer)|"
            r"distributed\s+systems\s+(?:engineer|developer)"
        ),
    ),
    (
        "product",
        re.compile(r"(?:technical\s+)?product\s+manager|product\s+owner"),
    ),
    (
        "design",
        re.compile(r"(?:product|ux|ui/ux|interaction)\s+designer|ux\s+researcher"),
    ),
    (
        "software",
        re.compile(
            r"software(?:\s+development)?\s+engineer|software\s+developer|member\s+of\s+technical\s+staff|application\s+developer"
        ),
    ),
)

_PEOPLE_MANAGER_BODY_RE = _ROLE_FAMILY_BODY_RULES[0][1]
_PRODUCT_MANAGER_BODY_RE = _ROLE_FAMILY_BODY_RULES[13][1]
_ARCHITECT_STAFF_BODY_RE = re.compile(
    r"(?:solutions?|software|enterprise)\s+architect|(?:engineering|technical)\s+fellow"
)
_IC_ROLE_BODY_RE = re.compile(
    r"(?:(?:[a-z0-9+#.-]+\s+)?(?:systems?|solutions?|software|hardware|network|database|cloud|"
    r"platform|infrastructure|security|data|ml|ai|research|product|design|support|sales|field|"
    r"embedded|firmware|robotics|graphics|compiler|kernel|distributed|fullstack|full-stack|"
    r"frontend|front-end|backend|back-end|devops|qa|test|automation|mobile|ios|android|web|"
    r"application|analytics|release|build|detection|bi|business\s+intelligence|machine\s+learning|"
    r"deep\s+learning|computer\s+vision|generative\s+ai|llm|nlp|sre|appsec|infosec)\s+)?"
    r"(?:engineer|developer|programmer|architect)|"
    r"(?:data|research|applied|ml|ai|decision)\s+scientist|"
    r"(?:product|ux|ui/ux|interaction|graphic)\s+designer|"
    r"(?:data|bi|business\s+intelligence|product|security|qa|quantitative)\s+analyst|"
    r"(?:engineering|technical)\s+fellow|member\s+of\s+technical\s+staff|sdet|sre|tech\s+lead"
)
_INTERN_DISCIPLINE_BODY_RE = re.compile(
    r"(?:software|backend|back-end|frontend|front-end|full[-\s]?stack|systems?|platform|cloud|"
    r"infrastructure|data|ml|ai|machine\s+learning|security|qa|mobile|ios|android|embedded|"
    r"firmware|product|ux|design)?\s*"
    r"(?:engineering|science|analytics|design|development|management|research)"
)


def _normalize_title_clause(clause: str) -> str:
    cleaned = " ".join(clause.split()).strip(" -–—|/,:")
    for pattern, replacement in _TITLE_ABBREV_PATTERNS:
        cleaned = pattern.sub(replacement, cleaned)
    normalized = " ".join(cleaned.casefold().split())
    if normalized.startswith("synthetic "):
        normalized = normalized[len("synthetic ") :]
    return normalized


def _extract_title_head(title: str) -> str | None:
    """Return the normalized primary role clause of a title, skipping leading location tags."""
    if not title or not title.strip() or len(title) > _MAX_TITLE_CHARS:
        return None
    without_brackets = _TITLE_ANY_BRACKET_RE.sub(" ", title)
    for clause in _TITLE_CLAUSE_SPLIT_RE.split(without_brackets):
        stripped = clause.strip()
        if not stripped:
            continue
        if _readable(stripped) is not None:
            continue
        normalized = _normalize_title_clause(stripped)
        return normalized or None
    return None


def _parse_title_head(head: str) -> tuple[Seniority | None, str, Seniority | None]:
    """Split a normalized title head into (prefix_seniority, role_body, suffix_seniority)."""
    rest = head
    prefix_tier: Seniority | None = None
    for _ in range(2):
        matched_prefix: tuple[str, Seniority] | None = None
        for word, tier in _TITLE_PREFIX_LEVELS:
            if rest.startswith(word + " "):
                matched_prefix = (word, tier)
                break
        if matched_prefix is None:
            break
        word, tier = matched_prefix
        rest = rest[len(word) + 1 :].strip()
        if prefix_tier is None or _SENIORITY_RANK[tier] > _SENIORITY_RANK[prefix_tier]:
            prefix_tier = tier

    suffix_tier: Seniority | None = None
    suffix_match = _TITLE_SUFFIX_LEVEL_RE.fullmatch(rest)
    if suffix_match is not None:
        raw_suffix = " ".join(suffix_match.group("suffix").casefold().split())
        suffix_tier = _SUFFIX_LEVEL_MAP.get(raw_suffix)
        rest = suffix_match.group("body").strip(" -")

    return prefix_tier, rest, suffix_tier


def _role_family_from_head(head: str) -> str | None:
    _, body, suffix_tier = _parse_title_head(head)
    if not body:
        return None
    for family, pattern in _ROLE_FAMILY_BODY_RULES:
        if pattern.fullmatch(body):
            return family
    if suffix_tier == "intern" and body == "software engineering":
        return "software"
    return None


def extract_role_family(title: str) -> str | None:
    """Infer a canonical role family only when the role itself is the head of the title."""
    head = _extract_title_head(title)
    if head is None:
        return None
    return _role_family_from_head(head)


def extract_seniority(title: str, description: str = "") -> Seniority | None:
    """Extract seniority level strictly from positive title-head shapes; return None if unclear."""
    _ = description
    head = _extract_title_head(title)
    if head is None:
        return None
    prefix_tier, body, suffix_tier = _parse_title_head(head)
    if not body:
        return None
    if _PEOPLE_MANAGER_BODY_RE.fullmatch(body):
        return "intern" if suffix_tier == "intern" else "manager"
    if _PRODUCT_MANAGER_BODY_RE.fullmatch(body):
        if suffix_tier is not None:
            return suffix_tier
        return prefix_tier if prefix_tier is not None else "manager"
    if _ARCHITECT_STAFF_BODY_RE.fullmatch(body):
        if suffix_tier is not None:
            return suffix_tier
        return prefix_tier if prefix_tier is not None else "staff_plus"
    if body == "tech lead":
        return suffix_tier or prefix_tier or "senior"
    is_known_ic = any(pattern.fullmatch(body) for _, pattern in _ROLE_FAMILY_BODY_RULES) or bool(
        _IC_ROLE_BODY_RE.fullmatch(body)
    )
    if is_known_ic:
        return suffix_tier if suffix_tier is not None else prefix_tier
    if suffix_tier == "intern" and _INTERN_DISCIPLINE_BODY_RE.fullmatch(body):
        return "intern"
    return None


# ---------- Fields the rules never infer ----------
#
# The rules extractor is a high-precision baseline. Minimum years and visa sponsorship only ever appear in free
# text, where every phrasing a regex accepts has a near neighbour it gets wrong ("our founders have 20+ years",
# "we do not sponsor events"). They are left unknown here; the LLM extractor (T22) reads them, and the extraction
# eval (T23) reports both. See docs/DECISIONS.md, "Rules extractor is high precision".


def extract_min_years(title: str, description: str) -> int | None:
    """Rules never read minimum years: it is free text only, so it stays unknown for the LLM extractor."""
    _ = (title, description)
    return None


def extract_visa_sponsorship(description: str) -> VisaSponsorship | None:
    """Rules never read visa sponsorship: it is free text only, so it stays unknown for the LLM extractor."""
    _ = description
    return None


# ---------- Location grammar: remote type, countries, cities, eligible countries ----------
#
# Read from the source's location field, or from the title when that field is empty; never from the description.
# A location is read only when every word in it is a known place, region or workplace word. Anything else (a
# negation, an exclusion, a time zone, an unknown city) makes the whole location unknown. There is no list of
# blocked words to extend: an unlisted word is unknown by construction.

_MAX_LOCATION_CHARS = 300
_MAX_TITLE_LOCATION_CHARS = 300
_MAX_PHRASE_WORDS = 4


@dataclass(frozen=True)
class _Entry:
    kind: str  # country | region | city | state | code | flag | global | filler
    name: str
    countries: tuple[str, ...] = ()


_PHRASES: dict[tuple[str, ...], _Entry] = {}


def _add_phrase(phrase: str, entry: _Entry) -> None:
    key = tuple(phrase.casefold().split())
    if key in _PHRASES:
        raise ValueError(f"location phrase {phrase!r} is defined twice")
    _PHRASES[key] = entry


_COUNTRY_NAMES: dict[str, str] = {
    "india": "IN",
    "united states": "US",
    "united states of america": "US",
    "usa": "US",
    "us": "US",
    "america": "US",
    "united kingdom": "GB",
    "uk": "GB",
    "great britain": "GB",
    "canada": "CA",
    "germany": "DE",
    "france": "FR",
    "netherlands": "NL",
    "ireland": "IE",
    "spain": "ES",
    "italy": "IT",
    "poland": "PL",
    "sweden": "SE",
    "norway": "NO",
    "denmark": "DK",
    "finland": "FI",
    "switzerland": "CH",
    "austria": "AT",
    "belgium": "BE",
    "portugal": "PT",
    "czechia": "CZ",
    "czech republic": "CZ",
    "romania": "RO",
    "estonia": "EE",
    "hungary": "HU",
    "greece": "GR",
    "ukraine": "UA",
    "singapore": "SG",
    "australia": "AU",
    "new zealand": "NZ",
    "japan": "JP",
    "south korea": "KR",
    "israel": "IL",
    "united arab emirates": "AE",
    "uae": "AE",
    "brazil": "BR",
    "mexico": "MX",
    "argentina": "AR",
    "colombia": "CO",
    "chile": "CL",
    "south africa": "ZA",
    "nigeria": "NG",
    "kenya": "KE",
    "taiwan": "TW",
    "indonesia": "ID",
    "vietnam": "VN",
    "philippines": "PH",
    "malaysia": "MY",
    "thailand": "TH",
}

_REGIONS: dict[str, tuple[str, ...]] = {
    "emea": EMEA_COUNTRIES,
    "eu": EU_COUNTRIES,
    "european union": EU_COUNTRIES,
    "europe": EUROPE_COUNTRIES,
    "apac": APAC_COUNTRIES,
    "asia pacific": APAC_COUNTRIES,
    "latam": LATAM_COUNTRIES,
    "latin america": LATAM_COUNTRIES,
    "north america": NORTH_AMERICA_COUNTRIES,
}

US_STATE_CODES: frozenset[str] = frozenset(
    [
        "AL",
        "AK",
        "AZ",
        "AR",
        "CA",
        "CO",
        "CT",
        "DE",
        "FL",
        "GA",
        "HI",
        "ID",
        "IL",
        "IN",
        "IA",
        "KS",
        "KY",
        "LA",
        "ME",
        "MD",
        "MA",
        "MI",
        "MN",
        "MS",
        "MO",
        "MT",
        "NE",
        "NV",
        "NH",
        "NJ",
        "NM",
        "NY",
        "NC",
        "ND",
        "OH",
        "OK",
        "OR",
        "PA",
        "RI",
        "SC",
        "SD",
        "TN",
        "TX",
        "UT",
        "VT",
        "VA",
        "WA",
        "WV",
        "WI",
        "WY",
        "DC",
    ]
)
CA_PROVINCE_CODES: frozenset[str] = frozenset(["AB", "BC", "MB", "NB", "NL", "NS", "ON", "PE", "QC", "SK"])

# Georgia is left out on purpose: it is also a country.
_SUBNATIONAL: dict[str, str] = {
    **{
        name: "US"
        for name in (
            "alabama",
            "alaska",
            "arizona",
            "arkansas",
            "california",
            "colorado",
            "connecticut",
            "delaware",
            "florida",
            "hawaii",
            "idaho",
            "illinois",
            "indiana",
            "iowa",
            "kansas",
            "kentucky",
            "louisiana",
            "maine",
            "maryland",
            "massachusetts",
            "michigan",
            "minnesota",
            "mississippi",
            "missouri",
            "montana",
            "nebraska",
            "nevada",
            "new hampshire",
            "new jersey",
            "new mexico",
            "north carolina",
            "north dakota",
            "ohio",
            "oklahoma",
            "oregon",
            "pennsylvania",
            "rhode island",
            "south carolina",
            "south dakota",
            "tennessee",
            "texas",
            "utah",
            "vermont",
            "virginia",
            "washington",
            "west virginia",
            "wisconsin",
            "wyoming",
            "district of columbia",
        )
    },
    **{name: "CA" for name in ("ontario", "quebec", "british columbia", "alberta", "manitoba", "nova scotia")},
    **{
        name: "IN"
        for name in (
            "karnataka",
            "maharashtra",
            "telangana",
            "tamil nadu",
            "haryana",
            "uttar pradesh",
            "west bengal",
            "gujarat",
            "kerala",
            "rajasthan",
            "andhra pradesh",
        )
    },
    **{name: "GB" for name in ("england", "scotland", "wales", "northern ireland")},
    "new south wales": "AU",
}

# Canonical city -> (aliases, country). Cities whose name is common in more than one country are listed in
# _AMBIGUOUS_CITIES instead, and take their country only from a state or country written next to them. A city that
# is also a country name (Singapore) is only a country here.
_CITIES: dict[str, tuple[tuple[str, ...], str]] = {
    "Bengaluru": (("bengaluru", "bangalore"), "IN"),
    "Mumbai": (("mumbai", "bombay"), "IN"),
    "Delhi": (("new delhi", "delhi", "delhi ncr"), "IN"),
    "Gurugram": (("gurugram", "gurgaon"), "IN"),
    "Noida": (("noida",), "IN"),
    "Hyderabad": (("hyderabad",), "IN"),
    "Pune": (("pune",), "IN"),
    "Chennai": (("chennai", "madras"), "IN"),
    "Kolkata": (("kolkata", "calcutta"), "IN"),
    "Ahmedabad": (("ahmedabad",), "IN"),
    "Jaipur": (("jaipur",), "IN"),
    "Chandigarh": (("chandigarh",), "IN"),
    "San Francisco": (("san francisco",), "US"),
    "New York": (("new york", "new york city", "nyc"), "US"),
    "Seattle": (("seattle",), "US"),
    "Austin": (("austin",), "US"),
    "Boston": (("boston",), "US"),
    "Chicago": (("chicago",), "US"),
    "Los Angeles": (("los angeles",), "US"),
    "Denver": (("denver",), "US"),
    "Atlanta": (("atlanta",), "US"),
    "Mountain View": (("mountain view",), "US"),
    "Palo Alto": (("palo alto",), "US"),
    "Sunnyvale": (("sunnyvale",), "US"),
    "Menlo Park": (("menlo park",), "US"),
    "San Diego": (("san diego",), "US"),
    "Washington, D.C.": (("washington dc",), "US"),
    "Miami": (("miami",), "US"),
    "Dallas": (("dallas",), "US"),
    "Houston": (("houston",), "US"),
    "Philadelphia": (("philadelphia",), "US"),
    "London": (("london",), "GB"),
    "Edinburgh": (("edinburgh",), "GB"),
    "Berlin": (("berlin",), "DE"),
    "Munich": (("munich", "münchen"), "DE"),
    "Hamburg": (("hamburg",), "DE"),
    "Amsterdam": (("amsterdam",), "NL"),
    "Zurich": (("zurich", "zürich"), "CH"),
    "Stockholm": (("stockholm",), "SE"),
    "Copenhagen": (("copenhagen",), "DK"),
    "Warsaw": (("warsaw",), "PL"),
    "Madrid": (("madrid",), "ES"),
    "Barcelona": (("barcelona",), "ES"),
    "Lisbon": (("lisbon",), "PT"),
    "Sydney": (("sydney",), "AU"),
    "Toronto": (("toronto",), "CA"),
    "Montreal": (("montreal", "montréal"), "CA"),
    "Tokyo": (("tokyo",), "JP"),
    "Tel Aviv": (("tel aviv",), "IL"),
    "Dubai": (("dubai",), "AE"),
    "São Paulo": (("são paulo", "sao paulo"), "BR"),
    "Mexico City": (("mexico city",), "MX"),
}

# Canonical city -> the countries it is commonly found in. Read alone, these give the city but no country.
_AMBIGUOUS_CITIES: dict[str, tuple[str, ...]] = {
    "Cambridge": ("GB", "US", "CA"),
    "Dublin": ("IE", "US"),
    "Paris": ("FR", "US"),
    "Melbourne": ("AU", "US"),
    "Manchester": ("GB", "US"),
    "Vancouver": ("CA", "US"),
    "Waterloo": ("CA", "US", "BE"),
    "Portland": ("US",),
    "San Jose": ("US", "CR"),
}

for _name, _code in _COUNTRY_NAMES.items():
    _add_phrase(_name, _Entry("country", _code, (_code,)))
for _name, _codes in _REGIONS.items():
    _add_phrase(_name, _Entry("region", _name, _codes))
for _name, _code in _SUBNATIONAL.items():
    _add_phrase(_name, _Entry("state", _name, (_code,)))
for _city, (_aliases, _code) in _CITIES.items():
    for _alias in _aliases:
        _add_phrase(_alias, _Entry("city", _city, (_code,)))
for _city in _AMBIGUOUS_CITIES:
    _add_phrase(_city, _Entry("city", _city, ()))
for _phrase in ("remote", "remotely", "wfh", "work from home"):
    _add_phrase(_phrase, _Entry("flag", "remote"))
_add_phrase("hybrid", _Entry("flag", "hybrid"))
for _phrase in ("onsite", "on site", "in office", "office", "in person"):
    _add_phrase(_phrase, _Entry("flag", "onsite"))
_add_phrase("anywhere", _Entry("global", "anywhere"))
for _phrase in ("worldwide", "global", "globally", "world"):
    _add_phrase(_phrase, _Entry("global", "*"))
for _phrase in ("only", "and", "or", "in", "within", "the", "based", "fully"):
    _add_phrase(_phrase, _Entry("filler", _phrase))

_UPPER_CODE_LOWER_WORDS = frozenset({"us", "uk", "eu"})
_TOKEN_RE = re.compile(r"[^\W\d_]+|\d+")
_LOCATION_SPLIT_RE = re.compile(r"[;|\n]")
_IANA_TZ_RE = re.compile(
    r"(?<![A-Za-z0-9_])"
    r"(?:America|Europe|Asia|Africa|Australia|Pacific|Atlantic)"
    r"/(?:[A-Za-z]+_[A-Za-z_]+|[A-Za-z]{3,})"
    r"(?:/(?:[A-Za-z]+_[A-Za-z_]+|[A-Za-z]{3,}))?"
    r"(?![A-Za-z0-9_])",
    re.IGNORECASE,
)


def _location_tokens(text: str) -> list[str]:
    # Dots are dropped so "U.S." reads as "US" and "D.C." as "DC"; every other mark separates words.
    return _TOKEN_RE.findall(text.replace(".", "").replace("'", "").replace("’", ""))


def _match_entries(text: str) -> list[_Entry] | None:
    """Split text into known entries, longest phrase first; None if any word is not a known location word."""
    tokens = _location_tokens(text)
    lowered = [token.casefold() for token in tokens]
    entries: list[_Entry] = []
    i = 0
    while i < len(tokens):
        token = tokens[i]
        if len(token) == 2 and token.isupper() and lowered[i] not in _UPPER_CODE_LOWER_WORDS:
            # "TX", "ON", "IN", "DE": a state, province or country code, resolved against the city before it.
            entries.append(_Entry("code", token))
            i += 1
            continue
        for size in range(min(_MAX_PHRASE_WORDS, len(tokens) - i), 0, -1):
            entry = _PHRASES.get(tuple(lowered[i : i + size]))
            if entry is not None:
                entries.append(entry)
                i += size
                break
        else:
            return None
    return entries


def _city_candidates(city: _Entry) -> tuple[str, ...]:
    return _AMBIGUOUS_CITIES.get(city.name, city.countries)


def _resolve_code(city: _Entry, code: str) -> str | None:
    """Country for "City, XX", or None when the code does not fit the city or fits it in two ways."""
    candidates = _city_candidates(city)
    options: set[str] = set()
    if code in candidates:
        options.add(code)
    if code in US_STATE_CODES and "US" in candidates:
        options.add("US")
    if code in CA_PROVINCE_CODES and "CA" in candidates:
        options.add("CA")
    return options.pop() if len(options) == 1 else None


@dataclass
class _Segment:
    flags: set[str] = field(default_factory=set)
    countries: list[str] = field(default_factory=list)
    cities: list[str] = field(default_factory=list)
    eligible: list[str] = field(default_factory=list)
    has_global: bool = False
    # Countries of the cities and states named, and whether a city was named whose country is unknown.
    place_countries: list[str] = field(default_factory=list)
    has_place: bool = False
    unresolved_place: bool = False

    @property
    def is_empty(self) -> bool:
        return not (self.flags or self.countries or self.cities or self.eligible or self.has_global)


def _append_unique(items: list[str], values: tuple[str, ...] | list[str]) -> None:
    for value in values:
        if value not in items:
            items.append(value)


def _scoped_anywhere_indices(entries: list[_Entry]) -> set[int]:
    """Indices of 'anywhere' in the positive shape 'anywhere in [the] <country or region>'."""
    scoped: set[int] = set()
    for idx, entry in enumerate(entries):
        if entry.kind != "global" or entry.name != "anywhere":
            continue
        next_idx = idx + 1
        if next_idx < len(entries) and entries[next_idx].kind == "filler" and entries[next_idx].name == "in":
            target_idx = next_idx + 1
            if target_idx < len(entries) and entries[target_idx].kind == "filler" and entries[target_idx].name == "the":
                target_idx += 1
            if target_idx < len(entries) and entries[target_idx].kind in {"country", "region"}:
                scoped.add(idx)
    return scoped


_PLACE_NAME_RE = re.compile(r"[^\W\d_a-z][^\W\d_]*(?:[ '’-][^\W\d_a-z][^\W\d_]*){0,3}")
_NOT_PLACE_WORDS = frozenset({"not", "no", "non", "excluding", "except", "outside", "ex", "minus", "but"})


def _unlisted_city_segment(text: str) -> _Segment | None:
    """Read "Tirupati, India": a place name outside the city list, then a country written in full.

    Only the country is taken. The place must look like a name, and any listed city or state inside it ("Greater
    Noida") must be in that country; a workplace, region or excluding word makes the whole location unknown.
    """
    place, comma, country_text = text.strip().partition(",")
    if not comma or _PLACE_NAME_RE.fullmatch(place.strip()) is None:
        return None
    country = _match_entries(country_text)
    if country is None or len(country) != 1 or country[0].kind != "country" or len(country_text.strip()) <= 3:
        return None
    code = country[0].countries[0]
    lowered = [token.casefold() for token in _location_tokens(place)]
    if _NOT_PLACE_WORDS & set(lowered):
        return None
    for i in range(len(lowered)):
        for size in range(1, min(_MAX_PHRASE_WORDS, len(lowered) - i) + 1):
            entry = _PHRASES.get(tuple(lowered[i : i + size]))
            if entry is not None and (entry.kind not in {"city", "state"} or code not in _city_candidates(entry)):
                return None
    return _Segment(countries=[code], place_countries=[code], has_place=True)


def _parse_segment(text: str) -> _Segment | None:
    """Read one location; None when any word is unknown or a city disagrees with the state or country after it."""
    if _IANA_TZ_RE.search(text):
        return None
    entries = _match_entries(text)
    if entries is None:
        return _unlisted_city_segment(text)
    scoped_anywhere = _scoped_anywhere_indices(entries)
    segment = _Segment()
    meaningful = [(idx, entry) for idx, entry in enumerate(entries) if entry.kind != "filler"]
    city_countries: list[str | None] = []
    previous: _Entry | None = None
    for idx, entry in meaningful:
        if entry.kind == "code" and previous is not None and previous.kind in {"state", "country"}:
            # "Bangalore, Karnataka, IN" or "Bangalore, India, IN": after a full state or country name, a code can only
            # be that place's own country. "United States, IN" stays unknown.
            if entry.name != previous.countries[0]:
                return None
        elif entry.kind == "code":
            if previous is None or previous.kind != "city":
                return None
            resolved = _resolve_code(previous, entry.name)
            if resolved is None:
                return None
            city_countries[-1] = resolved
        elif entry.kind in {"state", "country"} and previous is not None and previous.kind == "city":
            if entry.countries[0] not in _city_candidates(previous):
                return None
            city_countries[-1] = entry.countries[0]
        elif (
            entry.kind == "country"
            and previous is not None
            and previous.kind in {"state", "code"}
            and entry.countries[0] not in segment.countries
            and entry.countries[0] not in city_countries
        ):
            return None

        if entry.kind == "flag":
            segment.flags.add(entry.name)
        elif entry.kind == "global":
            if idx not in scoped_anywhere:
                segment.has_global = True
        elif entry.kind == "city":
            _append_unique(segment.cities, [entry.name])
            city_countries.append(entry.countries[0] if entry.countries else None)
            segment.has_place = True
        elif entry.kind == "state":
            _append_unique(segment.countries, entry.countries)
            _append_unique(segment.place_countries, entry.countries)
            segment.has_place = True
        elif entry.kind == "country":
            _append_unique(segment.countries, entry.countries)
            _append_unique(segment.eligible, entry.countries)
        elif entry.kind == "region":
            _append_unique(segment.eligible, entry.countries)
        previous = entry
    resolved_cities = [code for code in city_countries if code is not None]
    _append_unique(segment.countries, resolved_cities)
    _append_unique(segment.place_countries, resolved_cities)
    segment.unresolved_place = len(resolved_cities) < len(city_countries)
    return segment


def _segment_type(segment: _Segment) -> RemoteType | None:
    if len(segment.flags) != 1:
        return None
    return cast(RemoteType, next(iter(segment.flags)))


def _segment_eligible(segment: _Segment) -> list[str] | None:
    """Eligible countries of a remote location, or None when the places named do not settle it.

    Country and region words give the list, and every city or state named must lie inside it ("Remote - London,
    UK"). A city or state outside the list, or with no country, makes it unknown ("Remote - India or California").
    Worldwide words give '*' only when no country, region or place is named (except scoped 'anywhere in [the] ...').
    """
    if segment.unresolved_place:
        return None
    if segment.has_global:
        if segment.eligible or segment.has_place:
            return None
        return ["*"]
    if segment.eligible:
        if any(code not in segment.eligible for code in segment.place_countries):
            return None
        return list(segment.eligible)
    return None


@dataclass(frozen=True)
class LocationFields:
    """Remote type, countries, cities and eligible countries read from a location; None means unknown."""

    remote_type: RemoteType | None = None
    countries: list[str] | None = None
    cities: list[str] | None = None
    eligible_countries: list[str] | None = None


def _from_alternatives(segments: list[_Segment]) -> LocationFields:
    """Combine "A; B" alternatives: a remote type only when every alternative has the same single one."""
    types = {_segment_type(segment) for segment in segments}
    remote_type = types.pop() if len(types) == 1 else None
    if any(len(segment.flags) > 1 for segment in segments):
        remote_type = None
    eligible: list[str] | None = None
    if remote_type == "remote":
        per_segment = [_segment_eligible(segment) for segment in segments]
        if all(value is not None for value in per_segment):
            eligible = []
            for value in per_segment:
                _append_unique(eligible, value or [])
            if "*" in eligible:
                eligible = ["*"] if len(eligible) == 1 else None
    countries: list[str] = []
    cities: list[str] = []
    for segment in segments:
        _append_unique(countries, segment.countries)
        _append_unique(cities, segment.cities)
    # A partial list would hide the posting from a filter on the missing country ("London; Dublin").
    countries_known = not any(segment.unresolved_place for segment in segments)
    return LocationFields(
        remote_type=remote_type,
        countries=(countries or None) if countries_known else None,
        cities=cities or None,
        eligible_countries=eligible,
    )


_TITLE_BRACKET_RE = re.compile(r"[(\[]([^()\[\]]{1,80})[)\]]")
_TITLE_SPLIT_RE = re.compile(r"\s[-/|]\s|[–—|]")


_TITLE_MARK_RE = re.compile(r"\x00(\d+)\x00")


def _mentions_location(text: str) -> bool:
    """True when any word or phrase in text is a place, region or workplace word."""
    lowered = [token.casefold() for token in _location_tokens(text)]
    for i in range(len(lowered)):
        for size in range(min(_MAX_PHRASE_WORDS, len(lowered) - i), 0, -1):
            entry = _PHRASES.get(tuple(lowered[i : i + size]))
            if entry is not None and entry.kind != "filler":
                return True
    return False


def _readable(text: str) -> _Segment | None:
    segment = _parse_segment(text) if text.strip() else None
    return segment if segment is not None and not segment.is_empty else None


def _title_segments(title: str) -> list[_Segment] | None:
    """Parts of the title that read entirely as a location, such as "(Remote, US)" or "- Bengaluru".

    None means the title says something about location that cannot be read, and then nothing is taken from it: an
    IANA time zone, a part that mentions a place or workplace word without reading as a location ("Remote Sensing
    Scientist"), or any unreadable part or bracket once a location part has been read (except a single trailing
    role-title part after a leading location such as "Remote, EMEA - Backend Engineer"). A bracket that mentions no
    place inside a leading non-location part ("Backend Engineer (Python) - Bengaluru") is ignored.
    """
    if len(title) > _MAX_TITLE_LOCATION_CHARS:
        return []
    if _IANA_TZ_RE.search(title):
        return None
    brackets: list[str] = []

    def _mark(match: re.Match[str]) -> str:
        brackets.append(match.group(1))
        return f" \x00{len(brackets) - 1}\x00 "

    masked = _TITLE_BRACKET_RE.sub(_mark, title)
    pieces = _TITLE_SPLIT_RE.split(masked)
    segments: list[_Segment] = []
    seen_location = False
    seen_title_head = False
    for idx, piece in enumerate(pieces):
        remainder = _TITLE_MARK_RE.sub(" ", piece)
        piece_segment = _readable(remainder)
        bracket_indices = _TITLE_MARK_RE.findall(piece)
        if piece_segment is not None:
            seen_location = True
            segments.append(piece_segment)
            for index in bracket_indices:
                bracket = brackets[int(index)]
                bracket_segment = _readable(bracket)
                if bracket_segment is None:
                    return None
                segments.append(bracket_segment)
            continue

        if _mentions_location(remainder):
            return None
        if seen_location:
            is_trailing_title = (
                not seen_title_head
                and idx == len(pieces) - 1
                and not bracket_indices
                and _role_family_from_head(_normalize_title_clause(remainder)) is not None
            )
            if not is_trailing_title:
                return None
        else:
            seen_title_head = True
            for index in bracket_indices:
                bracket = brackets[int(index)]
                bracket_segment = _readable(bracket)
                if bracket_segment is not None:
                    seen_location = True
                    segments.append(bracket_segment)
                elif seen_location or _mentions_location(bracket):
                    return None
    return segments


def _merge_segments(segments: list[_Segment]) -> _Segment:
    merged = _Segment()
    for segment in segments:
        merged.flags |= segment.flags
        merged.has_global = merged.has_global or segment.has_global
        merged.has_place = merged.has_place or segment.has_place
        merged.unresolved_place = merged.unresolved_place or segment.unresolved_place
        _append_unique(merged.countries, segment.countries)
        _append_unique(merged.cities, segment.cities)
        _append_unique(merged.eligible, segment.eligible)
        _append_unique(merged.place_countries, segment.place_countries)
    return merged


@lru_cache(maxsize=1024)
def read_location(title: str, location_raw: str | None) -> LocationFields:
    """Read location fields from the location field, or from the title when the field is empty."""
    if location_raw is not None and location_raw.strip():
        if len(location_raw) > _MAX_LOCATION_CHARS:
            return LocationFields()
        segments: list[_Segment] = []
        for part in _LOCATION_SPLIT_RE.split(location_raw):
            if not part.strip():
                continue
            segment = _parse_segment(part)
            if segment is None:
                return LocationFields()
            segments.append(segment)
        return _from_alternatives(segments) if segments else LocationFields()

    title_segments = _title_segments(title or "")
    if not title_segments:
        return LocationFields()
    return _from_alternatives([_merge_segments(title_segments)])


def extract_remote_type(title: str, location_raw: str | None, description: str = "") -> RemoteType | None:
    """Workplace type from the location field, or the title when it is empty; never from the description."""
    _ = description
    return read_location(title, location_raw).remote_type


def extract_locations(
    title: str,
    location_raw: str | None,
    description: str = "",
    *,
    remote_type: RemoteType | None = None,
) -> tuple[list[str] | None, list[str] | None, list[str] | None]:
    """(countries, cities, eligible countries) from the location field or the title; never the description."""
    _ = (description, remote_type)
    fields = read_location(title, location_raw)
    return fields.countries, fields.cities, fields.eligible_countries


# ---------- Salary: the source's salary field only ----------
#
# Salary is read from the source's own salary field (the adapters' `pay`), which has a regular shape such as
# "INR 150000 - 250000 (1 MONTH)" or "USD 120000 (per-year-salary)". The whole field must match the grammar below;
# otherwise the bounds are unknown and the text is kept. The description is never read for salary: money in
# prose is as often a budget, a perk or a funding round as it is pay.

_MAX_PAY_CHARS = 200
_KNOWN_CURRENCY_CODES = frozenset(["INR", "USD", "EUR", "GBP", "SGD", "CAD", "AUD", "NZD", "HKD", "CHF", "JPY", "AED"])
_DOLLAR_CODES = frozenset(["USD", "CAD", "AUD", "SGD", "NZD", "HKD"])
_SPECIFIC_SYMBOLS: dict[str, str] = {
    "₹": "INR",
    "rs": "INR",
    "€": "EUR",
    "£": "GBP",
    "us$": "USD",
    "s$": "SGD",
    "c$": "CAD",
    "ca$": "CAD",
    "a$": "AUD",
    "au$": "AUD",
}
_SCALES: dict[str, float] = {
    "k": 1e3,
    "l": 1e5,
    "lpa": 1e5,
    "lakh": 1e5,
    "lakhs": 1e5,
    "lac": 1e5,
    "lacs": 1e5,
    "cr": 1e7,
    "crore": 1e7,
    "crores": 1e7,
}
_PERIOD_WORDS: dict[str, str] = {
    "yr": "year",
    "year": "year",
    "years": "year",
    "annum": "year",
    "annual": "year",
    "annually": "year",
    "yearly": "year",
    "pa": "year",
    "mo": "month",
    "month": "month",
    "months": "month",
    "monthly": "month",
    "wk": "week",
    "week": "week",
    "weeks": "week",
    "weekly": "week",
    "day": "day",
    "days": "day",
    "daily": "day",
    "hr": "hour",
    "hour": "hour",
    "hours": "hour",
    "hourly": "hour",
}

_CUR = r"₹|rs\.?|(?:us|ca|au|s|c|a)?\$|€|£|[a-z]{3}"
# The last group is always three digits: western 1,234,567 or Indian 12,34,567. "45,50" (a decimal comma) is not a
# number here, so the salary is unknown rather than 100 times too high.
_NUM = r"\d{1,2}(?:,\d{2})+,\d{3}(?:\.\d{1,2})?|\d{1,3}(?:,\d{3})+(?:\.\d{1,2})?|\d{1,12}(?:\.\d{1,2})?"
_SCALE = r"k|lpa|lakhs?|lacs?|crores?|cr|l"
_UNIT = r"years?|annum|annual|months?|weeks?|days?|hours?|yr|mo|wk|hr"
_PERIOD = (
    rf"\(\s?1\s(?P<p_ashby>{_UNIT})\s?\)"
    rf"|\(\s?(?P<p_paren>{_UNIT})\s?\)"
    rf"|\(?\s?per-(?P<p_lever>year|month|week|day|hour)-(?:salary|wage)\s?\)?"
    rf"|/\s?(?P<p_slash>{_UNIT})"
    rf"|per\s(?P<p_per>{_UNIT})"
    rf"|an?\s(?P<p_a>year|month|week|day|hour)"
    r"|(?P<p_adverb>annually|yearly|monthly|weekly|daily|hourly)"
    r"|(?P<p_pa>p\.?\s?a\.?)"
)
_PAY_RE = re.compile(
    rf"(?:(?P<pre1>{_CUR})\s?)?"
    r"(?P<upto>up\sto\s)?"
    rf"(?:(?P<pre2>{_CUR})\s?)?"
    rf"(?P<n1>{_NUM})\s?(?P<s1>{_SCALE})?(?![a-z])"
    rf"(?:\s?(?:-|to)\s?(?:(?P<pre3>{_CUR})\s?)?(?P<n2>{_NUM})\s?(?P<s2>{_SCALE})?(?![a-z]))?"
    r"(?:\s?\(?(?P<suffix>[a-z]{3})\)?(?![a-z]))?"
    rf"(?:\s?(?:{_PERIOD}))?",
    re.IGNORECASE,
)


_PERIOD_GROUPS = ("p_ashby", "p_paren", "p_lever", "p_slash", "p_per", "p_a", "p_adverb")


@dataclass(frozen=True)
class _PayPart:
    currency: str | None
    period: str | None
    raw_min: float | None
    raw_max: float


def _resolve_currency(signals: list[str]) -> tuple[bool, str | None]:
    """(ok, currency). A $ sign defers to a dollar currency code next to it; any other disagreement is not ok."""
    specific: set[str] = set()
    generic_dollar = False
    for signal in signals:
        key = signal.casefold().rstrip(".")
        if key == "$":
            generic_dollar = True
        elif key in _SPECIFIC_SYMBOLS:
            specific.add(_SPECIFIC_SYMBOLS[key])
        elif key.upper() in _KNOWN_CURRENCY_CODES:
            specific.add(key.upper())
        else:
            return False, None
    if len(specific) > 1:
        return False, None
    if specific:
        currency = specific.pop()
        if generic_dollar and currency not in _DOLLAR_CODES:
            return False, None
        return True, currency
    return True, "USD" if generic_dollar else None


def _parse_number(text: str) -> float | None:
    value = float(text.replace(",", ""))
    return value if math.isfinite(value) else None


def _parse_pay_part(text: str) -> _PayPart | None:
    """Parse one salary-field part; None unless the whole part matches the grammar."""
    match = _PAY_RE.fullmatch(" ".join(text.replace("\u2013", "-").replace("\u2014", "-").split()))
    if match is None:
        return None
    signals = [value for value in (match["pre1"], match["pre2"], match["pre3"], match["suffix"]) if value]
    ok, currency = _resolve_currency(signals)
    if not ok:
        return None
    if match["upto"] and match["n2"]:
        return None

    s1 = (match["s1"] or "").casefold()
    s2 = (match["s2"] or "").casefold()
    if not s1 and match["n2"]:
        s1 = s2
    first = _parse_number(match["n1"])
    second = _parse_number(match["n2"]) if match["n2"] else None
    if first is None or (match["n2"] and second is None):
        return None
    first *= _SCALES.get(s1, 1.0)
    if second is not None:
        second *= _SCALES.get(s2, 1.0)

    period_word = next((match[group] for group in _PERIOD_GROUPS if match[group]), None)
    period = _PERIOD_WORDS.get(period_word.casefold()) if period_word else None
    if match["p_pa"]:
        period = "year"
    if "lpa" in (s1, s2):
        if period not in (None, "year"):
            return None
        period = "year"

    if match["upto"]:
        return _PayPart(currency=currency, period=period, raw_min=None, raw_max=first)
    if second is None:
        return _PayPart(currency=currency, period=period, raw_min=first, raw_max=first)
    if first > second:
        return None
    return _PayPart(currency=currency, period=period, raw_min=first, raw_max=second)


def _to_annual_inr(
    raw: float | None, *, period: str, currency: str, fx: FxConfig, config: ExtractionConfig
) -> tuple[bool, int | None]:
    """(plausible, annual INR). Not plausible means the whole salary is unknown."""
    if raw is None:
        return True, None
    annual_raw = raw * fx.periods[period]
    if not (config.min_plausible_raw_annual <= annual_raw <= config.max_plausible_raw_annual):
        return False, None
    rate = fx.inr_per.get(currency)
    if rate is None:
        return True, None
    annual_inr = annual_raw * rate
    if not math.isfinite(annual_inr) or not (
        config.min_plausible_annual_inr <= annual_inr <= config.max_plausible_annual_inr
    ):
        return False, None
    return True, int(round(annual_inr))


def convert_salary_bounds_to_inr(
    raw_min: float | None,
    raw_max: float | None,
    *,
    currency: str | None,
    period: str | None,
    original_text: str | None = None,
    fx: FxConfig | None = None,
    extraction_config: ExtractionConfig | None = None,
) -> SalaryExtraction:
    """Convert raw salary bounds, currency, and period to annual INR with plausibility checks."""
    norm_currency = currency.strip().upper() if isinstance(currency, str) and currency.strip() else None
    norm_period = period.strip().lower() if isinstance(period, str) and period.strip() else None
    clean_original = original_text.strip() if isinstance(original_text, str) and original_text.strip() else None

    if raw_min is None and raw_max is None:
        return SalaryExtraction(original_text=clean_original, currency=norm_currency, period=norm_period)
    if (
        (raw_min is not None and (not math.isfinite(raw_min) or raw_min < 0))
        or (raw_max is not None and (not math.isfinite(raw_max) or raw_max < 0))
        or (raw_min is not None and raw_max is not None and raw_min > raw_max)
    ):
        return SalaryExtraction(original_text=clean_original)

    active_fx = load_fx() if fx is None else fx
    config = _default_extraction_config() if extraction_config is None else extraction_config
    if norm_currency is None or norm_period is None or norm_period not in active_fx.periods:
        return SalaryExtraction(original_text=clean_original, currency=norm_currency, period=norm_period)

    ok_min, min_inr = _to_annual_inr(raw_min, period=norm_period, currency=norm_currency, fx=active_fx, config=config)
    ok_max, max_inr = _to_annual_inr(raw_max, period=norm_period, currency=norm_currency, fx=active_fx, config=config)
    if not (ok_min and ok_max):
        return SalaryExtraction(original_text=clean_original, currency=norm_currency, period=norm_period)
    return SalaryExtraction(
        min_inr=min_inr,
        max_inr=max_inr,
        original_text=clean_original,
        currency=norm_currency,
        period=norm_period,
        raw_min=raw_min,
        raw_max=raw_max,
    )


def extract_salary(
    pay: str | None,
    *,
    fx: FxConfig | None = None,
    extraction_config: ExtractionConfig | None = None,
) -> SalaryExtraction:
    """Salary from the source's salary field, as annual INR via `fx`; the original text is always kept."""
    if pay is None or not pay.strip():
        return SalaryExtraction()
    original = pay.strip()
    unknown = SalaryExtraction(original_text=original)
    if len(original) > _MAX_PAY_CHARS:
        return unknown

    parts = [_parse_pay_part(part) for part in original.split(";") if part.strip()]
    if not parts or any(part is None for part in parts):
        return unknown
    parsed = [part for part in parts if part is not None]
    currencies = {part.currency for part in parsed}
    periods = {part.period for part in parsed}
    if len(currencies) != 1 or len(periods) != 1:
        return unknown
    currency = currencies.pop()
    period = periods.pop()
    mins = [part.raw_min for part in parsed if part.raw_min is not None]
    raw_min = min(mins) if len(mins) == len(parsed) else None
    raw_max = max(part.raw_max for part in parsed)

    return convert_salary_bounds_to_inr(
        raw_min,
        raw_max,
        currency=currency,
        period=period,
        original_text=original,
        fx=fx,
        extraction_config=extraction_config,
    )


# ---------- Whole posting ----------


def extract_rules(
    *,
    title: str,
    description: str,
    location_raw: str | None = None,
    pay: str | None = None,
    fx: FxConfig | None = None,
) -> ExtractedFields:
    """Run the high-precision rules for every filter column; anything the rules cannot read stays unknown."""
    location = read_location(title, location_raw)
    salary = extract_salary(pay, fx=fx)
    return ExtractedFields(
        title_norm=extract_title_norm(title),
        role_family=extract_role_family(title),
        seniority=extract_seniority(title, description),
        min_years=extract_min_years(title, description),
        remote_type=location.remote_type,
        countries=location.countries,
        cities=location.cities,
        eligible_countries=location.eligible_countries,
        salary_min_inr=salary.min_inr,
        salary_max_inr=salary.max_inr,
        salary_text=salary.original_text,
        salary_currency=salary.currency,
        salary_period=salary.period,
        visa_sponsorship=extract_visa_sponsorship(description),
        skills=extract_skills(f"{title}\n{description}"),
    )


def extract_rules_from_posting(
    posting: RawPosting | NormalizedPosting,
    *,
    fx: FxConfig | None = None,
) -> ExtractedFields:
    """Run rules extraction on a RawPosting or NormalizedPosting."""
    location_raw = posting.location if isinstance(posting, RawPosting) else posting.location_raw
    return extract_rules(
        title=posting.title,
        description=posting.description,
        location_raw=location_raw,
        pay=posting.pay,
        fx=fx,
    )
