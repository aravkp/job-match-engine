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


# ---------- Role family ----------

_ROLE_FAMILY_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "engineering_management",
        re.compile(
            r"\b(?:engineering\s+manager|engineer\s+manager|eng\.?\s+(?:manager|mgr\.?)|"
            r"software\s+development\s+manager|"
            r"vp\s+(?:of\s+)?engineering|vice\s+president\s+(?:of\s+)?engineering|"
            r"director\s+(?:of\s+)?engineering|head\s+of\s+engineering|tech\s+lead\s+manager|cto|"
            r"chief\s+technology\s+officer)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "ml_ai",
        re.compile(
            r"\b(?:machine\s+learning|ml\s+engineer|ai\s+engineer|llm\s+engineer|nlp\s+engineer|"
            r"computer\s+vision|deep\s+learning|applied\s+scientist|research\s+scientist|"
            r"generative\s+ai|ai\s+researcher)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "data_engineering",
        re.compile(
            r"\b(?:data\s+engineer|analytics\s+engineer|data\s+platform\s+engineer|"
            r"etl\s+engineer|big\s+data\s+engineer)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "data_science",
        re.compile(
            r"\b(?:data\s+scientist|decision\s+scientist|quantitative\s+(?:researcher|analyst))\b",
            re.IGNORECASE,
        ),
    ),
    (
        "data_analytics",
        re.compile(
            r"\b(?:data\s+analyst|bi\s+analyst|business\s+intelligence\s+(?:analyst|engineer)|"
            r"product\s+analyst|analytics\s+specialist)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "devops_sre",
        re.compile(
            r"\b(?:devops|site\s+reliability|sre|infrastructure\s+engineer|cloud\s+engineer|"
            r"platform\s+engineer|release\s+engineer|build\s+engineer)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "security",
        re.compile(
            r"\b(?:security\s+engineer|application\s+security|appsec|infosec|cybersecurity|"
            r"security\s+analyst|penetration\s+tester|detection\s+engineer)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "qa_test",
        re.compile(
            r"\b(?:qa\s+engineer|quality\s+assurance|sdet|test\s+engineer|"
            r"automation\s+engineer|qa\s+analyst|software\s+tester)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "embedded_firmware",
        re.compile(
            r"\b(?:embedded\s+(?:software\s+)?(?:engineer|developer)|firmware\s+engineer|"
            r"fpga\s+engineer|asic\s+engineer|rtos\s+engineer)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "mobile",
        re.compile(
            r"\b(?:ios\s+(?:engineer|developer)|android\s+(?:engineer|developer)|"
            r"mobile\s+(?:software\s+)?(?:engineer|developer)|react\s+native\s+(?:engineer|developer)|"
            r"flutter\s+(?:engineer|developer))\b",
            re.IGNORECASE,
        ),
    ),
    (
        "fullstack",
        re.compile(
            r"\b(?:full[-\s]?stack(?:\s+(?:software\s+)?(?:engineer|developer))?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "frontend",
        re.compile(
            r"\b(?:front[-\s]?end(?:\s+(?:software\s+)?(?:engineer|developer))?|"
            r"ui\s+(?:software\s+)?(?:engineer|developer))\b",
            re.IGNORECASE,
        ),
    ),
    (
        "backend",
        re.compile(
            r"\b(?:back[-\s]?end(?:\s+(?:software\s+)?(?:engineer|developer))?|"
            r"server[-\s]?side\s+(?:engineer|developer)|api\s+(?:engineer|developer)|"
            r"distributed\s+systems\s+engineer)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "product",
        re.compile(
            r"\b(?:product\s+manager|technical\s+product\s+manager|product\s+owner|"
            r"associate\s+product\s+manager)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "design",
        re.compile(
            r"\b(?:product\s+designer|ux\s+designer|ui/ux\s+designer|ux\s+researcher|"
            r"interaction\s+designer)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "software",
        re.compile(
            r"\b(?:software\s+(?:development\s+)?engineer|software\s+developer|sde|swe|"
            r"member\s+of\s+technical\s+staff|application\s+developer)\b",
            re.IGNORECASE,
        ),
    ),
)


def extract_role_family(title: str) -> str | None:
    """Infer a canonical role family strictly from explicit title cues; return None if unclear."""
    norm = extract_title_norm(title)
    if norm is None:
        return None
    for family, pattern in _ROLE_FAMILY_RULES:
        if pattern.search(norm):
            return family
    return None


# ---------- Seniority ----------

_SENIORITY_RULES: tuple[tuple[Seniority, re.Pattern[str]], ...] = (
    (
        "intern",
        re.compile(r"\b(?:intern|internship|co-op|coop|apprentice)\b", re.IGNORECASE),
    ),
    (
        "manager",
        re.compile(
            r"\b(?:engineering\s+manager|engineer\s+manager|eng\.?\s+(?:manager|mgr\.?)|"
            r"software\s+development\s+manager|"
            r"product\s+manager|director|vp|vice\s+president|head\s+of|cto|"
            r"chief\s+technology\s+officer)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "staff_plus",
        re.compile(
            r"\b(?:(?<!of\s)(?<!technical\s)staff"
            r"(?!\s+(?:accountant|assistant|coordinator|nurse|recruiter|member|writer|attorney|counsel|ing\b))|"
            r"principal|distinguished|fellow|solutions?\s+architect|"
            r"software\s+architect|enterprise\s+architect|l6|l7|ic5|ic6)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "senior",
        re.compile(
            r"\b(?:senior|sr\.?|tech\s+lead|lead\s+(?:software|backend|frontend|full[-\s]?stack|"
            r"data|ml|ai|platform|security|qa|mobile|product|design)?\s*(?:engineer|developer|scientist|"
            r"architect|designer)|iii|iv|l5|level\s+3|ic4)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "mid",
        re.compile(
            r"\b(?:mid[-\s]?level|intermediate|sde[-\s]?(?:ii|2)|swe[-\s]?(?:ii|2)|"
            r"engineer[-\s]?(?:ii|2)|developer[-\s]?(?:ii|2)|level\s+2|l4)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "entry",
        re.compile(
            r"\b(?:junior|jr\.?|entry[-\s]?level|new\s+grad(?:uate)?|graduate\s+(?:engineer|developer)|"
            r"fresher|associate\s+(?:software|engineer|developer|product|data|analyst|qa)|"
            r"sde[-\s]?(?:i|1)|swe[-\s]?(?:i|1)|engineer[-\s]?(?:i|1)|developer[-\s]?(?:i|1)|"
            r"level\s+1|l3)\b",
            re.IGNORECASE,
        ),
    ),
)
_SENIORITY_ASSISTANT_TO_RE = re.compile(
    r"\b(?:assistant|aide)\s+to\b",
    re.IGNORECASE,
)


def extract_seniority(title: str, description: str = "") -> Seniority | None:
    """Extract seniority level strictly from the posting title; return None if unclear."""
    _ = description
    if len(title) > _MAX_TITLE_CHARS or _SENIORITY_ASSISTANT_TO_RE.search(title):
        return None
    for level, pattern in _SENIORITY_RULES:
        if pattern.search(title):
            return level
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
for _phrase in ("worldwide", "anywhere", "global", "globally", "world"):
    _add_phrase(_phrase, _Entry("global", "*"))
for _phrase in ("only", "and", "or", "in", "within", "the", "based", "fully"):
    _add_phrase(_phrase, _Entry("filler", _phrase))

_UPPER_CODE_LOWER_WORDS = frozenset({"us", "uk", "eu"})
_TOKEN_RE = re.compile(r"[^\W\d_]+|\d+")
_LOCATION_SPLIT_RE = re.compile(r"[;|\n]")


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


def _parse_segment(text: str) -> _Segment | None:
    """Read one location; None when any word is unknown or a city disagrees with the state or country after it."""
    entries = _match_entries(text)
    if entries is None:
        return None
    segment = _Segment()
    meaningful = [entry for entry in entries if entry.kind != "filler"]
    city_countries: list[str | None] = []
    previous: _Entry | None = None
    for entry in meaningful:
        if entry.kind == "code":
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
    Worldwide words give '*' only when no place at all is named.
    """
    if segment.unresolved_place:
        return None
    if segment.eligible:
        if any(code not in segment.eligible for code in segment.place_countries):
            return None
        return list(segment.eligible)
    if segment.has_place:
        return None
    if segment.has_global:
        return ["*"]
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

    None means the title says something about location that cannot be read, and then nothing is taken from it: a part
    that mentions a place or workplace word without reading as a location ("Remote Sensing Scientist"), or a bracket
    attached to a location part that does not read ("Remote - Europe (excluding UK)"). A bracket that mentions no
    place, inside a part that is not a location ("Backend Engineer (Python)"), is ignored.
    """
    if len(title) > _MAX_TITLE_LOCATION_CHARS:
        return []
    brackets: list[str] = []

    def _mark(match: re.Match[str]) -> str:
        brackets.append(match.group(1))
        return f" \x00{len(brackets) - 1}\x00 "

    masked = _TITLE_BRACKET_RE.sub(_mark, title)
    segments: list[_Segment] = []
    for piece in _TITLE_SPLIT_RE.split(masked):
        remainder = _TITLE_MARK_RE.sub(" ", piece)
        piece_segment = _readable(remainder)
        if piece_segment is not None:
            segments.append(piece_segment)
        elif _mentions_location(remainder):
            return None
        for index in _TITLE_MARK_RE.findall(piece):
            bracket = brackets[int(index)]
            bracket_segment = _readable(bracket)
            if bracket_segment is not None:
                segments.append(bracket_segment)
            elif piece_segment is not None or _mentions_location(bracket):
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

    active_fx = load_fx() if fx is None else fx
    config = _default_extraction_config() if extraction_config is None else extraction_config
    if currency is None or period is None or period not in active_fx.periods:
        return SalaryExtraction(original_text=original, currency=currency, period=period)

    ok_min, min_inr = _to_annual_inr(raw_min, period=period, currency=currency, fx=active_fx, config=config)
    ok_max, max_inr = _to_annual_inr(raw_max, period=period, currency=currency, fx=active_fx, config=config)
    if not (ok_min and ok_max):
        return SalaryExtraction(original_text=original, currency=currency, period=period)
    return SalaryExtraction(
        min_inr=min_inr,
        max_inr=max_inr,
        original_text=original,
        currency=currency,
        period=period,
        raw_min=raw_min,
        raw_max=raw_max,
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
