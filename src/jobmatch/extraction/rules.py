"""Rule-based structured extractor for all posting filter columns."""

from __future__ import annotations

import math
import re
from functools import lru_cache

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
    if not title or not title.strip():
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
    if _SENIORITY_ASSISTANT_TO_RE.search(title):
        return None
    for level, pattern in _SENIORITY_RULES:
        if pattern.search(title):
            return level
    return None


# ---------- Minimum years ----------

_EXP_PREFERRED_TAIL_RE = re.compile(
    r"(?:\bis\s+(?:a\s+)?(?:plus|bonus|preferred)|preferred|nice\s+to\s+have|desired)\b",
    re.IGNORECASE,
)
_EXP_COMPANY_RE = re.compile(
    r"\b(?:our|ours|we've|we\s+have|team|teams|founders?|co-?founders?|company|companies|"
    r"organization|firm|agency|studio|combined|collective(?:ly)?|between\s+us|founded|established|"
    r"ceo|cto|mentors?|clients?|customers?)\b",
    re.IGNORECASE,
)
_EXP_NEG_CUE_PREFIX_RE = re.compile(
    r"\b(?:not|no|without|never|don['’]t|do\s+not|doesn['’]t|does\s+not)\s+$",
    re.IGNORECASE,
)
_EXP_CUED_PATTERN = re.compile(
    r"\b(?:minimum(?:\s+of)?|min\.?|at\s+least|requires?|requiring|required(?:\s+to\s+have)?|must\s+have|"
    r"you\s+(?:have|bring|possess)|candidates?\s+(?:must|should)\s+(?:have|bring)|"
    r"(?:requirements?|qualifications?)\s*[:\-])\s*(?:[:\-]\s*)?"
    r"(?:(?:a\s+)?minimum\s+of\s+|at\s+least\s+)?"
    r"(\d{1,2})\s*(?:\+|plus)?\s*(?:(?:-|to|–|—)\s*(\d{1,2})\s*)?(?:years?|yrs?)"
    r"(?:\s+of)?(?:\s+[A-Za-z0-9+#./-]+){0,5}\s+experience\b",
    re.IGNORECASE,
)
_EXP_COLON_PATTERN = re.compile(
    r"\b(?:minimum\s+)?(?:years\s+of\s+)?experience\s*[:\-]\s*"
    r"(\d{1,2})(?:\s*(?:\+|(?:-|to|–|—)\s*(\d{1,2})))?\s*(?:years?|yrs?)\b",
    re.IGNORECASE,
)
_EXP_SUFFIX_REQ_PATTERN = re.compile(
    r"\b(\d{1,2})\s*(?:\+|plus)?\s*(?:(?:-|to|–|—)\s*(\d{1,2})\s*)?(?:years?|yrs?)"
    r"(?:\s+of)?(?:\s+[A-Za-z0-9+#./-]+){0,5}\s+experience\s+(?:is\s+|are\s+)?required\b",
    re.IGNORECASE,
)
_EXP_SENTENCE_SPLIT_RE = re.compile(r"(?<![Mm]in)(?<!\d)\.(?!\d)|[!?\n;]+")


def extract_min_years(title: str, description: str) -> int | None:
    """Extract required minimum years of candidate experience; take smallest if several differ."""
    combined = f"{title}\n{description}"
    found_years: list[int] = []
    for sentence in _EXP_SENTENCE_SPLIT_RE.split(combined):
        sent = sentence.strip()
        if not sent or _EXP_COMPANY_RE.search(sent):
            continue

        for pattern in (_EXP_CUED_PATTERN, _EXP_COLON_PATTERN, _EXP_SUFFIX_REQ_PATTERN):
            for match in pattern.finditer(sent):
                prefix = sent[max(0, match.start() - 24) : match.start()]
                if _EXP_NEG_CUE_PREFIX_RE.search(prefix):
                    continue
                tail = sent[match.end() : min(len(sent), match.end() + 40)]
                if _EXP_PREFERRED_TAIL_RE.search(tail):
                    continue

                low = int(match.group(1))
                high_group = match.group(2) if match.lastindex and match.lastindex >= 2 else None
                if high_group is not None:
                    high = int(high_group)
                    if low > high or high > 25:
                        continue
                if 0 <= low <= 25:
                    found_years.append(low)
    return min(found_years) if found_years else None


# ---------- Remote type ----------

_REMOTE_NEGATED_RE = re.compile(
    r"\b(?:not\s+(?:a\s+)?remote|no\s+remote|non[-\s]?remote)\b",
    re.IGNORECASE,
)
_HYBRID_RE = re.compile(
    r"\b(?:hybrid(?:\s+(?:work|role|model|schedule|position|remote))?|"
    r"\d+\s+days?\s+(?:a\s+week\s+)?in[-\s]?office)\b",
    re.IGNORECASE,
)
_REMOTE_LOCATION_RE = re.compile(r"\bremote(?![-\s]?friendly\b)\b|\bwfh\b|\bwork\s+from\s+home\b", re.IGNORECASE)
_ONSITE_TOKEN_RE = re.compile(r"\b(?:on[-\s]?site|in[-\s]?office|in[-\s]?person)\b", re.IGNORECASE)


def _classify_remote_header(text: str) -> RemoteType | None:
    if _REMOTE_NEGATED_RE.search(text):
        return "onsite"
    if _HYBRID_RE.search(text):
        return "hybrid"
    if _ONSITE_TOKEN_RE.search(text):
        return "onsite"
    if _REMOTE_LOCATION_RE.search(text):
        return "remote"
    return None


def extract_remote_type(title: str, location_raw: str | None, description: str = "") -> RemoteType | None:
    """Classify workplace arrangement strictly from location_raw and title; never from description."""
    _ = description
    if location_raw:
        loc_hit = _classify_remote_header(location_raw)
        if loc_hit is not None:
            return loc_hit

    return _classify_remote_header(title)


# ---------- Countries, cities, eligible countries ----------

_COUNTRY_ALIASES: dict[str, str] = {
    "india": "IN",
    "united states": "US",
    "united states of america": "US",
    "usa": "US",
    "u.s.a.": "US",
    "u.s.": "US",
    "us": "US",
    "united kingdom": "GB",
    "uk": "GB",
    "u.k.": "GB",
    "great britain": "GB",
    "england": "GB",
    "scotland": "GB",
    "canada": "CA",
    "germany": "DE",
    "deutschland": "DE",
    "france": "FR",
    "netherlands": "NL",
    "the netherlands": "NL",
    "holland": "NL",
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
    "ukraine": "UA",
    "estonia": "EE",
    "hungary": "HU",
    "greece": "GR",
    "turkey": "TR",
}

_US_STATE_CODES: frozenset[str] = frozenset(
    {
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
    }
)

# Canonical city -> (aliases, default ISO country code)
_CITY_SPEC: dict[str, tuple[tuple[str, ...], str]] = {
    "Bengaluru": (("bengaluru", "bangalore"), "IN"),
    "Mumbai": (("mumbai", "bombay"), "IN"),
    "Delhi": (("new delhi", "delhi ncr", "delhi"), "IN"),
    "Gurugram": (("gurugram", "gurgaon"), "IN"),
    "Noida": (("noida",), "IN"),
    "Hyderabad": (("hyderabad",), "IN"),
    "Pune": (("pune",), "IN"),
    "Chennai": (("chennai", "madras"), "IN"),
    "Kolkata": (("kolkata", "calcutta"), "IN"),
    "Ahmedabad": (("ahmedabad",), "IN"),
    "Jaipur": (("jaipur",), "IN"),
    "Kochi": (("kochi", "cochin"), "IN"),
    "Chandigarh": (("chandigarh",), "IN"),
    "San Francisco": (("san francisco",), "US"),
    "New York": (("new york city", "new york", "nyc", "manhattan", "brooklyn"), "US"),
    "Seattle": (("seattle",), "US"),
    "Austin": (("austin",), "US"),
    "Boston": (("boston",), "US"),
    "Chicago": (("chicago",), "US"),
    "Los Angeles": (("los angeles",), "US"),
    "Denver": (("denver",), "US"),
    "Atlanta": (("atlanta",), "US"),
    "San Jose": (("san jose",), "US"),
    "Mountain View": (("mountain view",), "US"),
    "Palo Alto": (("palo alto",), "US"),
    "Sunnyvale": (("sunnyvale",), "US"),
    "Menlo Park": (("menlo park",), "US"),
    "Redwood City": (("redwood city",), "US"),
    "San Diego": (("san diego",), "US"),
    "Portland": (("portland",), "US"),
    "Washington, D.C.": (("washington, d.c.", "washington d.c.", "washington dc"), "US"),
    "Miami": (("miami",), "US"),
    "Dallas": (("dallas",), "US"),
    "Houston": (("houston",), "US"),
    "Raleigh": (("raleigh",), "US"),
    "Salt Lake City": (("salt lake city",), "US"),
    "Philadelphia": (("philadelphia",), "US"),
    "Pittsburgh": (("pittsburgh",), "US"),
    "London": (("london",), "GB"),
    "Manchester": (("manchester",), "GB"),
    "Edinburgh": (("edinburgh",), "GB"),
    "Cambridge": (("cambridge",), "GB"),
    "Dublin": (("dublin",), "IE"),
    "Berlin": (("berlin",), "DE"),
    "Munich": (("munich", "münchen"), "DE"),
    "Hamburg": (("hamburg",), "DE"),
    "Frankfurt": (("frankfurt",), "DE"),
    "Amsterdam": (("amsterdam",), "NL"),
    "Paris": (("paris",), "FR"),
    "Zurich": (("zurich", "zürich"), "CH"),
    "Geneva": (("geneva",), "CH"),
    "Stockholm": (("stockholm",), "SE"),
    "Copenhagen": (("copenhagen",), "DK"),
    "Oslo": (("oslo",), "NO"),
    "Helsinki": (("helsinki",), "FI"),
    "Warsaw": (("warsaw",), "PL"),
    "Krakow": (("krakow", "kraków"), "PL"),
    "Prague": (("prague",), "CZ"),
    "Barcelona": (("barcelona",), "ES"),
    "Madrid": (("madrid",), "ES"),
    "Lisbon": (("lisbon",), "PT"),
    "Milan": (("milan",), "IT"),
    "Vienna": (("vienna",), "AT"),
    "Brussels": (("brussels",), "BE"),
    "Tallinn": (("tallinn",), "EE"),
    "Bucharest": (("bucharest",), "RO"),
    "Singapore": (("singapore",), "SG"),
    "Sydney": (("sydney",), "AU"),
    "Melbourne": (("melbourne",), "AU"),
    "Toronto": (("toronto",), "CA"),
    "Vancouver": (("vancouver",), "CA"),
    "Montreal": (("montreal", "montréal"), "CA"),
    "Ottawa": (("ottawa",), "CA"),
    "Waterloo": (("waterloo",), "CA"),
    "Tokyo": (("tokyo",), "JP"),
    "Tel Aviv": (("tel aviv",), "IL"),
    "Dubai": (("dubai",), "AE"),
    "São Paulo": (("são paulo", "sao paulo"), "BR"),
    "Mexico City": (("mexico city",), "MX"),
}

_CITY_PATTERNS: list[tuple[str, str, re.Pattern[str]]] = [
    (
        canonical,
        country,
        re.compile(rf"(?<!\w){re.escape(alias)}(?!\w)", re.IGNORECASE),
    )
    for canonical, (aliases, country) in _CITY_SPEC.items()
    for alias in aliases
]

_COUNTRY_PATTERNS: list[tuple[str, re.Pattern[str], bool]] = [
    (
        code,
        re.compile(
            rf"(?<!\w){re.escape(alias)}(?!\w)",
            0 if alias in {"us", "uk"} else re.IGNORECASE,
        ),
        alias in {"us", "uk"},
    )
    for alias, code in sorted(_COUNTRY_ALIASES.items(), key=lambda kv: -len(kv[0]))
]
_US_UPPER_RE = re.compile(r"(?<!\w)(?:US|U\.S\.A\.|U\.S\.|USA)(?!\w)")
_UK_UPPER_RE = re.compile(r"(?<!\w)(?:UK|U\.K\.)(?!\w)")
_US_STATE_RE = re.compile(r",\s*([A-Z]{2})(?!\w)")
# Compound place names that must be resolved and masked before single-word country aliases
# (so "New Mexico" -> US, never MX; "New England" -> US, never GB; "Northern Ireland" -> GB, never IE).
_PLACE_OVERRIDE_PATTERNS: tuple[tuple[str | None, re.Pattern[str]], ...] = (
    (
        "US",
        re.compile(
            r"(?<!\w)(?:new\s+mexico|new\s+england|district\s+of\s+columbia|"
            r"alabama|alaska|arizona|arkansas|california|colorado|connecticut|delaware|"
            r"florida|hawaii|idaho|illinois|indiana|iowa|kansas|kentucky|louisiana|maine|"
            r"maryland|massachusetts|michigan|minnesota|mississippi|missouri|montana|"
            r"nebraska|nevada|new\s+hampshire|new\s+jersey|new\s+york|north\s+carolina|"
            r"north\s+dakota|ohio|oklahoma|oregon|pennsylvania|rhode\s+island|"
            r"south\s+carolina|south\s+dakota|tennessee|texas|utah|vermont|virginia|"
            r"washington|west\s+virginia|wisconsin|wyoming)(?!\w)",
            re.IGNORECASE,
        ),
    ),
    ("GB", re.compile(r"(?<!\w)northern\s+ireland(?!\w)", re.IGNORECASE)),
    ("AU", re.compile(r"(?<!\w)new\s+south\s+wales(?!\w)", re.IGNORECASE)),
    (None, re.compile(r"(?<!\w)gulf\s+of\s+mexico(?!\w)", re.IGNORECASE)),
)

# "Anywhere in the US" is a restriction, not worldwide eligibility: "anywhere" only means "*" when no
# place or exclusion follows it (or the place is "the world").
_UNSCOPED = (
    r"(?!\s+(?:(?:in|within|across|from)\s+(?!the\s+world\b)|"
    r"outside(?:\s+of)?\b|except(?:\s+for)?\b|excluding\b|excl\.?\b|"
    r"other\s+than\b|apart\s+from\b|(?:but\s+)?not\b|but\b|minus\b|without\b))"
)
_ANYWHERE_RE = re.compile(
    rf"(?:\banywhere\s+in\s+the\s+world\b|"
    rf"\bwork\s+from\s+anywhere\b{_UNSCOPED}|"
    r"\bremote\s*[\(\[]\s*(?:anywhere(?:\s+in\s+the\s+world)?|global|worldwide)\s*[\)\]]|"
    rf"\bremote\s*[-–—:,]\s*(?:anywhere(?:\s+in\s+the\s+world)?|global|worldwide)\b{_UNSCOPED}|"
    r"\bopen\s+to\s+all\s+countries\b|"
    r"\bglobal\s+remote\b)",
    re.IGNORECASE,
)
_REGION_PATTERNS: tuple[tuple[tuple[str, ...], re.Pattern[str]], ...] = (
    (EMEA_COUNTRIES, re.compile(r"\bEMEA\b", re.IGNORECASE)),
    (EU_COUNTRIES, re.compile(r"\b(?:EU|European\s+Union)\b")),
    (EUROPE_COUNTRIES, re.compile(r"\bEurope\b", re.IGNORECASE)),
    (APAC_COUNTRIES, re.compile(r"\b(?:APAC|Asia[-\s]?Pacific)\b", re.IGNORECASE)),
    (LATAM_COUNTRIES, re.compile(r"\b(?:LATAM|Latin\s+America)\b", re.IGNORECASE)),
    (NORTH_AMERICA_COUNTRIES, re.compile(r"\b(?:North\s+America|NAMER)\b", re.IGNORECASE)),
)
_TITLE_PAREN_LOC_RE = re.compile(r"[\(\[]([^)\]]+)[\)\]]")
_TITLE_SEGMENT_SPLIT_RE = re.compile(r"\s*[|–—]\s*|\s+-\s+")
_STATE_NON_CITY_PREFIX_RE = re.compile(
    r"(?:^|\b(?:remote|hybrid|on[-\s]?site|in[-\s]?office|in[-\s]?person|anywhere|location|workplace))\s*$",
    re.IGNORECASE,
)
_EXCLUSION_SPAN_RE = re.compile(
    r"(?:"
    r"\b(?:outside(?:\s+of)?|excluding|exclude|excludes|excluded|excl\.?|except(?:\s+for)?|"
    r"other\s+than|apart\s+from|(?:but\s+)?not(?:\s+(?:in|from|within|for|available\s+in|open\s+to|eligible))?|"
    r"no|but|minus|without)\s+"
    r"|\bex[-\s]+"
    r")(?:(?!(?:\s+(?:-|–|—|\|)\s+|[.;\n\)\]])).)+",
    re.IGNORECASE,
)
_TRAILING_EXCLUSION_RE = re.compile(
    r"\b(?:excluded|ineligible|prohibited|not\s+(?:eligible|included|allowed|open|available))\b",
    re.IGNORECASE,
)
_NON_PREFIX_COUNTRY_RE = re.compile(
    r"\bnon[-\s]+(U\.S\.A\.|U\.S\.|USA|US|U\.K\.|UK|EU|EMEA|APAC|LATAM|"
    r"[A-Za-z]+(?:\s+[A-Za-z]+)?)\b",
    re.IGNORECASE,
)
_REMOTE_FILLER_RE = re.compile(
    r"\b(?:remote|work\s+from\s+home|wfh|work\s+from|anywhere\s+in|based\s+in|located\s+in|"
    r"open\s+to|candidates?\s+in|residents?\s+of|only|within|across|from|in|the|and|or|to)\b",
    re.IGNORECASE,
)


def _split_exclusions(text: str) -> tuple[str, list[str]]:
    excluded_spans: list[str] = []

    def _collect(match: re.Match[str]) -> str:
        excluded_spans.append(match.group(0))
        return " "

    positive = _EXCLUSION_SPAN_RE.sub(_collect, text)
    positive = _NON_PREFIX_COUNTRY_RE.sub(_collect, positive)
    return positive, excluded_spans


def _extract_countries_from_segment(
    segment: str,
    *,
    blocked_state_codes: frozenset[str] = frozenset(),
) -> list[str]:
    found: list[str] = []
    masked = segment
    for override_code, override_pat in _PLACE_OVERRIDE_PATTERNS:
        if override_pat.search(masked):
            if override_code is not None and override_code not in found:
                found.append(override_code)
            masked = override_pat.sub(" ", masked)

    if _US_UPPER_RE.search(masked) and "US" not in found:
        found.append("US")
    if _UK_UPPER_RE.search(masked) and "GB" not in found:
        found.append("GB")
    for code, pattern, case_sensitive_abbr in _COUNTRY_PATTERNS:
        if case_sensitive_abbr:
            continue
        if pattern.search(masked) and code not in found:
            found.append(code)
    # Handle ", CA" / ", MA" etc. unless the 2-letter token is the country code of a matched
    # non-US city in this segment (e.g. "Bengaluru, IN", "Berlin, DE") or follows a workplace label.
    if "CA" not in found:
        for state_match in _US_STATE_RE.finditer(masked):
            state_code = state_match.group(1)
            if (
                state_code in _US_STATE_CODES
                and state_code not in blocked_state_codes
                and not _STATE_NON_CITY_PREFIX_RE.search(masked[: state_match.start()])
                and "US" not in found
            ):
                found.append("US")
    return found


def _extract_cities_and_countries_from_text(text: str) -> tuple[list[str], list[str]]:
    cities: list[str] = []
    countries: list[str] = []
    seen_cities: set[str] = set()
    seen_countries: set[str] = set()

    positive_text, _ = _split_exclusions(text)
    for segment in re.split(r"[;|/\n]+", positive_text):
        seg = segment.strip()
        if not seg:
            continue

        matched_cities: list[tuple[str, str]] = []
        for canonical_city, default_country, pattern in _CITY_PATTERNS:
            if pattern.search(seg):
                matched_cities.append((canonical_city, default_country))

        blocked_state_codes = frozenset(
            default_country for _, default_country in matched_cities if default_country != "US"
        )
        seg_countries = _extract_countries_from_segment(seg, blocked_state_codes=blocked_state_codes)
        for c in seg_countries:
            if c not in seen_countries:
                seen_countries.add(c)
                countries.append(c)

        for canonical_city, default_country in matched_cities:
            if canonical_city not in seen_cities:
                seen_cities.add(canonical_city)
                cities.append(canonical_city)
            # Only infer default_country if the segment didn't name a conflicting country
            # (e.g. "Cambridge, MA" -> US, not GB; "London, Ontario, Canada" -> CA, not GB).
            if not seg_countries and default_country not in seen_countries:
                seen_countries.add(default_country)
                countries.append(default_country)

    return cities, countries


def _has_only_whitelisted_remote_tokens(clause: str) -> bool:
    """Return True iff the clause contains only Remote, recognised places, connectors, and 'only'."""
    rem = clause
    for _, override_pat in _PLACE_OVERRIDE_PATTERNS:
        rem = override_pat.sub(" ", rem)
    for _, region_pat in _REGION_PATTERNS:
        rem = region_pat.sub(" ", rem)
    for _, _, city_pat in _CITY_PATTERNS:
        rem = city_pat.sub(" ", rem)
    rem = _US_UPPER_RE.sub(" ", rem)
    rem = _UK_UPPER_RE.sub(" ", rem)
    for _, country_pat, case_sensitive_abbr in _COUNTRY_PATTERNS:
        if not case_sensitive_abbr:
            rem = country_pat.sub(" ", rem)
    rem = _US_STATE_RE.sub(
        lambda m: " " if m.group(1) in _US_STATE_CODES else m.group(0),
        rem,
    )
    rem = _REMOTE_FILLER_RE.sub(" ", rem)
    leftover = re.sub(r"[\s,.;:/&|\-–—()\[\]'’]+", "", rem)
    return not leftover


def _extract_eligible_from_clause(clause: str) -> list[str] | None:
    positive_clause, excluded_spans = _split_exclusions(clause)
    if excluded_spans or _TRAILING_EXCLUSION_RE.search(clause):
        return None
    if _ANYWHERE_RE.search(clause):
        rem = _ANYWHERE_RE.sub(" ", clause)
        rem = _REMOTE_FILLER_RE.sub(" ", rem)
        if not re.sub(r"[\s,.;:/&|\-–—()\[\]'’]+", "", rem):
            return ["*"]
        return None
    if not positive_clause.strip():
        return None
    if not _has_only_whitelisted_remote_tokens(positive_clause):
        return None

    # Check regional scopes like EMEA, EU, APAC, LATAM.
    region_codes: list[str] = []
    for region_tuple, pattern in _REGION_PATTERNS:
        if pattern.search(positive_clause):
            region_codes.extend(region_tuple)

    # Extract cities/countries consistently so shared city names ("Remote - Cambridge, MA")
    # resolve via state code ("US") rather than duplicating the foreign default ("GB").
    _, city_countries = _extract_cities_and_countries_from_text(positive_clause)

    combined = list(dict.fromkeys([*region_codes, *city_countries]))
    return combined or None


def extract_locations(
    title: str,
    location_raw: str | None,
    description: str = "",
    *,
    remote_type: RemoteType | None = None,
) -> tuple[list[str] | None, list[str] | None, list[str] | None]:
    """Extract (countries, cities, eligible_countries) strictly from location_raw and title."""
    _ = description
    header_parts: list[str] = []
    if location_raw:
        header_parts.append(location_raw)
    for match in _TITLE_PAREN_LOC_RE.finditer(title):
        header_parts.append(match.group(1))
    # Also capture a trailing "- Bengaluru" from the title, and the remote segment + trailing
    # location segments so "Backend Engineer - Remote - India" and "Remote, EMEA - Backend Engineer"
    # both keep pure Remote + place clauses for eligibility checks.
    trailing_title_loc = re.search(r"(?:-|–|—|\|)\s*([^|–—-]+)$", title)
    if trailing_title_loc:
        header_parts.append(trailing_title_loc.group(1))
    title_segments = [seg for seg in _TITLE_SEGMENT_SPLIT_RE.split(title) if seg.strip()]
    for index, segment in enumerate(title_segments):
        if _REMOTE_LOCATION_RE.search(segment):
            if _has_only_whitelisted_remote_tokens(segment):
                header_parts.append(segment)
            tail_segments = title_segments[index + 1 :]
            if tail_segments:
                header_parts.append(" - ".join(["Remote", *tail_segments]))
            header_parts.append(" - ".join(title_segments[index:]))
            break

    cities: list[str] = []
    countries: list[str] = []
    for part in header_parts:
        part_cities, part_countries = _extract_cities_and_countries_from_text(part)
        for city in part_cities:
            if city not in cities:
                cities.append(city)
        for country in part_countries:
            if country not in countries:
                countries.append(country)

    eligible: list[str] | None = None
    is_remote_header = bool(
        (location_raw and _REMOTE_LOCATION_RE.search(location_raw))
        or _REMOTE_LOCATION_RE.search(title)
        or remote_type == "remote"
    )
    if is_remote_header:
        for part in header_parts:
            if _REMOTE_LOCATION_RE.search(part) or re.search(r"\banywhere\b", part, re.IGNORECASE):
                candidate = _extract_eligible_from_clause(part)
                if candidate is not None:
                    eligible = candidate
                    break
        if eligible is None and location_raw and _REMOTE_LOCATION_RE.search(location_raw):
            eligible = _extract_eligible_from_clause(location_raw)

    return (
        countries or None,
        cities or None,
        eligible,
    )


# ---------- Salary ----------

_NUM_PAT = r"\d+(?:,\d+)*(?:\.\d+)?"
_VALID_NUM_RE = re.compile(r"^(?:\d{1,2}(?:,\d{2})+,\d{3}|\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?$")
_CURR_CODES_PAT = r"(?:INR|USD|EUR|GBP|SGD|CAD|AUD|NZD|HKD|MXN|CHF|JPY|AED)"
# Dollar codes written apart from the sign ("CAD $120k") must win over the bare "$", which would read as USD.
_DOLLAR_CODES_PAT = r"(?:USD|CAD|AUD|SGD|NZD|HKD|MXN)"
_CURR_PREFIX_PAT = (
    rf"(?:{_DOLLAR_CODES_PAT}[ \t]{{0,2}}\$|US\$|CA\$|C\$|A\$|AU\$|S\$|SG\$|NZ\$|HK\$|MX\$|Rs\.?|"
    rf"{_CURR_CODES_PAT}|[$₹€£])"
)
# (?!\w) rather than \b: a token ending in "." has no word boundary before a space or the end of text.
_SCALE_PAT = r"(?:l\.p\.a\.|lpa|lakhs?|lacs?|crores?|cpa|cr|k|m|l)(?!\w)"
_CURR_SUFFIX_PAT = rf"(?:\(\s{{0,4}}{_CURR_CODES_PAT}\s{{0,4}}\)|\b{_CURR_CODES_PAT}\b)"
_PERIOD_PAT = (
    r"(?:/[ \t]{0,4}(?:hr|hour|h|day|d|wk|week|w|mo|month|m|yr|year|y|annum)(?!\w)|"
    r"(?:per|an?)[ \t]{1,4}(?:hour|day|week|month|year|annum)(?!\w)|"
    r"\b(?:hourly|daily|weekly|monthly|yearly|annually|annual|p\.a\.|pa|p\.m\.|pm|pcm|p\.w\.)(?!\w)|"
    r"\([ \t]{0,4}(?:(?:1[ \t]{1,4})?(?:hr|hour|day|wk|week|mo|month|yr|year)s?|"
    r"per-(?:hour|day|week|month|year)(?:-(?:salary|wage))?|"
    r"hourly|daily|weekly|monthly|yearly|annually|annual)[ \t]{0,4}\))"
)
_PRESENT_UNKNOWN_INTERVAL_RE = re.compile(
    r"^[ \t]{0,4}(?:"
    r"/[ \t]{0,4}(?!base\b|ote\b|total\b|cash\b|equity\b|bonus\b)[A-Za-z0-9_-]+|"
    r"\b(?:per|an?|every|each)\s+"
    r"(?:(?:\d+(?:st|nd|rd|th)?|two|three|four|five|six|eight|ten|twelve|"
    r"other|second|third|fourth|alternate|couple\s+of|few)[\s-]+)?"
    r"(?:quarters?|qtrs?|bi[-\s]?weeks?|fortnights?|semesters?|terms?|cycles?|sprints?|"
    r"pay\s*(?:periods?|cycles?|checks?)|periods?|"
    r"months?|weeks?|days?|hours?|years?|yrs?|mos?|wks?|hrs?)\b|"
    r"\b(?:bi[-\s]?weekly|bi[-\s]?monthly|fortnightly|semi[-\s]?monthly|semi[-\s]?annual(?:ly)?|"
    r"quarterly|biannual(?:ly)?|one[-\s]?time)\b|"
    r"\b(?:twice|thrice|\d+\s+times)\s+(?:a|an|per|each|every)\b|"
    r"\(\s*(?:\d+\s+[A-Za-z][A-Za-z\s_-]*|per-[A-Za-z0-9_-]+|"
    r"(?:bi[-\s]?weekly|bi[-\s]?monthly|fortnightly|semi[-\s]?monthly|semi[-\s]?annual(?:ly)?|"
    r"quarterly|biannual(?:ly)?|one[-\s]?time|quarter|fortnight|once|other|unknown|custom))\s*\)"
    r")",
    re.IGNORECASE,
)
_ANY_PAREN_INTERVAL_RE = re.compile(r"^[ \t]{0,4}\(\s*([^)]+?)\s*\)")

# Never start a match with optional whitespace before n1, so whitespace runs scan in O(N).
_SALARY_LEAD_PAT = (
    rf"(?:"
    rf"(?P<prefix_bound>\b(?:up[ \t]{{1,4}}to|from|starting[ \t]{{1,4}}at)[ \t]{{1,4}})"
    rf"(?:(?P<c1_a>{_CURR_PREFIX_PAT})[ \t]{{0,4}})?"
    rf"|(?P<c1_b>{_CURR_PREFIX_PAT})[ \t]{{0,4}}"
    rf"(?P<prefix_bound_post>\b(?:up[ \t]{{1,4}}to|from|starting[ \t]{{1,4}}at)[ \t]{{1,4}})?"
    rf")?"
)
_SALARY_RANGE_RE = re.compile(
    rf"{_SALARY_LEAD_PAT}"
    rf"(?P<n1>{_NUM_PAT})(?P<plus_n1>\+(?![ \t]*(?:\d|[$₹€£])))?[ \t]{{0,4}}"
    rf"(?P<s1>{_SCALE_PAT})?"
    rf"(?:[ \t]{{0,4}}(?P<c1_post>{_CURR_SUFFIX_PAT}))?"
    rf"(?P<plus>\+(?![ \t]*(?:\d|[$₹€£]|(?:INR|USD|EUR|GBP|SGD|CAD|AUD|NZD|HKD|MXN|CHF|JPY|AED)\b)))?"
    rf"(?:[ \t]{{0,4}}(?P<sep>-|–|—|\bto\b)[ \t]{{0,4}}"
    rf"(?P<c2>{_CURR_PREFIX_PAT})?[ \t]{{0,4}}"
    rf"(?P<n2>{_NUM_PAT})[ \t]{{0,4}}"
    rf"(?P<s2>{_SCALE_PAT})?"
    rf"(?:[ \t]{{0,4}}(?P<c2_post>{_CURR_SUFFIX_PAT}))?"
    rf")?"
    rf"(?:[ \t]{{0,4}}(?P<c_end>{_CURR_SUFFIX_PAT}))?"
    rf"(?:[ \t]{{0,4}}(?P<period>{_PERIOD_PAT}))?"
    rf"(?:[ \t]{{0,4}}(?P<c_tail>{_CURR_SUFFIX_PAT}))?",
    re.IGNORECASE,
)

_NON_SALARY_CONTEXT_RE = re.compile(
    r"\b(?:funding|raised|series\s+[a-e]|seed\s+round|valuation|revenue|arr|mrr|"
    r"allowance|referral|401\s*\(?k\)?|market\s+cap|users|customers?|clients?|downloads|"
    r"signing\s+bonus|sign[-\s]?on(?:\s+bonus)?|relocation|budgets?|bonus(?:es)?|equity|rsu|"
    r"stock\s+options?|tuition|reimbursements?|payments?|cloud\s+credits?|credits?|"
    r"ad\s+spend|spend(?:ing)?|refunds?|charg(?:e|es|ing)|pricing|subscriptions?|"
    r"perks?|benefits?|gym|fitness|wellness|lunch|meals?|dinner|breakfast|coffee|"
    r"commut(?:e|er)|equipment|home\s+office|learning|conference|"
    r"housing|internet|wifi|broadband|phone(?:\s+bill)?|bills?|childcare|daycare|"
    r"dependent\s+care|utilities|towards\s+(?:your|the)|"
    r"save|saving|savings|costs?|worth|valued\s+at|transfers?|payouts?|transactions?|invoices?|payroll|process(?:ing)?|"
    r"(?:housing|internet|wifi|broadband|phone|cell|mobile|childcare|daycare|commut(?:e|er)|transit|"
    r"wellness|fitness|gym|lunch|meal|meals|food|coffee|equipment|home\s+office|wfh|"
    r"learning|education|training|tuition|relocation|travel|health|dental|vision|medical)\s+"
    r"(?:stipend|allowance|benefit|credit|reimbursement|budget|support|assistance|subsidy))\b",
    re.IGNORECASE,
)
_SALARY_CUE_RE = re.compile(
    r"\b(?:"
    r"salar(?:y|ies)(?!\s+(?:costs?|transfers?|payouts?|expenses?|budgets?|benchmarks?|data|surveys?|"
    r"software|tools?|platform|processing|management|administration|calculations?|tax(?:es)?)\b)|"
    r"compensation(?!\s+includes\b)|ctc|ote|remuneration|lpa|l\.p\.a\.|cpa|"
    r"(?<!housing\s)(?<!internet\s)(?<!wifi\s)(?<!broadband\s)(?<!phone\s)(?<!cell\s)(?<!mobile\s)"
    r"(?<!childcare\s)(?<!daycare\s)(?<!commuter\s)(?<!commute\s)(?<!transit\s)(?<!wellness\s)"
    r"(?<!fitness\s)(?<!gym\s)(?<!lunch\s)(?<!meal\s)(?<!meals\s)(?<!food\s)(?<!coffee\s)"
    r"(?<!equipment\s)(?<!office\s)(?<!wfh\s)(?<!learning\s)(?<!education\s)(?<!training\s)"
    r"(?<!tuition\s)(?<!relocation\s)(?<!travel\s)(?<!health\s)(?<!dental\s)(?<!vision\s)(?<!medical\s)stipend|"
    r"(?<!customer\s)(?<!user\s)(?<!client\s)(?<!installed\s)(?<!fan\s)(?<!knowledge\s)(?<!revenue\s)base|"
    r"(?:base|annual|yearly|monthly|weekly|daily|hourly|total|starting|target|fixed|guaranteed|"
    r"gross|net|cash|competitive)\s+pay|"
    r"pay(?=\s*(?:[:\-–—]|(?:is|are|range|ranges|ranging|starts?|starting|rate|band|scale|structure|package)\b))|"
    r"wage|wages|(?:contract|hourly|day|daily|weekly|monthly|pay)\s+rate"
    r")\b",
    re.IGNORECASE,
)
_DURATION_IN_SENT_RE = re.compile(
    r"\b(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten|twelve)\s*[-\s]?"
    r"(?:months?|mos?|weeks?|wks?|days?|hours?|hrs?|quarters?|qtrs?)\b"
    r"|\bfor\s+(?:a\s+)?(?:\d+|one|two|three|four|five|six)\s*[-\s]?(?:years?|yrs?)\b",
    re.IGNORECASE,
)
_OTHER_PERIOD_IN_SENT_RE = re.compile(
    r"\b(?:hourly|daily|weekly|monthly|quarterly|bi[-\s]?weekly|fortnightly|p\.m\.|pcm|p\.w\.|"
    r"per\s+(?:hour|hr|day|week|wk|month|mo|quarter|qtr)|"
    r"an?\s+(?:hour|day|week|month|quarter))\b|"
    r"/\s*(?:hr|hour|h|day|d|wk|week|w|mo|month|m|qtr|quarter)\b",
    re.IGNORECASE,
)
_TRAILING_QUALIFIER_PERIOD_RE = re.compile(
    rf"^(?:[ \t]+(?:in[ \t]+hand|gross|net|fixed|base|take[-\s]?home)){{1,3}}[ \t]+(?P<period>{_PERIOD_PAT})",
    re.IGNORECASE,
)
_SENTENCE_SPLIT_RE = re.compile(
    r"(?:\b(?:p\.a|p\.m|p\.w|l\.p\.a|u\.s\.a|u\.s|u\.k|rs|mr|ms|dr|etc|e\.g|i\.e)\."
    r"|\d+\.\d+)"
    r"|([.!?\n;]+)",
    re.IGNORECASE,
)
_NON_SALARY_BEFORE_DELIM_RE = re.compile(
    r"(?:[.;,\n]|\s+[\(\[]|\b(?:and|plus|with|offer|offers|offering|paying|pays|"
    r"salary|compensation|pay|ctc|ote|wage|rate|base|package)\b|\s[+&]\s)",
    re.IGNORECASE,
)
_NON_SALARY_AFTER_DELIM_RE = re.compile(
    r"(?:[.;,\n]|\s+[\(\[]|\b(?:plus|and|with|including|excluding|except|before|after)\b|"
    r"\s[+&]\s|\b(?:at|for|in)\s+(?:a|an|our|the)\b)",
    re.IGNORECASE,
)


def _enclosing_sentence(text: str, start: int, end: int) -> str:
    """Return the sentence enclosing [start, end) within a bounded window."""
    win_start = max(0, start - 500)
    win_end = min(len(text), end + 500)
    sent_start = win_start
    sent_end = win_end
    for sep_match in _SENTENCE_SPLIT_RE.finditer(text, win_start, win_end):
        if sep_match.group(1) is None:
            continue
        if sep_match.end() <= start:
            sent_start = sep_match.end()
        elif sep_match.start() >= end:
            sent_end = sep_match.start()
            break
    return text[sent_start:sent_end]


def _has_salary_cue(text: str, start: int, end: int) -> bool:
    """Check whether the enclosing sentence explicitly names pay/salary."""
    return bool(_SALARY_CUE_RE.search(_enclosing_sentence(text, start, end)))


def _is_non_salary_context(text: str, start: int, end: int) -> bool:
    """Check whether the immediate clause around a monetary match marks it as non-salary."""
    before = text[max(0, start - 60) : start]
    before_phrase = _NON_SALARY_BEFORE_DELIM_RE.split(before)[-1]
    if _NON_SALARY_CONTEXT_RE.search(before_phrase):
        return True

    after = text[end : min(len(text), end + 45)]
    after_phrase = _NON_SALARY_AFTER_DELIM_RE.split(after)[0]
    return bool(_NON_SALARY_CONTEXT_RE.search(after_phrase))


def _parse_currency_token(token: str | None) -> str | None:
    if not token:
        return None
    norm = re.sub(r"[\s()]", "", token).upper().rstrip(".")
    if len(norm) == 4 and norm.endswith("$") and norm[:3].isalpha():
        norm = norm[:3]  # "CAD $" names the code; the sign adds nothing.
    mapping = {
        "$": "USD",
        "US$": "USD",
        "USD": "USD",
        "C$": "CAD",
        "CA$": "CAD",
        "CAD": "CAD",
        "A$": "AUD",
        "AU$": "AUD",
        "AUD": "AUD",
        "S$": "SGD",
        "SG$": "SGD",
        "SGD": "SGD",
        "₹": "INR",
        "RS": "INR",
        "INR": "INR",
        "€": "EUR",
        "EUR": "EUR",
        "£": "GBP",
        "GBP": "GBP",
        "NZ$": "NZD",
        "NZD": "NZD",
        "HK$": "HKD",
        "HKD": "HKD",
        "MX$": "MXN",
        "MXN": "MXN",
        "CHF": "CHF",
        "JPY": "JPY",
        "AED": "AED",
    }
    return mapping.get(norm)


def _resolve_currency(match: re.Match[str], *, s1_inr: bool, s2_inr: bool) -> str | None:
    explicit: list[str] = []
    ambiguous_dollar = False
    for tok in (match.group("c1_a"), match.group("c1_b"), match.group("c2")):
        if tok is None:
            continue
        if tok.strip() == "$":
            ambiguous_dollar = True
        else:
            parsed = _parse_currency_token(tok)
            if parsed is not None and parsed not in explicit:
                explicit.append(parsed)
    for tok in (match.group("c1_post"), match.group("c2_post"), match.group("c_end"), match.group("c_tail")):
        if tok is None:
            continue
        parsed = _parse_currency_token(tok)
        if parsed is not None and parsed not in explicit:
            explicit.append(parsed)

    if len(explicit) > 1:
        return None
    if len(explicit) == 1:
        return explicit[0]
    if ambiguous_dollar:
        return "USD"
    if s1_inr or s2_inr:
        return "INR"
    return None


def _parse_scale(token: str | None) -> tuple[float, bool, bool]:
    """Return (multiplier, implies_annual, implies_inr)."""
    if not token:
        return (1.0, False, False)
    norm = token.strip().lower().replace(".", "")
    if norm == "k":
        return (1_000.0, False, False)
    if norm == "m":
        return (1_000_000.0, False, False)
    if norm == "lpa":
        return (100_000.0, True, True)
    if norm in {"lakh", "lakhs", "lac", "lacs"}:
        return (100_000.0, True, True)
    if norm == "l":
        return (100_000.0, False, True)
    if norm == "cpa":
        return (10_000_000.0, True, True)
    if norm in {"crore", "crores", "cr"}:
        return (10_000_000.0, True, True)
    return (1.0, False, False)


def _parse_period_token(token: str | None) -> str | None:
    if not token:
        return None
    norm = re.sub(r"\s+", " ", token.strip().lower().strip("()").lstrip("/").strip())
    if norm in {
        "hr",
        "h",
        "hour",
        "1 hour",
        "1 hr",
        "1 hours",
        "1 hrs",
        "hourly",
        "per hour",
        "an hour",
        "per-hour",
        "per-hour-wage",
        "per-hour-salary",
    }:
        return "hour"
    if norm in {
        "day",
        "d",
        "1 day",
        "1 days",
        "daily",
        "per day",
        "a day",
        "per-day",
        "per-day-salary",
        "per-day-wage",
    }:
        return "day"
    if norm in {
        "wk",
        "w",
        "week",
        "1 week",
        "1 wk",
        "1 weeks",
        "1 wks",
        "weekly",
        "per week",
        "a week",
        "p.w.",
        "per-week",
        "per-week-salary",
        "per-week-wage",
    }:
        return "week"
    if norm in {
        "mo",
        "m",
        "month",
        "1 month",
        "1 mo",
        "1 months",
        "1 mos",
        "monthly",
        "per month",
        "a month",
        "p.m.",
        "pm",
        "pcm",
        "per-month",
        "per-month-salary",
        "per-month-wage",
    }:
        return "month"
    if norm in {
        "yr",
        "y",
        "year",
        "1 year",
        "1 yr",
        "1 years",
        "1 yrs",
        "yearly",
        "annum",
        "annual",
        "annually",
        "per year",
        "a year",
        "per annum",
        "p.a.",
        "pa",
        "per-year",
        "per-year-salary",
        "per-year-wage",
    }:
        return "year"
    return None


def _has_unknown_interval(tail: str, *, from_pay: bool) -> bool:
    if _PRESENT_UNKNOWN_INTERVAL_RE.match(tail):
        return True
    if from_pay:
        paren_match = _ANY_PAREN_INTERVAL_RE.match(tail)
        if paren_match is not None:
            inner = paren_match.group(1).strip().upper()
            if inner not in {"USD", "INR", "EUR", "GBP", "SGD", "CAD", "AUD", "BASE", "OTE", "GROSS", "NET"}:
                return True
    return False


def _parse_salary_from_text(
    text: str,
    fx: FxConfig,
    *,
    from_pay: bool = False,
    extraction_config: ExtractionConfig | None = None,
) -> SalaryExtraction | None:
    if not text or not text.strip():
        return None
    bounds = _default_extraction_config() if extraction_config is None else extraction_config
    for match in _SALARY_RANGE_RE.finditer(text):
        n1_raw = match.group("n1")
        if len(n1_raw) > 30 or not _VALID_NUM_RE.match(n1_raw):
            continue
        n2_raw = match.group("n2")
        if n2_raw is not None and (len(n2_raw) > 30 or not _VALID_NUM_RE.match(n2_raw)):
            continue

        s1_mult, s1_ann, s1_inr = _parse_scale(match.group("s1"))
        s2_mult, s2_ann, s2_inr = _parse_scale(match.group("s2"))

        currency = _resolve_currency(match, s1_inr=s1_inr, s2_inr=s2_inr)
        if currency is None:
            continue

        # Exclude non-salary monetary mentions and require a same-sentence salary cue outside structured pay.
        if _is_non_salary_context(text, match.start(), match.end()):
            continue
        if not from_pay and not _has_salary_cue(text, match.start(), match.end()):
            continue

        n1_val = float(n1_raw.replace(",", ""))
        n2_val = float(n2_raw.replace(",", "")) if n2_raw is not None else None
        if not math.isfinite(n1_val) or (n2_val is not None and not math.isfinite(n2_val)):
            continue

        # Propagate trailing range scale (e.g., "₹12-18 LPA" or "$120-150k").
        if match.group("s1") is None and match.group("s2") is not None and n2_val is not None and n1_val < n2_val:
            s1_mult, s1_ann = s2_mult, s2_ann

        raw_v1 = n1_val * s1_mult
        raw_v2 = n2_val * s2_mult if n2_val is not None else None
        if not math.isfinite(raw_v1) or (raw_v2 is not None and not math.isfinite(raw_v2)):
            continue
        if raw_v2 is not None and raw_v1 > raw_v2:
            continue

        period = _parse_period_token(match.group("period"))
        if period is None:
            # If an interval is present right after the match but not understood, stay unknown.
            tail_text = text[match.end() :]
            if _has_unknown_interval(tail_text, from_pay=from_pay):
                continue
            if s1_ann or s2_ann:
                s1_norm = (match.group("s1") or "").strip().lower().replace(".", "")
                s2_norm = (match.group("s2") or "").strip().lower().replace(".", "")
                is_explicit_pa = s1_norm in {"lpa", "cpa"} or s2_norm in {"lpa", "cpa"}
                if not is_explicit_pa:
                    sent = _enclosing_sentence(text, match.start(), match.end())
                    if _DURATION_IN_SENT_RE.search(sent):
                        continue
                    qual_period_match = _TRAILING_QUALIFIER_PERIOD_RE.match(tail_text)
                    if qual_period_match is not None:
                        period = _parse_period_token(qual_period_match.group("period"))
                    if period is None:
                        if _OTHER_PERIOD_IN_SENT_RE.search(sent):
                            continue
                        period = "year"
                else:
                    period = "year"
            else:
                continue

        prefix_bound = (match.group("prefix_bound") or match.group("prefix_bound_post") or "").strip().lower()
        has_plus = (match.group("plus") is not None or match.group("plus_n1") is not None) and raw_v2 is None
        if prefix_bound == "up to" and raw_v2 is None:
            raw_min: float | None = None
            raw_max: float | None = raw_v1
        elif (prefix_bound in {"from", "starting at"} and raw_v2 is None) or has_plus:
            raw_min = raw_v1
            raw_max = None
        elif raw_v2 is not None:
            raw_min = raw_v1
            raw_max = raw_v2
        else:
            raw_min = raw_v1
            raw_max = raw_v1

        period_mult = fx.period_multiplier(period)
        if period_mult is not None:
            for bound in (raw_min, raw_max):
                if bound is not None:
                    annual_raw = bound * period_mult
                    if (
                        not math.isfinite(annual_raw)
                        or annual_raw < bounds.min_plausible_raw_annual
                        or annual_raw > bounds.max_plausible_raw_annual
                    ):
                        bound_plausible = False
                        break
            else:
                bound_plausible = True
            if not bound_plausible:
                continue

        original_text = match.group(0).strip()
        rate = fx.rate_for(currency)
        if rate is None or period_mult is None:
            return SalaryExtraction(
                min_inr=None,
                max_inr=None,
                original_text=original_text,
                currency=currency,
                period=period,
                raw_min=raw_min,
                raw_max=raw_max,
            )

        min_inr_f = raw_min * period_mult * rate if raw_min is not None else None
        max_inr_f = raw_max * period_mult * rate if raw_max is not None else None
        if (
            min_inr_f is not None
            and (
                not math.isfinite(min_inr_f)
                or min_inr_f < bounds.min_plausible_annual_inr
                or min_inr_f > bounds.max_plausible_annual_inr
            )
        ) or (
            max_inr_f is not None
            and (
                not math.isfinite(max_inr_f)
                or max_inr_f < bounds.min_plausible_annual_inr
                or max_inr_f > bounds.max_plausible_annual_inr
            )
        ):
            continue

        min_inr = round(min_inr_f) if min_inr_f is not None else None
        max_inr = round(max_inr_f) if max_inr_f is not None else None
        return SalaryExtraction(
            min_inr=min_inr,
            max_inr=max_inr,
            original_text=original_text,
            currency=currency,
            period=period,
            raw_min=raw_min,
            raw_max=raw_max,
        )
    return None


def extract_salary(
    pay: str | None,
    title: str,
    description: str,
    *,
    fx: FxConfig | None = None,
    extraction_config: ExtractionConfig | None = None,
) -> SalaryExtraction:
    """Extract salary bounds converted to annual INR via `fx`, always keeping original text."""
    active_fx = load_fx() if fx is None else fx
    if pay and pay.strip():
        from_pay = _parse_salary_from_text(pay, active_fx, from_pay=True, extraction_config=extraction_config)
        if from_pay is not None:
            return from_pay
        return SalaryExtraction(original_text=pay)

    for source_text in (title, description):
        parsed = _parse_salary_from_text(source_text, active_fx, from_pay=False, extraction_config=extraction_config)
        if parsed is not None:
            return parsed

    return SalaryExtraction()


# ---------- Visa sponsorship ----------

_VISA_ADV_GAP = (
    r"(?:\s+(?:currently|presently|at\s+this\s+time|at\s+the\s+moment|right\s+now|"
    r"generally|typically|usually|able|eligible|willing|ready|in\s+a\s+position|to)){0,4}"
)
_VISA_CONTEXT_TOKEN_RE = re.compile(r"\b(?:visas?|h[- ]?1b|immigration)\b", re.IGNORECASE)
_VISA_WITH_OR_WITHOUT_RE = re.compile(r"\bwith\s+or\s+without\b", re.IGNORECASE)
_VISA_NO_EXPLICIT_RE = re.compile(
    rf"\b(?:"
    rf"(?<!or )no\s+(?:work\s+|h[- ]?1b\s+)?visa\s+sponsorship"
    rf"(?!\s+(?:is\s+)?(?:required|needed|necessary)\b)"
    rf"(?=(?:\s+(?:is\s+)?(?:available|offered|provided|supported)|(?:\s+for\s+this\s+role)?\s*(?:[,.;!\n]|$)))|"
    rf"(?:unable|cannot|can['’]t|will\s+not|won['’]t|does\s+not|do\s+not|doesn['’]t|don['’]t|"
    rf"are\s+not|is\s+not|aren['’]t|isn['’]t|not|never|no\s+longer){_VISA_ADV_GAP}\s+"
    rf"(?:provide|provides|providing|offer|offers|offering|support|supports|supporting|"
    rf"sponsor|sponsors|sponsoring)\s+"
    rf"(?:any\s+)?(?:work\s+|h[- ]?1b\s+)?visa\s+sponsorship|"
    rf"(?:cannot|can['’]t|will\s+not|won['’]t|does\s+not|do\s+not|doesn['’]t|don['’]t|never|not|unable\s+to)"
    rf"{_VISA_ADV_GAP}\s+sponsor\s+(?:work\s+|h[- ]?1b\s+)?visas?|"
    rf"(?:work\s+|h[- ]?1b\s+)?visa\s+sponsorship\s+(?:is\s+)?"
    rf"(?:not{_VISA_ADV_GAP}\s+(?:available|offered|provided|supported)|unavailable)|"
    rf"visa\s+sponsorship\s*[:\-]\s*no\b|"
    rf"(?:authorized|eligible|work)[^.!?\n;]{{0,40}}\bwithout\s+(?:requiring\s+|needing\s+)?(?:future\s+)?"
    rf"(?:work\s+|h[- ]?1b\s+)?(?:visa\s+)?sponsorship|"
    rf"not\s+(?:able|eligible)\s+to\s+sponsor\s+(?:work\s+|h[- ]?1b\s+)?visas?"
    rf")\b",
    re.IGNORECASE,
)
_VISA_NO_SPONSORSHIP_WITH_CONTEXT_RE = re.compile(
    rf"\b(?:"
    rf"(?:unable|cannot|can['’]t|will\s+not|won['’]t|does\s+not|do\s+not|doesn['’]t|don['’]t|"
    rf"are\s+not|is\s+not|aren['’]t|isn['’]t|not|never|no\s+longer){_VISA_ADV_GAP}\s+"
    rf"(?:provide|provides|providing|offer|offers|offering|support|supports|supporting|"
    rf"sponsor|sponsors|sponsoring)\s+(?:any\s+)?sponsorship|"
    rf"sponsorship\s+(?:is\s+)?(?:not{_VISA_ADV_GAP}\s+(?:available|offered|provided|supported)|unavailable)|"
    rf"no\s+sponsorship\s+(?:is\s+)?(?:available|offered|provided|supported)"
    rf")\b",
    re.IGNORECASE,
)
_VISA_YES_RE = re.compile(
    r"\b(?:visa\s+sponsorship\s+(?:is\s+)?(?:available|offered|provided|supported)|"
    r"visa\s+sponsorship\s*[:\-]\s*yes\b|"
    r"(?:we|company)\s+(?:do\s+|will\s+|can\s+)?sponsor\s+(?:work\s+)?visas?|"
    r"(?:offers?|provides?|supports?)\s+(?:work\s+)?visa\s+sponsorship|"
    r"h[- ]?1b\s+(?:visa\s+)?sponsorship\s+(?:is\s+)?(?:available|provided|offered))\b",
    re.IGNORECASE,
)
_VISA_CLAUSE_NEG_RE = re.compile(
    r"\b(?:no|not|never|none|neither|nor|unable|cannot|unavailable|without|"
    r"except|unless|decline|declines|declining|refuse|refuses|refusing|rarely|seldom|impossible)\b|n['’]t\b",
    re.IGNORECASE,
)
_VISA_CONDITIONAL_RE = re.compile(
    r"\b(?:if|whether|depends?|depending|may|might|could|possibly|potential(?:ly)?|"
    r"case[-\s]?by[-\s]?case|subject\s+to|select|certain)\b",
    re.IGNORECASE,
)
_SENTENCE_BOUNDARY_RE = re.compile(r"[.!?\n;]")


def extract_visa_sponsorship(description: str) -> VisaSponsorship | None:
    """Extract explicit visa sponsorship policy ('yes' or 'no'); return None if mixed or unstated."""
    if not description or not description.strip():
        return None
    has_no = False
    has_yes = False
    sent_start = 0
    desc_len = len(description)
    while sent_start < desc_len:
        sep_match = _SENTENCE_BOUNDARY_RE.search(description, sent_start)
        if sep_match is None:
            sent_end = desc_len
            delim = ""
            next_start = desc_len
        else:
            sent_end = sep_match.start()
            delim = sep_match.group(0)
            next_start = sep_match.end()

        sentence = description[sent_start:sent_end]
        sent_start = next_start
        if not sentence.strip():
            continue

        check_sentence = _VISA_WITH_OR_WITHOUT_RE.sub(" ", sentence)
        if _VISA_NO_EXPLICIT_RE.search(check_sentence) or (
            _VISA_CONTEXT_TOKEN_RE.search(check_sentence)
            and _VISA_NO_SPONSORSHIP_WITH_CONTEXT_RE.search(check_sentence)
        ):
            has_no = True
        if (
            delim != "?"
            and _VISA_YES_RE.search(sentence)
            and not _VISA_CLAUSE_NEG_RE.search(sentence)
            and not _VISA_CONDITIONAL_RE.search(sentence)
        ):
            has_yes = True

        if has_no and has_yes:
            return None

    if has_no:
        return "no"
    if has_yes:
        return "yes"
    return None


# ---------- Full rules extraction entrypoints ----------


def extract_rules(
    *,
    title: str,
    description: str,
    location_raw: str | None = None,
    pay: str | None = None,
    fx: FxConfig | None = None,
) -> ExtractedFields:
    """Run deterministic rules extraction for every filter column on a posting."""
    remote_type = extract_remote_type(title, location_raw, description)
    countries, cities, eligible_countries = extract_locations(
        title,
        location_raw,
        description,
        remote_type=remote_type,
    )
    salary = extract_salary(pay, title, description, fx=fx)
    skills = extract_skills(f"{title}\n{description}")

    return ExtractedFields(
        title_norm=extract_title_norm(title),
        role_family=extract_role_family(title),
        seniority=extract_seniority(title, description),
        min_years=extract_min_years(title, description),
        remote_type=remote_type,
        countries=countries,
        cities=cities,
        eligible_countries=eligible_countries,
        salary_min_inr=salary.min_inr,
        salary_max_inr=salary.max_inr,
        salary_text=salary.original_text,
        salary_currency=salary.currency,
        salary_period=salary.period,
        visa_sponsorship=extract_visa_sponsorship(description),
        skills=skills,
    )


def extract_rules_from_posting(
    posting: RawPosting | NormalizedPosting,
    *,
    fx: FxConfig | None = None,
) -> ExtractedFields:
    """Run deterministic rules extraction on a RawPosting or NormalizedPosting."""
    location_raw = posting.location if isinstance(posting, RawPosting) else posting.location_raw
    return extract_rules(
        title=posting.title,
        description=posting.description,
        location_raw=location_raw,
        pay=posting.pay,
        fx=fx,
    )
