"""Rule-based structured extractor for all posting filter columns."""

from __future__ import annotations

import math
import re

from jobmatch.config import FxConfig, load_fx
from jobmatch.extraction.skills import extract_skills
from jobmatch.models.extraction import (
    ExtractedFields,
    SalaryExtraction,
    Seniority,
    VisaSponsorship,
)
from jobmatch.models.posting import NormalizedPosting, RawPosting, RemoteType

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
            r"\b(?:staff|principal|distinguished|fellow|solutions?\s+architect|"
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
_DESC_SENIORITY_LINE_RE = re.compile(
    r"(?:^|\n)\s*(?:seniority|level|career\s+level)\s*[:\-]\s*([^\n]+)",
    re.IGNORECASE,
)


def extract_seniority(title: str, description: str = "") -> Seniority | None:
    """Extract seniority level from title or explicit metadata lines; never guess."""
    for level, pattern in _SENIORITY_RULES:
        if pattern.search(title):
            return level
    for match in _DESC_SENIORITY_LINE_RE.finditer(description):
        line_val = match.group(1)
        for level, pattern in _SENIORITY_RULES:
            if pattern.search(line_val):
                return level
    return None


# ---------- Minimum years ----------

_EXP_PREFERRED_TAIL_RE = re.compile(
    r"(?:\bis\s+(?:a\s+)?(?:plus|bonus|preferred)|preferred|nice\s+to\s+have|desired)\b",
    re.IGNORECASE,
)
_EXP_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"(?:minimum(?:\s+of)?|min\.?|at\s+least|requires?|requiring|with)\s+"
        r"(\d{1,2})\s*(?:\+|plus)?\s*(?:(?:-|to|–|—)\s*(\d{1,2})\s*)?(?:years?|yrs?)"
        r"(?:\s+of)?(?:\s+[A-Za-z0-9+#./-]+){0,5}\s+experience\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"(\d{1,2})\s*(?:\+|plus)\s*(?:years?|yrs?)"
        r"(?:\s+of)?(?:\s+[A-Za-z0-9+#./-]+){0,5}\s+experience\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"(\d{1,2})\s*(?:-|to|–|—)\s*(\d{1,2})\s*(?:years?|yrs?)"
        r"(?:\s+of)?(?:\s+[A-Za-z0-9+#./-]+){0,5}\s+experience\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:minimum\s+)?(?:years\s+of\s+)?experience\s*[:\-]\s*"
        r"(\d{1,2})(?:\s*(?:\+|(?:-|to|–|—)\s*(\d{1,2})))?\s*(?:years?|yrs?)\b",
        re.IGNORECASE,
    ),
)


def extract_min_years(title: str, description: str) -> int | None:
    """Extract required minimum years of experience; return None when not stated."""
    combined = f"{title}\n{description}"
    found_years: list[int] = []
    for pattern in _EXP_PATTERNS:
        for match in pattern.finditer(combined):
            sentence_end = len(combined)
            for delim in ("\n", ".", ";"):
                idx = combined.find(delim, match.end())
                if idx != -1 and idx < sentence_end:
                    sentence_end = idx
            tail = combined[match.end() : min(sentence_end, match.end() + 40)]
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
    return max(found_years) if found_years else None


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
_REMOTE_DESC_RE = re.compile(
    r"\b(?:fully\s+remote|100%\s+remote|remote[-\s]?only|remote[-\s]?first|"
    r"work\s+from\s+home|wfh|work\s+from\s+anywhere|"
    r"(?:this\s+(?:is\s+a|role\s+is|position\s+is)\s+|workplace(?:\s+type)?\s*[:\-]\s*|"
    r"location\s*[:\-]\s*)remote|"
    r"remote\s+(?:role|position|opportunity|job))\b",
    re.IGNORECASE,
)
_ONSITE_CONTEXT_RE = re.compile(
    r"\b(?:on[-\s]?site|in[-\s]?office|in[-\s]?person)\s+"
    r"(?:role|position|work|job|only|in\b|at\b)|"
    r"\b(?:fully|100%|strictly)\s+(?:on[-\s]?site|in[-\s]?office|in[-\s]?person)\b|"
    r"\b(?:work|working|located)\s+(?:on[-\s]?site|in[-\s]?office|in[-\s]?person)\b|"
    r"\b(?:workplace(?:\s+type)?|location)\s*[:\-][^\n]*?\b(?:on[-\s]?site|in[-\s]?office|in[-\s]?person)\b",
    re.IGNORECASE,
)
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


def extract_remote_type(title: str, location_raw: str | None, description: str) -> RemoteType | None:
    """Classify workplace arrangement (remote, hybrid, onsite) or return None if unclear."""
    if location_raw:
        loc_hit = _classify_remote_header(location_raw)
        if loc_hit is not None:
            return loc_hit

    title_hit = _classify_remote_header(title)
    if title_hit is not None:
        return title_hit

    if _HYBRID_RE.search(description):
        return "hybrid"
    if _REMOTE_NEGATED_RE.search(description):
        return "onsite"
    if _ONSITE_CONTEXT_RE.search(description):
        return "onsite"
    if _REMOTE_DESC_RE.search(description):
        return "remote"
    return None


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

# "Anywhere in the US" is a restriction, not worldwide eligibility: "anywhere" only means "*" when no
# place or exclusion follows it (or the place is "the world").
_UNSCOPED = (
    r"(?!\s+(?:(?:in|within|across|from)\s+(?!the\s+world\b)|"
    r"outside(?:\s+of)?\b|except(?:\s+for)?\b|excluding\b|excl\.?\b|"
    r"other\s+than\b|apart\s+from\b|(?:but\s+)?not\b))"
)
_ANYWHERE_RE = re.compile(
    rf"(?:\bwork\s+from\s+anywhere\b{_UNSCOPED}|"
    r"\bremote\s*[\(\[]\s*(?:anywhere|global|worldwide)\s*[\)\]]|"
    rf"\bremote\s*[-–—:,]\s*(?:anywhere|global|worldwide)\b{_UNSCOPED}|"
    r"\banywhere\s+in\s+the\s+world\b|"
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
# A clause runs to the end of the sentence, but the dots inside "U.S." / "U.K." do not end it.
_CLAUSE_PAT = r"((?:U\.S\.(?:A\.)?|U\.K\.|[^\n.;]){2,80})"
_ELIGIBILITY_CLAUSE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bremote\s*[\(\[]\s*([^)\]]{2,80})\s*[\)\]]", re.IGNORECASE),
    re.compile(
        rf"\bremote\s*(?:-|–|—|,|:|\bin\b|\bwithin\b)\s*(?!friendly\b|first\b|only\b){_CLAUSE_PAT}",
        re.IGNORECASE,
    ),
    re.compile(
        rf"\b(?:eligible|authorized|permitted)\s+to\s+work\s+in\s+{_CLAUSE_PAT}",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:must\s+(?:be\s+located|reside)\s+(?:in|within)|open\s+to\s+candidates\s+(?:in|from))\s+" + _CLAUSE_PAT,
        re.IGNORECASE,
    ),
    # Only where the person works or lives: "travel anywhere in India" says nothing about eligibility.
    re.compile(
        r"\b(?:work(?:ing)?(?:\s+remotely)?\s+from|remote(?:ly)?(?:\s+from)?|live|living|based|located|reside)"
        rf"\s+anywhere\s+(?:in|within|across)\s+(?!the\s+world\b){_CLAUSE_PAT}",
        re.IGNORECASE,
    ),
)
_TITLE_PAREN_LOC_RE = re.compile(r"[\(\[]([^)\]]+)[\)\]]")
_TITLE_SEGMENT_SPLIT_RE = re.compile(r"\s*[|–—]\s*|\s+-\s+")
_STATE_NON_CITY_PREFIX_RE = re.compile(
    r"(?:^|\b(?:remote|hybrid|on[-\s]?site|in[-\s]?office|in[-\s]?person|anywhere|location|workplace))\s*$",
    re.IGNORECASE,
)
_EXCLUSION_SPAN_RE = re.compile(
    r"\b(?:outside(?:\s+of)?|excluding|exclude|excludes|excl\.?|except(?:\s+for)?|"
    r"other\s+than|apart\s+from|(?:but\s+)?not(?:\s+(?:in|from|within|for|available\s+in|open\s+to))?)\s+"
    r"(?:(?!(?:\s+(?:-|–|—|\|)\s+|[.;\n\)\]])).)+",
    re.IGNORECASE,
)
_NON_PREFIX_COUNTRY_RE = re.compile(
    r"\bnon[-\s]+(U\.S\.A\.|U\.S\.|USA|US|U\.K\.|UK|EU|EMEA|APAC|LATAM|"
    r"[A-Za-z]+(?:\s+[A-Za-z]+)?)\b",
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


def _extract_countries_from_segment(segment: str, *, allow_us_state_abbrev: bool = True) -> list[str]:
    found: list[str] = []
    if _US_UPPER_RE.search(segment):
        found.append("US")
    if _UK_UPPER_RE.search(segment):
        found.append("GB")
    for code, pattern, case_sensitive_abbr in _COUNTRY_PATTERNS:
        if case_sensitive_abbr:
            continue
        if pattern.search(segment):
            found.append(code)
    # Handle ", CA" / ", NY" etc. only when Canada/Ontario isn't explicitly named, no non-US city
    # was matched in this segment, and the prefix is not a workplace label like "Remote, IN".
    if allow_us_state_abbrev and "CA" not in found:
        for state_match in _US_STATE_RE.finditer(segment):
            if state_match.group(1) in _US_STATE_CODES and not _STATE_NON_CITY_PREFIX_RE.search(
                segment[: state_match.start()]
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

        has_non_us_city = any(default_country != "US" for _, default_country in matched_cities)
        seg_countries = _extract_countries_from_segment(seg, allow_us_state_abbrev=not has_non_us_city)
        for c in seg_countries:
            if c not in seen_countries:
                seen_countries.add(c)
                countries.append(c)

        for canonical_city, default_country in matched_cities:
            if canonical_city not in seen_cities:
                seen_cities.add(canonical_city)
                cities.append(canonical_city)
            # Only infer default_country if the segment didn't name a conflicting country
            # (e.g. "London, Ontario, Canada" has "CA" already).
            if not seg_countries and default_country not in seen_countries:
                seen_countries.add(default_country)
                countries.append(default_country)

    return cities, countries


def _extract_eligible_from_clause(clause: str) -> list[str] | None:
    if _ANYWHERE_RE.search(clause):
        return ["*"]

    positive_clause, excluded_spans = _split_exclusions(clause)
    if not positive_clause.strip():
        return None

    # Check regional scopes like EMEA, EU, APAC, LATAM.
    region_codes: list[str] = []
    for region_tuple, pattern in _REGION_PATTERNS:
        if pattern.search(positive_clause):
            region_codes.extend(region_tuple)

    # Check explicit country names/codes in the positive clause.
    explicit_countries = _extract_countries_from_segment(positive_clause)
    # Also check cities inside a remote-scoped header (e.g. "Remote - Bengaluru, India").
    _, city_countries = _extract_cities_and_countries_from_text(positive_clause)

    excluded_codes: set[str] = set()
    for span in excluded_spans:
        for region_tuple, pattern in _REGION_PATTERNS:
            if pattern.search(span):
                excluded_codes.update(region_tuple)
        excluded_codes.update(_extract_countries_from_segment(span, allow_us_state_abbrev=False))

    combined = [
        code
        for code in dict.fromkeys([*region_codes, *explicit_countries, *city_countries])
        if code not in excluded_codes
    ]
    return combined or None


def extract_locations(
    title: str,
    location_raw: str | None,
    description: str,
    *,
    remote_type: RemoteType | None = None,
) -> tuple[list[str] | None, list[str] | None, list[str] | None]:
    """Extract (countries, cities, eligible_countries) without guessing from vague text."""
    header_parts: list[str] = []
    if location_raw:
        header_parts.append(location_raw)
    for match in _TITLE_PAREN_LOC_RE.finditer(title):
        header_parts.append(match.group(1))
    # Also capture a trailing "- Bengaluru" from the title, and the whole tail from a "Remote" segment on, so
    # "Backend Engineer - Remote - India" scopes the remote part to India rather than seeing "India" alone.
    trailing_title_loc = re.search(r"(?:-|–|—|\|)\s*([^|–—-]+)$", title)
    if trailing_title_loc:
        header_parts.append(trailing_title_loc.group(1))
    title_segments = [seg for seg in _TITLE_SEGMENT_SPLIT_RE.split(title) if seg.strip()]
    for index, segment in enumerate(title_segments):
        if _REMOTE_LOCATION_RE.search(segment):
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

    if eligible is None and description:
        if _ANYWHERE_RE.search(description):
            eligible = ["*"]
        else:
            for pattern in _ELIGIBILITY_CLAUSE_PATTERNS:
                for match in pattern.finditer(description):
                    candidate = _extract_eligible_from_clause(match.group(1))
                    if candidate is not None:
                        eligible = candidate
                        break
                if eligible is not None:
                    break

    return (
        countries or None,
        cities or None,
        eligible,
    )


# ---------- Salary ----------

_MAX_PLAUSIBLE_RAW_ANNUAL = 10_000_000_000.0
_MAX_PLAUSIBLE_ANNUAL_INR = 1_000_000_000

_NUM_PAT = r"(?:\d{1,2}(?:,\d{2})+,\d{3}|\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
_CURR_CODES_PAT = r"(?:INR|USD|EUR|GBP|SGD|CAD|AUD|NZD|HKD|MXN|CHF|JPY|AED)"
# Dollar codes written apart from the sign ("CAD $120k") must win over the bare "$", which would read as USD.
_DOLLAR_CODES_PAT = r"(?:USD|CAD|AUD|SGD|NZD|HKD|MXN)"
_CURR_PREFIX_PAT = (
    rf"(?:{_DOLLAR_CODES_PAT}[ \t]*\$|US\$|CA\$|C\$|A\$|AU\$|S\$|SG\$|NZ\$|HK\$|MX\$|Rs\.?|"
    rf"{_CURR_CODES_PAT}|[$₹€£])"
)
# (?!\w) rather than \b: a token ending in "." has no word boundary before a space or the end of text.
_SCALE_PAT = r"(?:l\.p\.a\.|lpa|lakhs?|lacs?|crores?|cpa|cr|k|m|l)(?!\w)"
_CURR_SUFFIX_PAT = rf"(?:\(\s*{_CURR_CODES_PAT}\s*\)|\b{_CURR_CODES_PAT}\b)"
_PERIOD_PAT = (
    r"(?:/\s*(?:hr|hour|h|day|d|wk|week|w|mo|month|m|yr|year|y|annum)(?!\w)|"
    r"(?:per|an?)\s+(?:hour|day|week|month|year|annum)(?!\w)|"
    r"\b(?:hourly|daily|weekly|monthly|yearly|annually|annual|p\.a\.|pa|p\.m\.|pm|pcm|p\.w\.)(?!\w)|"
    r"\(\s*(?:(?:1\s+)?(?:hr|hour|day|wk|week|mo|month|yr|year)s?|"
    r"per-(?:hour|day|week|month|year)(?:-(?:salary|wage))?|"
    r"hourly|daily|weekly|monthly|yearly|annually|annual)\s*\))"
)
_PRESENT_UNKNOWN_INTERVAL_RE = re.compile(
    r"^\s*(?:"
    r"/\s*(?!base\b|ote\b|total\b|cash\b|equity\b|bonus\b)[A-Za-z0-9_-]+|"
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
_ANY_PAREN_INTERVAL_RE = re.compile(r"^\s*\(\s*([^)]+?)\s*\)")

_SALARY_RANGE_RE = re.compile(
    rf"(?P<prefix_bound>\b(?:up\s+to|from|starting\s+at)\s+)?"
    rf"(?P<c1>{_CURR_PREFIX_PAT})?\s*"
    rf"(?P<prefix_bound_post>\b(?:up\s+to|from|starting\s+at)\s+)?"
    rf"(?P<n1>{_NUM_PAT})(?P<plus_n1>\+(?![ \t]*(?:\d|[$₹€£])))?\s*"
    rf"(?P<s1>{_SCALE_PAT})?"
    rf"(?:\s*(?P<c1_post>{_CURR_SUFFIX_PAT}))?"
    rf"(?P<plus>\+(?![ \t]*(?:\d|[$₹€£]|(?:INR|USD|EUR|GBP|SGD|CAD|AUD|NZD|HKD|MXN|CHF|JPY|AED)\b)))?"
    rf"(?:\s*(?P<sep>-|–|—|\bto\b)\s*"
    rf"(?P<c2>{_CURR_PREFIX_PAT})?\s*"
    rf"(?P<n2>{_NUM_PAT})\s*"
    rf"(?P<s2>{_SCALE_PAT})?"
    rf"(?:\s*(?P<c2_post>{_CURR_SUFFIX_PAT}))?"
    rf")?"
    rf"(?:\s*(?P<c_end>{_CURR_SUFFIX_PAT}))?"
    rf"(?:\s*(?P<period>{_PERIOD_PAT}))?"
    rf"(?:\s*(?P<c_tail>{_CURR_SUFFIX_PAT}))?",
    re.IGNORECASE,
)

_NON_SALARY_CONTEXT_RE = re.compile(
    r"\b(?:funding|raised|series\s+[a-e]|seed\s+round|valuation|revenue|arr|mrr|stipend|"
    r"allowance|referral|401\s*\(?k\)?|market\s+cap|users|customers|downloads|"
    r"signing\s+bonus|sign[-\s]?on(?:\s+bonus)?|relocation|budget|bonus|equity|rsu|"
    r"stock\s+options?|tuition|reimbursement|payments?|cloud\s+credits?|credits)\b",
    re.IGNORECASE,
)
_SALARY_CUE_RE = re.compile(
    r"\b(?:salary|salaries|compensation|ctc|ote|remuneration|"
    r"base\s+pay|(?:annual|yearly|monthly|weekly|hourly|starting|base|target|total)\s+(?:pay|package|comp)|"
    r"pay\s+(?:range|is|of|starts?\s+at|from)|"
    r"wage|wages|hourly\s+rate|day\s+rate)\b|\bpay\s*[:\-]",
    re.IGNORECASE,
)
_SALARY_CLAUSE_SPLIT_RE = re.compile(r"(?:[.;!?\n,+]|\s[+&]\s|\b(?:and|plus|with)\b)", re.IGNORECASE)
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


def _has_salary_cue(text: str, start: int, end: int) -> bool:
    """Check whether the immediate clause around a match explicitly names pay/salary."""
    before = text[max(0, start - 60) : start]
    before_clause = _SALARY_CLAUSE_SPLIT_RE.split(before)[-1]
    if _SALARY_CUE_RE.search(before_clause):
        return True
    after = text[end : min(len(text), end + 40)]
    after_clause = _SALARY_CLAUSE_SPLIT_RE.split(after)[0]
    return bool(_SALARY_CUE_RE.search(after_clause))


def _is_non_salary_context(text: str, start: int, end: int) -> bool:
    """Check whether the immediate clause around a monetary match marks it as non-salary."""
    before = text[max(0, start - 45) : start]
    before_phrase = _NON_SALARY_BEFORE_DELIM_RE.split(before)[-1]
    if _NON_SALARY_CONTEXT_RE.search(before_phrase):
        return True

    after = text[end : min(len(text), end + 35)]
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
    for tok in (match.group("c1"), match.group("c2")):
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
    if norm in {"lakh", "lakhs", "lac", "lacs", "l"}:
        return (100_000.0, False, True)
    if norm == "cpa":
        return (10_000_000.0, True, True)
    if norm in {"crore", "crores", "cr"}:
        return (10_000_000.0, False, True)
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


def _parse_salary_from_text(text: str, fx: FxConfig, *, from_pay: bool = False) -> SalaryExtraction | None:
    if not text or not text.strip():
        return None
    for match in _SALARY_RANGE_RE.finditer(text):
        s1_mult, s1_ann, s1_inr = _parse_scale(match.group("s1"))
        s2_mult, s2_ann, s2_inr = _parse_scale(match.group("s2"))

        currency = _resolve_currency(match, s1_inr=s1_inr, s2_inr=s2_inr)
        if currency is None:
            continue

        # Exclude non-salary monetary mentions when the amount itself is in a non-salary phrase.
        if _is_non_salary_context(text, match.start(), match.end()):
            continue

        n1_val = float(match.group("n1").replace(",", ""))
        n2_raw = match.group("n2")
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
            if _has_unknown_interval(text[match.end() :], from_pay=from_pay):
                continue
            if (s1_ann or s2_ann) or (
                raw_v1 >= 10_000 and (from_pay or _has_salary_cue(text, match.start(), match.end()))
            ):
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
                    if not math.isfinite(annual_raw) or annual_raw > _MAX_PLAUSIBLE_RAW_ANNUAL:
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
        if (min_inr_f is not None and (not math.isfinite(min_inr_f) or min_inr_f > _MAX_PLAUSIBLE_ANNUAL_INR)) or (
            max_inr_f is not None and (not math.isfinite(max_inr_f) or max_inr_f > _MAX_PLAUSIBLE_ANNUAL_INR)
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
) -> SalaryExtraction:
    """Extract salary bounds converted to annual INR via `fx`, always keeping original text."""
    active_fx = load_fx() if fx is None else fx
    if pay and pay.strip():
        from_pay = _parse_salary_from_text(pay, active_fx, from_pay=True)
        if from_pay is not None:
            return from_pay
        return SalaryExtraction(original_text=pay)

    for source_text in (title, description):
        parsed = _parse_salary_from_text(source_text, active_fx, from_pay=False)
        if parsed is not None:
            return parsed

    return SalaryExtraction()


# ---------- Visa sponsorship ----------

_VISA_ADV_GAP = (
    r"(?:\s+(?:currently|presently|at\s+this\s+time|at\s+the\s+moment|right\s+now|"
    r"generally|typically|usually|able|eligible|willing|ready|in\s+a\s+position|to)){0,4}"
)
_VISA_NO_RE = re.compile(
    rf"\b(?:no\s+(?:visa\s+)?sponsorship|"
    rf"(?:unable|cannot|can't|will\s+not|won't|does\s+not|do\s+not|doesn't|don't|"
    rf"are\s+not|is\s+not|aren't|isn't|not|never|no\s+longer){_VISA_ADV_GAP}\s+"
    rf"(?:provide|provides|providing|offer|offers|offering|support|supports|supporting|"
    rf"sponsor|sponsors|sponsoring)?\s*"
    rf"(?:any\s+)?(?:work\s+)?(?:h[- ]?1b\s+)?(?:visa\s+)?sponsor(?:ship|ing)?|"
    rf"(?:cannot|can't|will\s+not|won't|does\s+not|do\s+not|doesn't|don't|never|not|unable\s+to)"
    rf"{_VISA_ADV_GAP}\s+sponsor\s+(?:work\s+|h[- ]?1b\s+)?visas?|"
    rf"sponsorship\s+(?:is\s+)?(?:not{_VISA_ADV_GAP}\s+(?:available|offered|provided|supported)|unavailable)|"
    rf"visa\s+sponsorship\s*[:\-]\s*no\b|"
    rf"without\s+(?:requiring\s+)?(?:future\s+)?(?:visa\s+)?sponsorship|"
    rf"not\s+(?:able|eligible)\s+to\s+sponsor)\b",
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
    r"decline|declines|declining|refuse|refuses|refusing|rarely|seldom|impossible)\b|n['’]t\b",
    re.IGNORECASE,
)
_SENTENCE_BOUNDARY_RE = re.compile(r"[.!?\n;]")


def extract_visa_sponsorship(description: str) -> VisaSponsorship | None:
    """Extract explicit visa sponsorship policy ('yes' or 'no'); return None if unstated."""
    if not description or not description.strip():
        return None
    if _VISA_NO_RE.search(description):
        return "no"
    for match in _VISA_YES_RE.finditer(description):
        prev_sep = -1
        for sep_match in _SENTENCE_BOUNDARY_RE.finditer(description, 0, match.start()):
            prev_sep = sep_match.end()
        sent_start = 0 if prev_sep == -1 else prev_sep
        next_sep_match = _SENTENCE_BOUNDARY_RE.search(description, match.end())
        if next_sep_match is not None and next_sep_match.group(0) == "?":
            continue
        if _VISA_CLAUSE_NEG_RE.search(description[sent_start : match.end()]):
            continue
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
