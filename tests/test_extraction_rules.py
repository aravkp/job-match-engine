"""Table-driven tests for jobmatch.extraction.rules across all filter columns."""

from __future__ import annotations

import time

import pytest

from jobmatch.config import FxConfig
from jobmatch.extraction.rules import (
    EMEA_COUNTRIES,
    extract_locations,
    extract_min_years,
    extract_remote_type,
    extract_role_family,
    extract_rules,
    extract_rules_from_posting,
    extract_salary,
    extract_seniority,
    extract_title_norm,
    extract_visa_sponsorship,
)
from jobmatch.ingest.adapters.base import format_salary_range
from jobmatch.ingest.normalize import normalize_posting
from jobmatch.models.posting import RawPosting


def _test_fx() -> FxConfig:
    return FxConfig(
        as_of="2026-12-16",
        source="synthetic-test",
        inr_per={
            "INR": 1.0,
            "USD": 85.0,
            "EUR": 92.0,
            "GBP": 108.0,
            "CAD": 62.0,
            "AUD": 55.0,
            "SGD": None,
        },
        periods={
            "hour": 2080.0,
            "day": 260.0,
            "week": 52.0,
            "month": 12.0,
            "year": 1.0,
        },
    )


@pytest.mark.parametrize(
    ("title", "expected"),
    [
        ("Sr. Backend Engineer (Remote, US)", "senior backend engineer"),
        ("Jr. SWE - Bengaluru", "junior software engineer"),
        ("Staff MLE (m/f/d)", "staff machine learning engineer"),
        ("C++ Systems Eng. [Req-42]", "c++ systems engineer"),
        ("   ", None),
    ],
)
def test_extract_title_norm(title: str, expected: str | None) -> None:
    assert extract_title_norm(title) == expected


@pytest.mark.parametrize(
    ("title", "expected"),
    [
        ("Senior Backend Engineer", "backend"),
        ("Frontend Software Engineer (React)", "frontend"),
        ("Full-Stack Developer", "fullstack"),
        ("Machine Learning Engineer", "ml_ai"),
        ("Data Engineer - Platform", "data_engineering"),
        ("Data Scientist", "data_science"),
        ("BI Analyst", "data_analytics"),
        ("Site Reliability Engineer (SRE)", "devops_sre"),
        ("Application Security Engineer", "security"),
        ("QA Automation Engineer", "qa_test"),
        ("Embedded Firmware Engineer", "embedded_firmware"),
        ("iOS Engineer", "mobile"),
        ("Engineering Manager", "engineering_management"),
        ("Eng. Manager", "engineering_management"),
        ("Eng. Mgr", "engineering_management"),
        ("Technical Product Manager", "product"),
        ("Associate Product Manager", "product"),
        ("Product Designer", "design"),
        ("Software Engineer", "software"),
        ("Go-To-Market Lead", None),
        ("Account Executive", None),
        ("Technical Recruiter - Machine Learning", None),
        ("Account Executive, DevOps", None),
        ("Executive Assistant, Office of the CTO", None),
        ("Sales Representative - Cybersecurity", None),
        ("Technical Writer, Frontend", None),
        ("Machine Learning Recruiter", None),
    ],
)
def test_extract_role_family(title: str, expected: str | None) -> None:
    assert extract_role_family(title) == expected


@pytest.mark.parametrize(
    ("title", "description", "expected"),
    [
        ("Software Engineering Intern", "", "intern"),
        ("Junior Backend Developer", "", "entry"),
        ("Associate Software Engineer", "", "entry"),
        ("Software Engineer II", "", "mid"),
        ("Senior Data Engineer", "", "senior"),
        ("Staff Software Engineer", "", "staff_plus"),
        ("Principal Solutions Architect", "", "staff_plus"),
        ("Engineering Manager, Core", "", "manager"),
        ("Eng. Manager", "", "manager"),
        ("Eng. Mgr", "", "manager"),
        ("Associate Director of Engineering", "", "manager"),
        ("Associate Product Manager", "", "entry"),
        ("Postdoctoral Research Fellow", "", None),
        ("Teaching Fellow", "", None),
        ("Executive Assistant, Office of the CTO", "", None),
        ("Internship Coordinator", "", None),
        ("Intern Program Manager", "", None),
        ("Recruiter to the VP of Sales", "", None),
        ("Senior Care Assistant", "", None),
        ("Chief of Staff", "", None),
        ("Staff Accountant", "", None),
        ("Member of Technical Staff", "", None),
        ("Assistant to the Director", "", None),
        ("Executive Assistant to VP", "", None),
        ("Software Engineer", "Level: Senior", None),
        ("Software Engineer", "Build APIs in Python.", None),
    ],
)
def test_extract_seniority(title: str, description: str, expected: str | None) -> None:
    assert extract_seniority(title, description) == expected


def test_long_title_gives_unknown_title_fields() -> None:
    title = "Senior Backend Engineer " * 20
    assert extract_title_norm(title) is None
    assert extract_role_family(title) is None
    assert extract_seniority(title) is None


# ---------- Fields the rules never read ----------


@pytest.mark.parametrize(
    "description",
    [
        "Requires 5+ years of experience with Python.",
        "You have at least 3 years of professional experience.",
        "Our founders have 20+ years of experience in fintech. Freshers welcome.",
        "The CEO brings 18+ years of payments experience.",
        "We do not currently offer visa sponsorship.",
        "Visa sponsorship is available for this role.",
        "We do not sponsor events or meetups.",
        "Whether we sponsor visas depends on the role.",
        "",
    ],
)
def test_rules_never_read_min_years_or_visa(description: str) -> None:
    assert extract_min_years("Backend Engineer", description) is None
    assert extract_visa_sponsorship(description) is None
    fields = extract_rules(title="Backend Engineer", description=description, fx=_test_fx())
    assert fields.min_years is None
    assert fields.visa_sponsorship is None


# ---------- Location field ----------

_EMEA = list(EMEA_COUNTRIES)


@pytest.mark.parametrize(
    ("location_raw", "remote_type", "countries", "cities", "eligible"),
    [
        # Acceptance shapes
        ("Remote (US only)", "remote", ["US"], None, ["US"]),
        ("Remote - India", "remote", ["IN"], None, ["IN"]),
        ("Remote, EMEA", "remote", None, None, _EMEA),
        ("Remote - US", "remote", ["US"], None, ["US"]),
        ("US-Remote", "remote", ["US"], None, ["US"]),
        ("Remote, US & Canada", "remote", ["US", "CA"], None, ["US", "CA"]),
        ("Remote - Worldwide", "remote", None, None, ["*"]),
        ("Remote - anywhere in the US", "remote", ["US"], None, ["US"]),
        ("Remote - London, UK", "remote", ["GB"], ["London"], ["GB"]),
        ("Remote - India, Singapore", "remote", ["IN", "SG"], None, ["IN", "SG"]),
        # A city or state named beside the country words must lie inside them; worldwide words with a place named
        # are not worldwide
        ("Remote - Anywhere in California", "remote", ["US"], None, None),
        ("Remote - Anywhere in Karnataka", "remote", ["IN"], None, None),
        ("Remote - Anywhere in Bengaluru", "remote", ["IN"], ["Bengaluru"], None),
        ("Remote - Worldwide, London", "remote", ["GB"], ["London"], None),
        ("Remote - Canada or New York", "remote", ["CA", "US"], ["New York"], None),
        ("Remote - India or California", "remote", ["IN", "US"], None, None),
        ("Remote - Bengaluru, EMEA", "remote", ["IN"], ["Bengaluru"], None),
        ("Remote - US or Worldwide", "remote", ["US"], None, None),
        ("Remote - India or anywhere", "remote", ["IN"], None, None),
        ("Remote (Global), US", "remote", ["US"], None, None),
        # Vague remote: remote, but nobody said where
        ("Remote", "remote", None, None, None),
        ("Remote - Austin, TX", "remote", ["US"], ["Austin"], None),
        # Exclusions, negations, IANA time zones and anything else unrecognised: everything unknown
        ("Remote (Europe/Berlin)", None, None, None, None),
        ("Remote - America/New_York", None, None, None, None),
        ("Remote - America/Los_Angeles", None, None, None, None),
        ("Remote (Europe/London)", None, None, None, None),
        ("Remote (outside the US)", None, None, None, None),
        ("Remote - excluding India", None, None, None, None),
        ("Remote (except Germany)", None, None, None, None),
        ("Remote, not US", None, None, None, None),
        ("Remote, no US", None, None, None, None),
        ("Remote - anywhere but India", None, None, None, None),
        ("Remote - all countries but the US", None, None, None, None),
        ("Remote (ex-US)", None, None, None, None),
        ("Remote - minus Germany", None, None, None, None),
        ("Remote (US time zones)", None, None, None, None),
        ("Remote-friendly", None, None, None, None),
        ("Multiple locations", None, None, None, None),
        ("Remote - IN", None, None, None, None),
        # Cities: a state or country next to the city decides; one that does not fit gives unknown
        ("Bengaluru, Karnataka, India", None, ["IN"], ["Bengaluru"], None),
        # A country code after a full state name must be that state's own country.
        ("Bangalore, Karnataka, IN", None, ["IN"], ["Bengaluru"], None),
        ("Karnataka, IN", None, ["IN"], None, None),
        ("Bangalore, India, IN", None, ["IN"], ["Bengaluru"], None),
        ("United States, IN", None, None, None, None),
        ("Tirupati, India", None, ["IN"], None, None),
        ("Greater Noida, India", None, ["IN"], None, None),
        ("Bengaluru-VTP, India", None, ["IN"], None, None),
        ("Lucknow, India; Milan, Italy", None, ["IN", "IT"], None, None),
        ("New Paris, India", None, None, None, None),
        ("Remote-Friendly, India", None, None, None, None),
        ("Excluding, India", None, None, None, None),
        ("Not Eligible, India", None, None, None, None),
        ("multiple locations, India", None, None, None, None),
        ("Tirupati, IN", None, None, None, None),
        ("Tirupati, India or Spain", None, None, None, None),
        ("Paris, India, IN", None, None, None, None),
        ("Toronto, Ontario, CA", None, ["CA"], ["Toronto"], None),
        ("Indiana, IN", None, None, None, None),
        ("San Francisco, California, CA", None, None, None, None),
        ("Bangalore, Karnataka, DE", None, None, None, None),
        ("Bengaluru, IN", None, ["IN"], ["Bengaluru"], None),
        ("Berlin, DE", None, ["DE"], ["Berlin"], None),
        ("San Francisco, CA", None, ["US"], ["San Francisco"], None),
        ("Austin, Texas, USA", None, ["US"], ["Austin"], None),
        ("Washington, D.C.", None, ["US"], ["Washington, D.C."], None),
        ("Toronto, ON, Canada", None, ["CA"], ["Toronto"], None),
        ("Cambridge, MA", None, ["US"], ["Cambridge"], None),
        ("Cambridge, Ontario", None, ["CA"], ["Cambridge"], None),
        ("Cambridge, UK", None, ["GB"], ["Cambridge"], None),
        ("Cambridge", None, None, ["Cambridge"], None),
        ("San Jose", None, None, ["San Jose"], None),
        ("San Jose, CA", None, ["US"], ["San Jose"], None),
        # A city with no country makes the country list unknown rather than partial
        ("London; Dublin", None, None, ["London", "Dublin"], None),
        ("New York or Vancouver", None, None, ["New York", "Vancouver"], None),
        ("Dublin, CA", None, ["US"], ["Dublin"], None),
        ("Dublin, Ireland", None, ["IE"], ["Dublin"], None),
        ("Paris, TX", None, ["US"], ["Paris"], None),
        ("Melbourne, FL", None, ["US"], ["Melbourne"], None),
        ("Manchester, NH", None, ["US"], ["Manchester"], None),
        ("Vancouver, WA", None, ["US"], ["Vancouver"], None),
        ("Vancouver, BC", None, ["CA"], ["Vancouver"], None),
        ("Remote - Cambridge, MA", "remote", ["US"], ["Cambridge"], None),
        ("Vancouver, CA", None, None, None, None),
        ("London, Ontario", None, None, None, None),
        ("Indore, IN", None, None, None, None),
        ("Coimbatore, IN", None, None, None, None),
        ("Cologne, DE", None, None, None, None),
        ("Remote - Stuttgart, DE", None, None, None, None),
        ("Calgary, CA", None, None, None, None),
        ("Bogota, CO", None, None, None, None),
        ("San Jose, Costa Rica", None, None, None, None),
        ("Bengaluru, Texas", None, None, None, None),
        ("Ontario, USA", None, None, None, None),
        # Workplace words
        ("Hybrid - Bengaluru", "hybrid", ["IN"], ["Bengaluru"], None),
        ("In office - Pune, India", "onsite", ["IN"], ["Pune"], None),
        ("Remote/Hybrid", None, None, None, None),
        # Alternatives: one remote type only when every alternative has the same one
        ("New York, NY; Remote", None, ["US"], ["New York"], None),
        ("Remote - US; Remote - Canada", "remote", ["US", "CA"], None, ["US", "CA"]),
        ("Remote - US; Remote", "remote", ["US"], None, None),
        ("   ", None, None, None, None),
    ],
)
def test_location_field(
    location_raw: str,
    remote_type: str | None,
    countries: list[str] | None,
    cities: list[str] | None,
    eligible: list[str] | None,
) -> None:
    assert extract_remote_type("Backend Engineer", location_raw) == remote_type
    got_countries, got_cities, got_eligible = extract_locations("Backend Engineer", location_raw)
    assert got_countries == countries
    assert got_cities == cities
    assert got_eligible == eligible


def test_location_field_beats_title_even_when_unreadable() -> None:
    # The field says something the rules cannot read; the title must not fill the gap.
    assert extract_remote_type("Backend Engineer (Remote, US)", "Remote - anywhere but India") is None
    assert extract_locations("Backend Engineer (Remote, US)", "Remote - anywhere but India") == (None, None, None)


def test_overlong_location_field_is_unknown() -> None:
    assert extract_locations("Engineer", "Remote - India " + "x" * 400) == (None, None, None)


# ---------- Title, when the location field is empty ----------


@pytest.mark.parametrize(
    ("title", "remote_type", "countries", "cities", "eligible"),
    [
        ("Sr. Backend Engineer (Remote, US only)", "remote", ["US"], None, ["US"]),
        ("Remote, EMEA - Backend Engineer", "remote", None, None, _EMEA),
        ("Backend Engineer (Remote)", "remote", None, None, None),
        ("Backend Engineer - Bengaluru", None, ["IN"], ["Bengaluru"], None),
        ("Backend Engineer | Hybrid | London", "hybrid", ["GB"], ["London"], None),
        ("Backend Engineer (Python) - Remote - US", "remote", ["US"], None, ["US"]),
        ("Backend Engineer (Python) - Bengaluru", None, ["IN"], ["Bengaluru"], None),
        # A bracket or dash part after a location part that does not read makes the title location unknown
        ("Backend Engineer - Remote - Europe (excluding UK)", None, None, None, None),
        ("Backend Engineer - Remote - US (except California)", None, None, None, None),
        ("Backend Engineer - Remote, India (not eligible)", None, None, None, None),
        ("Backend Engineer - Remote (not available)", None, None, None, None),
        ("Backend Engineer (Remote) (excluding UK)", None, None, None, None),
        ("Backend Engineer (Remote) (not eligible)", None, None, None, None),
        ("Backend Engineer - Remote - India - not eligible", None, None, None, None),
        ("Backend Engineer - Remote - Europe - excluding Scandinavia", None, None, None, None),
        ("Remote, India - not eligible", None, None, None, None),
        ("Backend Engineer - Remote (Europe/Berlin)", None, None, None, None),
        ("Backend Engineer - Remote - America/New_York", None, None, None, None),
        ("Backend Engineer - Remote (Global) - US", "remote", ["US"], None, None),
        ("Remote Sensing Engineer - India", None, None, None, None),
        # Workplace words that are part of the job title are not a location
        ("Hybrid Cloud Engineer", None, None, None, None),
        ("Hybrid Mobile Developer", None, None, None, None),
        ("Remote Sensing Scientist", None, None, None, None),
        ("Remote Backend Engineer", None, None, None, None),
        ("Engineer - London Stock Exchange Group", None, None, None, None),
        ("Engineer (not remote)", None, None, None, None),
        ("Engineer (ML)", None, None, None, None),
        ("Backend Engineer", None, None, None, None),
    ],
)
def test_title_location_when_field_empty(
    title: str,
    remote_type: str | None,
    countries: list[str] | None,
    cities: list[str] | None,
    eligible: list[str] | None,
) -> None:
    assert extract_remote_type(title, None) == remote_type
    assert extract_locations(title, None) == (countries, cities, eligible)


def test_title_does_not_override_location_field() -> None:
    # "Hybrid Cloud Engineer" with a plain city: the title word is not a workplace type.
    assert extract_remote_type("Hybrid Cloud Engineer", "Bengaluru, India") is None
    assert extract_remote_type("Remote Sensing Scientist", "Bengaluru") is None


@pytest.mark.parametrize(
    "description",
    [
        "Remote, open to candidates in India.",
        "This role is not open to candidates in India.",
        "Perk: work from anywhere for 4 weeks a year.",
        "Onsite in New York. We do not offer work from anywhere.",
    ],
)
def test_description_never_sets_location_or_remote_fields(description: str) -> None:
    fields = extract_rules(title="Backend Engineer", location_raw=None, description=description, fx=_test_fx())
    assert fields.remote_type is None
    assert fields.countries is None
    assert fields.cities is None
    assert fields.eligible_countries is None


# ---------- Salary: the source's salary field only ----------


@pytest.mark.parametrize(
    ("pay", "min_inr", "max_inr", "currency", "period"),
    [
        # Acceptance strings
        ("₹12-18 LPA", 1_200_000, 1_800_000, "INR", "year"),
        ("$120k–$150k/yr", 10_200_000, 12_750_000, "USD", "year"),
        ("€45/hour", 8_611_200, 8_611_200, "EUR", "hour"),
        ("18,00,000 INR per annum", 1_800_000, 1_800_000, "INR", "year"),
        ("$120,000 CAD per year", 7_440_000, 7_440_000, "CAD", "year"),
        ("Rs. 12 LPA", 1_200_000, 1_200_000, "INR", "year"),
        ("₹1.5 lakh per month", 1_800_000, 1_800_000, "INR", "month"),
        ("INR 35L - 50L (1 YEAR)", 3_500_000, 5_000_000, "INR", "year"),
        ("1,00,000 INR per month", 1_200_000, 1_200_000, "INR", "month"),
        ("12,34,567 INR per annum", 1_234_567, 1_234_567, "INR", "year"),
        ("$1,200,000 per year", 102_000_000, 102_000_000, "USD", "year"),
        # A decimal comma is not digit grouping: unknown, not 100 times too high
        ("€45,50/hour", None, None, None, None),
        ("€15,50 per hour", None, None, None, None),
        ("12,50 EUR per hour", None, None, None, None),
        ("EUR 45,00 per hour", None, None, None, None),
        ("$1,20 per hour", None, None, None, None),
        # Shapes the Ashby and Lever adapters emit
        ("INR 150000 - 250000 (1 MONTH)", 1_800_000, 3_000_000, "INR", "month"),
        ("USD 45 - 60 (1 HOUR)", 7_956_000, 10_608_000, "USD", "hour"),
        ("USD up to 150000 (1 YEAR)", None, 12_750_000, "USD", "year"),
        ("INR 2800000 - 4200000 (per-year-salary)", 2_800_000, 4_200_000, "INR", "year"),
        ("USD 12000 - 15000 (per-week-salary)", 53_040_000, 66_300_000, "USD", "week"),
        ("INR 3500000 - 5000000 (1 YEAR); INR 4000000 - 6000000 (1 YEAR)", 3_500_000, 6_000_000, "INR", "year"),
        # A currency with a null rate: unknown INR, currency and period kept
        ("SGD 9000 (1 MONTH)", None, None, "SGD", "month"),
        # No period: unknown bounds (no "big number means annual" rule)
        ("$120k", None, None, "USD", None),
        ("12 lakh", None, None, None, None),
        ("USD 120000 - 150000", None, None, "USD", None),
        # No currency
        ("120000 - 150000 (1 YEAR)", None, None, None, "year"),
        # Anything outside the grammar: unknown
        ("INR 35L - 50L + Equity + Signing Bonus", None, None, None, None),
        ("$120,000 EUR per year", None, None, None, None),
        ("12 LPA per month", None, None, None, None),
        ("From $120k to $150k a year", None, None, None, None),
        ("$120k+ per year", None, None, None, None),
        ("Competitive", None, None, None, None),
        ("USD 150000 - 120000 (1 YEAR)", None, None, None, None),
        ("INR 3500000 (1 YEAR); USD 50000 (1 YEAR)", None, None, None, None),
        ("USD 120000 (2 WEEK)", None, None, None, None),
        # Implausible or huge amounts: unknown, never an error
        ("$99999999999999999999 per year", None, None, None, None),
        ("$" + "9" * 400 + " per year", None, None, None, None),
        ("USD 1 (1 YEAR)", None, None, "USD", "year"),
        ("USD 900000000 (1 YEAR)", None, None, "USD", "year"),
    ],
)
def test_salary_field(
    pay: str,
    min_inr: int | None,
    max_inr: int | None,
    currency: str | None,
    period: str | None,
) -> None:
    salary = extract_salary(pay, fx=_test_fx())
    assert salary.min_inr == min_inr
    assert salary.max_inr == max_inr
    assert salary.currency == currency
    assert salary.period == period
    assert salary.original_text == pay.strip()


def test_salary_through_the_ashby_formatter() -> None:
    pay = format_salary_range(currency="INR", min_value=150000, max_value=250000, interval="1 MONTH")
    assert pay == "INR 150000 - 250000 (1 MONTH)"
    salary = extract_salary(pay, fx=_test_fx())
    assert (salary.min_inr, salary.max_inr, salary.period) == (1_800_000, 3_000_000, "month")


def test_salary_with_real_null_fx_keeps_text() -> None:
    # config/fx.yaml has null rates until the author fills it: bounds unknown, text kept.
    salary = extract_salary("USD 120000 - 150000 (1 YEAR)")
    assert salary.min_inr is None
    assert salary.max_inr is None
    assert salary.original_text == "USD 120000 - 150000 (1 YEAR)"
    assert salary.currency == "USD"


def test_empty_salary_field() -> None:
    assert extract_salary(None, fx=_test_fx()).original_text is None
    assert extract_salary("  ", fx=_test_fx()).original_text is None


@pytest.mark.parametrize(
    "description",
    [
        "Salary: ₹30 LPA.",
        "Pay: $120k–$150k/yr.",
        "You will manage an ad spend of $20,000 per month.",
        "We are backed by a $25M seed round.",
        "Compensation includes a $500/month housing stipend.",
        "Perks: gym membership worth $50/month. Salary: ₹30 LPA.",
    ],
)
def test_description_never_sets_salary(description: str) -> None:
    fields = extract_rules(title="Backend Engineer", description=description, pay=None, fx=_test_fx())
    assert fields.salary_min_inr is None
    assert fields.salary_max_inr is None
    assert fields.salary_text is None


# ---------- Whole posting ----------


def test_extract_rules_end_to_end_from_raw_posting() -> None:
    raw = RawPosting(
        external_id="syn-1",
        url="https://example.invalid/jobs/1",
        title="SYNTHETIC Sr. Backend Engineer (Remote, US only)",
        company="Examplecorp",
        location="Remote (US only)",
        description=(
            "Requires 4+ years of backend experience with Go, Python, and Kubernetes. "
            "Pay: $200k–$250k/yr. We are unable to sponsor visas."
        ),
        pay="USD 120000 - 150000 (1 YEAR)",
        remote_type="remote",
    )
    fields = extract_rules_from_posting(raw, fx=_test_fx())
    assert fields.title_norm == "synthetic senior backend engineer"
    assert fields.role_family == "backend"
    assert fields.seniority == "senior"
    assert fields.min_years is None
    assert fields.remote_type == "remote"
    assert fields.countries == ["US"]
    assert fields.cities is None
    assert fields.eligible_countries == ["US"]
    assert fields.salary_min_inr == 10_200_000
    assert fields.salary_max_inr == 12_750_000
    assert fields.salary_text == "USD 120000 - 150000 (1 YEAR)"
    assert fields.visa_sponsorship is None
    assert fields.skills == ["go", "kubernetes", "python"]


def test_extract_rules_all_unknown_posting() -> None:
    fields = extract_rules(
        title="SYNTHETIC Opportunity",
        description="Join Examplecorp to do impactful work. Competitive compensation.",
        location_raw=None,
        pay=None,
        fx=_test_fx(),
    )
    assert fields.title_norm == "synthetic opportunity"
    assert fields.role_family is None
    assert fields.seniority is None
    assert fields.min_years is None
    assert fields.remote_type is None
    assert fields.countries is None
    assert fields.cities is None
    assert fields.eligible_countries is None
    assert fields.salary_min_inr is None
    assert fields.salary_max_inr is None
    assert fields.salary_text is None
    assert fields.visa_sponsorship is None
    assert fields.skills == []


# ---------- Hostile input: bounded time, no errors ----------


@pytest.mark.parametrize(
    "hostile",
    [
        "1," + ("11," * 60_000),
        "$1," + ("11," * 30_000),
        "from " * 20_000,
        "x" + (" " * 40_000) + "y",
        "$ " * 20_000,
        "visa sponsorship is available not. " * 10_000,
        "(remote" * 20_000,
        "Remote, " * 20_000,
        " " * 20_000,
        "skills:," * 10_000,
        "languages: a," * 6_000,
        "stack - x/" * 8_000,
        "(Remote) (" * 8_000,
    ],
)
def test_extract_rules_bounded_time_on_hostile_input(hostile: str) -> None:
    started = time.perf_counter()
    fields = extract_rules(title=hostile, description=hostile, location_raw=hostile, pay=hostile, fx=_test_fx())
    elapsed = time.perf_counter() - started
    assert elapsed < 2.0
    assert fields.salary_min_inr is None
    assert fields.salary_max_inr is None
    assert fields.min_years is None
    assert fields.visa_sponsorship is None
    assert fields.eligible_countries is None


def test_normalize_and_extract_bounded_time_on_u2028_runs() -> None:
    raw = RawPosting(
        external_id="syn-u2028",
        url="https://example.invalid/jobs/u2028",
        title="SYNTHETIC Engineer",
        company="Acme Labs",
        description="x" + (" " * 15_000) + "y",
    )
    started = time.perf_counter()
    normalized = normalize_posting(raw)
    fields = extract_rules_from_posting(normalized, fx=_test_fx())
    elapsed = time.perf_counter() - started
    assert elapsed < 0.5
    assert fields.salary_min_inr is None
    assert fields.salary_max_inr is None
