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
        ("Product Designer", "design"),
        ("Software Engineer", "software"),
        ("Go-To-Market Lead", None),
        ("Account Executive", None),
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


@pytest.mark.parametrize(
    ("title", "description", "expected"),
    [
        ("Backend Engineer", "Requires 3+ years of Python experience.", 3),
        ("SWE", "At least 5 years of software engineering experience.", 5),
        ("ML Engineer", "Requires 2-4 years of hands-on ML experience.", 2),
        ("Entry SWE", "Requires 0-2 years of industry experience.", 0),
        ("Senior SWE", "Minimum 6 years of backend experience. 8 years preferred.", 6),
        ("Staff SWE", "Must have 7+ years of distributed systems experience and 2+ years with SQL.", 7),
        ("SWE", "You have 3+ years of experience with Python.", 3),
        ("SWE", "Requirements: 3+ years of Python experience.", 3),
        ("SWE", "3+ years of Python experience is required.", 3),
        ("SWE", "Requires 5+ years of experience as an engineering manager.", 5),
        ("SWE", "You bring at least 4 years of Go experience.", 4),
        ("SWE", "You have 5+ years of backend experience and must have 2+ years of Python experience.", 2),
        # Uncued experience phrases and non-candidate / company / team tenure stay unknown.
        ("ML Engineer", "2-4 years of hands-on ML experience.", None),
        ("Entry SWE", "0-2 years of industry experience.", None),
        ("Staff SWE", "7+ years of distributed systems experience and 2+ years with SQL.", None),
        ("SWE", "3+ years of experience with Python.", None),
        ("SWE", "The CEO brings 18+ years of payments experience.", None),
        ("SWE", "Examplecorp offers 25+ years of industry experience to clients.", None),
        ("SWE", "Freshers welcome. Mentors provide 12+ years of domain experience.", None),
        ("SWE", "You will learn from engineers who each bring 10+ years of experience.", None),
        ("SWE", "Your manager brings 15+ years of experience.", None),
        ("SWE", "Our team requires 5+ years of experience.", None),
        ("SWE", "Does not require 5+ years of experience.", None),
        ("SWE", "Our founders have 20+ years of experience in fintech. Freshers welcome.", None),
        ("SWE", "Join a team with 15+ years of combined experience.", None),
        ("SWE", "With 12 years of industry experience, Acme Labs leads.", None),
        ("SWE", "With 12+ years of industry experience, Acme Labs leads.", None),
        ("SWE", "Founded 10 years ago with 4-year vesting and 4 year degree.", None),
        ("SWE", "Great benefits and collaborative culture.", None),
    ],
)
def test_extract_min_years(title: str, description: str, expected: int | None) -> None:
    assert extract_min_years(title, description) == expected


@pytest.mark.parametrize(
    ("title", "location_raw", "description", "expected"),
    [
        ("SWE", "Remote (US only)", "", "remote"),
        ("SWE", "Hybrid - Bengaluru, India", "", "hybrid"),
        ("SWE (On-site)", "Bengaluru, India", "", "onsite"),
        ("SWE", "Not remote - London, UK", "", "onsite"),
        ("SWE", "Bengaluru, India", "Hybrid work model (3 days in office).", None),
        ("SWE", "London, UK", "This is not a remote role.", None),
        ("SWE", "Bengaluru, India", "Office role in Bengaluru. Perk: work from anywhere for 4 weeks a year.", None),
        ("SWE", "New York, NY", "Onsite in New York. We do not offer work from anywhere.", None),
        ("SWE", None, "Remote, open to candidates in India", None),
        ("SWE", None, "not open to candidates in India", None),
        ("SWE", None, "Perk: work from anywhere for 4 weeks a year", None),
        ("SWE", "Bengaluru, India", "We have an on-site gym and cafeteria.", None),
        ("SWE", "Remote-friendly", "Collaborate with remote teams.", None),
        ("SWE", None, "Join our growing engineering team.", None),
    ],
)
def test_extract_remote_type(title: str, location_raw: str | None, description: str, expected: str | None) -> None:
    assert extract_remote_type(title, location_raw, description) == expected


@pytest.mark.parametrize(
    ("title", "location_raw", "description", "exp_countries", "exp_cities", "exp_eligible"),
    [
        ("Backend Engineer", "Remote (US only)", "", ["US"], None, ["US"]),
        ("Backend Engineer", "Remote - India", "", ["IN"], None, ["IN"]),
        ("Backend Engineer", "Remote, EMEA", "", None, None, list(EMEA_COUNTRIES)),
        ("Backend Engineer", "Remote (Anywhere)", "", None, None, ["*"]),
        ("Backend Engineer", "Remote", "We are a remote-friendly company with flexible hours.", None, None, None),
        ("Backend Engineer", "Flexible location", "Distributed team collaborating globally.", None, None, None),
        ("Backend Engineer", "Bangalore, India; Hyderabad, India", "", ["IN"], ["Bengaluru", "Hyderabad"], None),
        ("Backend Engineer", "San Francisco, CA", "", ["US"], ["San Francisco"], None),
        ("Backend Engineer", "Albuquerque, New Mexico", "", ["US"], None, None),
        ("Backend Engineer", "Boston, New England", "", ["US"], ["Boston"], None),
        ("Backend Engineer", "Belfast, Northern Ireland", "", ["GB"], None, None),
        ("Backend Engineer", None, "Build services at our office.", None, None, None),
        # The description never sets countries, cities, or eligible_countries.
        ("Backend Engineer", None, "Remote, open to candidates in India", None, None, None),
        ("Backend Engineer", None, "not open to candidates in India", None, None, None),
        ("Backend Engineer", None, "Perk: work from anywhere for 4 weeks a year", None, None, None),
        (
            "Backend Engineer",
            "London, UK",
            "Open to candidates in Germany and France.",
            ["GB"],
            ["London"],
            None,
        ),
        (
            "Backend Engineer",
            "Remote",
            "This remote role is not open to candidates in India.",
            None,
            None,
            None,
        ),
        (
            "Backend Engineer",
            "Remote",
            "Unfortunately this role is not open to candidates from Germany or France.",
            None,
            None,
            None,
        ),
        (
            "Backend Engineer",
            "Remote",
            "Candidates who are not authorized to work in India are welcome.",
            None,
            None,
            None,
        ),
        (
            "Backend Engineer",
            "New York, NY",
            "Onsite in New York. We do not offer work from anywhere.",
            ["US"],
            ["New York"],
            None,
        ),
        (
            "Backend Engineer",
            "Bengaluru, India",
            "Office role in Bengaluru. Perk: work from anywhere for 4 weeks a year.",
            ["IN"],
            ["Bengaluru"],
            None,
        ),
        ("SWE", "Remote, anywhere in the US", "", ["US"], None, ["US"]),
        ("SWE", "Remote, anywhere in the world", "", None, None, ["*"]),
        # The remote segment of a title is read together with the segments after it (including segment 0).
        ("Backend Engineer - Remote - India", None, "", ["IN"], None, ["IN"]),
        ("Senior Engineer - Platform - Remote - EMEA", None, "", None, None, list(EMEA_COUNTRIES)),
        ("Remote, EMEA - Backend Engineer", None, "", None, None, list(EMEA_COUNTRIES)),
        ("Remote (US only) - Backend Engineer", None, "", ["US"], None, ["US"]),
        ("Remote Backend Engineer - India", None, "", ["IN"], None, ["IN"]),
        ("Remote, EMEA", None, "", None, None, list(EMEA_COUNTRIES)),
        # Exclusions and negated scopes in location/title stay unknown.
        ("Backend Engineer", "Remote (outside the US)", "", None, None, None),
        ("Backend Engineer", "Remote - excluding India", "", None, None, None),
        ("Backend Engineer", "Remote (except Germany)", "", None, None, None),
        ("Backend Engineer", "Remote, not US", "", None, None, None),
        ("Backend Engineer", "Remote (EMEA, excluding Germany)", "", None, None, None),
        ("Backend Engineer", "Remote (Global, excluding India)", "", None, None, None),
        ("Backend Engineer", "Remote, no US", "", None, None, None),
        ("Backend Engineer", "Remote - anywhere but India", "", None, None, None),
        ("Backend Engineer", "Remote - all countries but the US", "", None, None, None),
        ("Backend Engineer", "Remote (ex-US)", "", None, None, None),
        ("Backend Engineer", "Remote - minus Germany", "", None, None, None),
        ("Backend Engineer", "Remote (non-US)", "", None, None, None),
        ("Backend Engineer", "Remote (US time zones)", "", ["US"], None, None),
        # Shared US/foreign city names resolve to US when paired with a US state code.
        ("Backend Engineer", "Cambridge, MA", "", ["US"], ["Cambridge"], None),
        ("Backend Engineer", "Dublin, CA", "", ["US"], ["Dublin"], None),
        ("Backend Engineer", "Paris, TX", "", ["US"], ["Paris"], None),
        ("Backend Engineer", "Melbourne, FL", "", ["US"], ["Melbourne"], None),
        ("Backend Engineer", "Manchester, NH", "", ["US"], ["Manchester"], None),
        ("Backend Engineer", "Vancouver, WA", "", ["US"], ["Vancouver"], None),
        ("Backend Engineer", "Remote - Cambridge, MA", "", ["US"], ["Cambridge"], ["US"]),
        ("Backend Engineer", "Cambridge, UK", "", ["GB"], ["Cambridge"], None),
        # Non-US cities or workplace labels followed by ", IN" / ", DE" are not US states.
        ("Backend Engineer", "Remote, IN", "", None, None, None),
        ("Backend Engineer", "Remote, DE", "", None, None, None),
        ("Backend Engineer", "Bengaluru, IN", "", ["IN"], ["Bengaluru"], None),
        ("Backend Engineer", "Berlin, DE", "", ["DE"], ["Berlin"], None),
    ],
)
def test_extract_locations_and_eligibility(
    title: str,
    location_raw: str | None,
    description: str,
    exp_countries: list[str] | None,
    exp_cities: list[str] | None,
    exp_eligible: list[str] | None,
) -> None:
    countries, cities, eligible = extract_locations(title, location_raw, description)
    assert countries == exp_countries
    assert cities == exp_cities
    assert eligible == exp_eligible


@pytest.mark.parametrize(
    ("pay", "description", "exp_min", "exp_max", "exp_currency", "exp_period", "exp_text"),
    [
        (None, "Compensation: ₹12-18 LPA plus equity.", 1_200_000, 1_800_000, "INR", "year", "₹12-18 LPA"),
        ("₹12-18 LPA", "", 1_200_000, 1_800_000, "INR", "year", "₹12-18 LPA"),
        (
            None,
            "Salary range is $120k–$150k/yr depending on level.",
            10_200_000,
            12_750_000,
            "USD",
            "year",
            "$120k–$150k/yr",
        ),
        ("$120k–$150k/yr", "", 10_200_000, 12_750_000, "USD", "year", "$120k–$150k/yr"),
        (None, "Contract rate: €45/hour.", 8_611_200, 8_611_200, "EUR", "hour", "€45/hour"),
        ("€45/hour", "", 8_611_200, 8_611_200, "EUR", "hour", "€45/hour"),
        (
            None,
            "Annual CTC: 18,00,000 INR per annum.",
            1_800_000,
            1_800_000,
            "INR",
            "year",
            "18,00,000 INR per annum",
        ),
        ("18,00,000 INR per annum", "", 1_800_000, 1_800_000, "INR", "year", "18,00,000 INR per annum"),
        ("Salary: ₹18 lakhs", "", 1_800_000, 1_800_000, "INR", "year", "₹18 lakhs"),
        (None, "CTC is ₹1.2 crore.", 12_000_000, 12_000_000, "INR", "year", "₹1.2 crore"),
        (None, "Internship stipend: ₹25,000/month.", 300_000, 300_000, "INR", "month", "₹25,000/month"),
        ("USD 120000 - 150000 (Year)", "", 10_200_000, 12_750_000, "USD", "year", "USD 120000 - 150000 (Year)"),
        ("USD up to 150000 (Year)", "", None, 12_750_000, "USD", "year", "USD up to 150000 (Year)"),
        # Ashby & Lever adapter interval formats ("1 MONTH", "1 HOUR", "per-week-salary", etc.).
        (
            "INR 150000 - 250000 (1 MONTH)",
            "",
            1_800_000,
            3_000_000,
            "INR",
            "month",
            "INR 150000 - 250000 (1 MONTH)",
        ),
        ("USD 45 - 60 (1 HOUR)", "", 7_956_000, 10_608_000, "USD", "hour", "USD 45 - 60 (1 HOUR)"),
        (
            "USD 12000 - 15000 (per-week-salary)",
            "",
            53_040_000,
            66_300_000,
            "USD",
            "week",
            "USD 12000 - 15000 (per-week-salary)",
        ),
        ("USD 500 - 600 (1 DAY)", "", 11_050_000, 13_260_000, "USD", "day", "USD 500 - 600 (1 DAY)"),
        ("USD 120000 - 150000 (1 YEAR)", "", 10_200_000, 12_750_000, "USD", "year", "USD 120000 - 150000 (1 YEAR)"),
        # Present but unrecognized intervals stay unknown instead of falling back to annual.
        ("USD 12000 - 15000 (1 QUARTER)", "", None, None, None, None, "USD 12000 - 15000 (1 QUARTER)"),
        ("USD 12000 - 15000 (2 WEEKS)", "", None, None, None, None, "USD 12000 - 15000 (2 WEEKS)"),
        (None, "Salary: $12,000 biweekly", None, None, None, None, None),
        (None, "Salary: $15,000/quarter", None, None, None, None, None),
        # Whitespace-only pay falls back to description.
        ("   ", "Salary: $120k/yr", 10_200_000, 10_200_000, "USD", "year", "$120k/yr"),
        # Explicit currency code after $ overrides bare "$" -> USD assumption.
        (
            None,
            "Compensation: $120,000 - $150,000 CAD per year",
            7_440_000,
            9_300_000,
            "CAD",
            "year",
            "$120,000 - $150,000 CAD per year",
        ),
        (None, "Compensation: $180,000 AUD per year", 9_900_000, 9_900_000, "AUD", "year", "$180,000 AUD per year"),
        (None, "Pay: $90k-$110k/yr SGD", None, None, "SGD", "year", "$90k-$110k/yr SGD"),
        (None, "Salary: $120k/yr CAD", 7_440_000, 7_440_000, "CAD", "year", "$120k/yr CAD"),
        # A currency code written apart from "$", or in parentheses, is not read as USD.
        (None, "Salary: CAD $120k - $150k/yr", 7_440_000, 9_300_000, "CAD", "year", "CAD $120k - $150k/yr"),
        (None, "Salary: AUD $90,000/yr", 4_950_000, 4_950_000, "AUD", "year", "AUD $90,000/yr"),
        (None, "Salary: SGD $120,000/yr", None, None, "SGD", "year", "SGD $120,000/yr"),
        (
            None,
            "Salary: $90,000 - $120,000/yr (CAD)",
            5_580_000,
            7_440_000,
            "CAD",
            "year",
            "$90,000 - $120,000/yr (CAD)",
        ),
        ("$120,000 CAD per year", "", 7_440_000, 7_440_000, "CAD", "year", "$120,000 CAD per year"),
        (None, "Salary: $120,000 CAD per year", 7_440_000, 7_440_000, "CAD", "year", "$120,000 CAD per year"),
        (None, "Salary: $120k (USD) per year", 10_200_000, 10_200_000, "USD", "year", "$120k (USD) per year"),
        (None, "Salary: USD $120k/yr", 10_200_000, 10_200_000, "USD", "year", "USD $120k/yr"),
        (None, "Salary: NZ$100k/yr", None, None, "NZD", "year", "NZ$100k/yr"),
        (None, "Salary: USD $120k - CAD $150k/yr", None, None, None, None, None),
        (None, "Salary: $120k/yr (CAD)", 7_440_000, 7_440_000, "CAD", "year", "$120k/yr (CAD)"),
        (None, "Salary: $120k/yr CAD", 7_440_000, 7_440_000, "CAD", "year", "$120k/yr CAD"),
        (
            None,
            "Salary: $120k - $150k a year (AUD)",
            6_600_000,
            8_250_000,
            "AUD",
            "year",
            "$120k - $150k a year (AUD)",
        ),
        (None, "Salary: $120k/yr. CAD tools used.", 10_200_000, 10_200_000, "USD", "year", "$120k/yr"),
        # Multi-period intervals written in words stay unknown, never annual.
        (None, "Salary: $12,000 per two weeks", None, None, None, None, None),
        (None, "Salary: $12,000 every two weeks", None, None, None, None, None),
        (None, "Salary: $12,000 every other week", None, None, None, None, None),
        (None, "Salary: $12,000 twice a month", None, None, None, None, None),
        (None, "Salary: $12,000 every 2nd week", None, None, None, None, None),
        (None, "Salary: $12,000 per two-week period", None, None, None, None, None),
        (None, "Salary: $12,000 per pay period", None, None, None, None, None),
        ("USD 12000 every two weeks", "", None, None, None, None, "USD 12000 every two weeks"),
        # Hostile non-finite or implausible numbers give unknown bounds without crashing.
        (None, "Salary: $" + "9" * 400 + " per year", None, None, None, None, None),
        (None, "Salary: $99999999999999999999 per year", None, None, None, None, None),
        (None, "Salary: $0 per year", None, None, None, None, None),
        (None, "Salary: $1 per year", None, None, None, None, None),
        # No period or no salary cue in description gives unknown (no big-number annual fallback).
        (None, "Compensation: $140,000", None, None, None, None, None),
        (None, "Salary: $120k CAD", None, None, None, None, None),
        (None, "Pay: $90k-$110k SGD", None, None, None, None, None),
        (None, "We offer $120k–$150k/yr.", None, None, None, None, None),
        (None, "Salary is competitive. We charge clients $99/month.", None, None, None, None, None),
        # Non-pay monetary amounts (even with explicit period) stay unknown.
        (None, "You will manage an ad spend of $20,000 per month.", None, None, None, None, None),
        (None, "We process $5,000 per day in refunds.", None, None, None, None, None),
        (None, "We charge clients $99/month.", None, None, None, None, None),
        (None, "Lunch is covered up to $15 per day.", None, None, None, None, None),
        (None, "Perks: gym worth $50/month. Salary: ₹30 LPA.", 3_000_000, 3_000_000, "INR", "year", "₹30 LPA"),
        (
            None,
            "Perks: gym membership worth $50/month. Salary: ₹30 LPA.",
            3_000_000,
            3_000_000,
            "INR",
            "year",
            "₹30 LPA",
        ),
        (None, "We process $50M in payments for small shops.", None, None, None, None, None),
        (None, "We are backed by a $25M seed round.", None, None, None, None, None),
        (None, "We offer a $15,000 signing bonus.", None, None, None, None, None),
        (None, "Relocation package of $10,000.", None, None, None, None, None),
        (None, "You will own a $500k cloud budget.", None, None, None, None, None),
        (None, "Compensation includes a $500/month housing stipend.", None, None, None, None, None),
        (None, "Compensation includes a $200/month internet stipend.", None, None, None, None, None),
        (None, "We pay $100/month towards your phone bill.", None, None, None, None, None),
        (None, "We pay up to $2,000 per month for childcare.", None, None, None, None, None),
        (None, "You will help firms save $50,000 per year on salary costs.", None, None, None, None, None),
        (None, "We process salary transfers worth ₹80 crore for small firms.", None, None, None, None, None),
        (None, "Build payroll tools handling $10M/month in salary payouts.", None, None, None, None, None),
        (
            None,
            "Compensation includes a $500/month housing stipend. Base salary is ₹30 LPA.",
            3_000_000,
            3_000_000,
            "INR",
            "year",
            "₹30 LPA",
        ),
        (None, "Salary: ₹1.5 lakh in hand per month.", 1_800_000, 1_800_000, "INR", "month", "₹1.5 lakh"),
        (None, "Stipend: ₹1.5 lakh for a 3 month internship.", None, None, None, None, None),
        (None, "Stipend: ₹1.5 lakh for 6 months.", None, None, None, None, None),
        (
            None,
            "Salary is $120k/yr. We also give a $15,000 signing bonus.",
            10_200_000,
            10_200_000,
            "USD",
            "year",
            "$120k/yr",
        ),
        # Null FX rate (SGD is null in _test_fx) keeps original text and returns unknown bounds.
        (None, "Pay: SGD 120,000/yr", None, None, "SGD", "year", "SGD 120,000/yr"),
        # Nearby non-salary clauses do not drop real salaries.
        (
            None,
            "Salary: $120k–$150k/yr, plus 401(k) and health benefits",
            10_200_000,
            12_750_000,
            "USD",
            "year",
            "$120k–$150k/yr",
        ),
        (
            None,
            "Series C startup. Salary: $120k–$150k/yr",
            10_200_000,
            12_750_000,
            "USD",
            "year",
            "$120k–$150k/yr",
        ),
        (
            None,
            "We offer a salary of $120k–$150k/yr plus $2k/yr learning allowance.",
            10_200_000,
            12_750_000,
            "USD",
            "year",
            "$120k–$150k/yr",
        ),
        (
            None,
            "Salary: $120k–$150k/yr at a Series C startup.",
            10_200_000,
            12_750_000,
            "USD",
            "year",
            "$120k–$150k/yr",
        ),
        # '+' before bonus/another monetary amount is not treated as open-ended; attached '+' is.
        (None, "Base: ₹20 LPA + ₹2 LPA bonus", 2_000_000, 2_000_000, "INR", "year", "₹20 LPA"),
        (None, "Compensation: ₹20+ LPA", 2_000_000, None, "INR", "year", "₹20+ LPA"),
        (None, "Compensation: $120k+/yr", 10_200_000, None, "USD", "year", "$120k+/yr"),
        # Dotted scale and period tokens are read whole, at the end of text or before a space.
        (None, "Salary: ₹50,000 p.m.", 600_000, 600_000, "INR", "month", "₹50,000 p.m."),
        (None, "CTC ₹12-18 l.p.a.", 1_200_000, 1_800_000, "INR", "year", "₹12-18 l.p.a."),
        (None, "CTC ₹15,00,000 p.a. fixed", 1_500_000, 1_500_000, "INR", "year", "₹15,00,000 p.a."),
        (None, "Pay: £500 p.w.", 2_808_000, 2_808_000, "GBP", "week", "£500 p.w."),
        # Bounded ranges starting with "from"/"starting at" keep max_inr; open-ended forms keep max_inr=None.
        (
            None,
            "Salary ranges from $120k to $150k/yr.",
            10_200_000,
            12_750_000,
            "USD",
            "year",
            "from $120k to $150k/yr",
        ),
        (
            None,
            "Compensation from ₹12 to ₹18 LPA.",
            1_200_000,
            1_800_000,
            "INR",
            "year",
            "from ₹12 to ₹18 LPA",
        ),
        (
            None,
            "Pay starting at €45 to €60/hour.",
            8_611_200,
            11_481_600,
            "EUR",
            "hour",
            "starting at €45 to €60/hour",
        ),
        (None, "Salary starting at $120k/yr.", 10_200_000, None, "USD", "year", "starting at $120k/yr"),
        (None, "Compensation from ₹12 LPA.", 1_200_000, None, "INR", "year", "from ₹12 LPA"),
        # Non-salary amounts and missing numbers stay unknown.
        (None, "We raised $100M Series C funding and serve 50k users.", None, None, None, None, None),
        (None, "Home office allowance: $500/month plus $1,000 equipment budget.", None, None, None, None, None),
        (None, "401(k) match up to $5,000/yr.", None, None, None, None, None),
        (None, "Competitive salary and benefits.", None, None, None, None, None),
    ],
)
def test_extract_salary_table(
    pay: str | None,
    description: str,
    exp_min: int | None,
    exp_max: int | None,
    exp_currency: str | None,
    exp_period: str | None,
    exp_text: str | None,
) -> None:
    salary = extract_salary(pay, "Engineer", description, fx=_test_fx())
    assert salary.min_inr == exp_min
    assert salary.max_inr == exp_max
    assert salary.currency == exp_currency
    assert salary.period == exp_period
    assert salary.original_text == exp_text


def test_extract_salary_with_default_null_fx_returns_unknown_inr_but_keeps_text() -> None:
    # Default config/fx.yaml has USD: null; INR: 1.
    usd_salary = extract_salary(None, "Engineer", "Pay: $120k–$150k/yr")
    assert usd_salary.min_inr is None
    assert usd_salary.max_inr is None
    assert usd_salary.currency == "USD"
    assert usd_salary.original_text == "$120k–$150k/yr"

    inr_salary = extract_salary(None, "Engineer", "Pay: ₹12-18 LPA")
    assert inr_salary.min_inr == 1_200_000
    assert inr_salary.max_inr == 1_800_000
    assert inr_salary.original_text == "₹12-18 LPA"

    for text, exp_curr in (
        ("Salary: $120,000 - $150,000 CAD per year", "CAD"),
        ("Compensation: $180,000 AUD per year", "AUD"),
        ("Pay: $90k-$110k/yr SGD", "SGD"),
        ("Salary: $120k/yr CAD", "CAD"),
    ):
        extracted = extract_salary(None, "Engineer", text)
        assert extracted.min_inr is None
        assert extracted.max_inr is None
        assert extracted.currency == exp_curr
        assert extracted.original_text is not None


def test_perks_before_salary_with_default_null_fx_keeps_stated_salary() -> None:
    extracted = extract_salary(None, "Engineer", "Perks: gym membership worth $50/month. Salary: ₹30 LPA.")
    assert extracted.min_inr == 3_000_000
    assert extracted.max_inr == 3_000_000
    assert extracted.currency == "INR"
    assert extracted.original_text == "₹30 LPA"


@pytest.mark.parametrize(
    ("description", "expected"),
    [
        ("We offer visa sponsorship for qualified candidates.", "yes"),
        ("Visa sponsorship: Yes", "yes"),
        ("We are unable to offer visa sponsorship for this role.", "no"),
        ("No visa sponsorship available; must work without sponsorship.", "no"),
        ("We do not currently offer visa sponsorship.", "no"),
        ("We are not currently able to offer visa sponsorship.", "no"),
        ("Unfortunately we cannot at this time provide visa sponsorship.", "no"),
        ("This company never offers visa sponsorship.", "no"),
        ("Do we offer visa sponsorship? No.", None),
        ("We regretfully decline to offer visa sponsorship.", None),
        ("We offer visa sponsorship for US roles. We do not offer visa sponsorship for Canada roles.", None),
        ("We offer visa sponsorship for senior roles, though we cannot offer sponsorship for this role.", "no"),
        ("We sponsor work visas, except for contract roles.", None),
        ("We do not sponsor events or meetups.", None),
        ("Examplecorp does not sponsor political campaigns.", None),
        ("We accept no sponsorship from vendors.", None),
        ("Candidates with or without visa sponsorship needs are welcome to apply.", None),
        ("No visa sponsorship is required for this role.", None),
        ("Whether we sponsor visas depends on the role.", None),
        ("If visa sponsorship is available, we will tell you during the process.", None),
        ("Visa sponsorship may be available for select roles.", None),
        ("H-1B sponsorship is not available.", "no"),
        ("Competitive pay and health insurance.", None),
    ],
)
def test_extract_visa_sponsorship(description: str, expected: str | None) -> None:
    assert extract_visa_sponsorship(description) == expected


def test_extract_rules_end_to_end_from_raw_posting() -> None:
    raw = RawPosting(
        external_id="syn-1",
        url="https://example.invalid/jobs/1",
        title="SYNTHETIC Sr. Backend Engineer (Remote, US only)",
        company="Examplecorp",
        location="Remote (US only)",
        description=(
            "Requires 4+ years of backend experience with Go, Python, and Kubernetes. "
            "Pay: $120k–$150k/yr. We are unable to sponsor visas."
        ),
        remote_type="remote",
    )
    fields = extract_rules_from_posting(raw, fx=_test_fx())
    assert fields.title_norm == "synthetic senior backend engineer"
    assert fields.role_family == "backend"
    assert fields.seniority == "senior"
    assert fields.min_years == 4
    assert fields.remote_type == "remote"
    assert fields.countries == ["US"]
    assert fields.cities is None
    assert fields.eligible_countries == ["US"]
    assert fields.salary_min_inr == 10_200_000
    assert fields.salary_max_inr == 12_750_000
    assert fields.salary_text == "$120k–$150k/yr"
    assert fields.visa_sponsorship == "no"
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


@pytest.mark.parametrize(
    "description",
    [
        "Remote, open to candidates in India.",
        "This role is not open to candidates in India.",
        "Perk: work from anywhere for 4 weeks a year.",
    ],
)
def test_description_never_sets_location_or_remote_fields(description: str) -> None:
    fields = extract_rules(title="Backend Engineer", location_raw=None, description=description, fx=_test_fx())
    assert fields.remote_type is None
    assert fields.countries is None
    assert fields.cities is None
    assert fields.eligible_countries is None


@pytest.mark.parametrize(
    "adversarial_text",
    [
        "1," + ("11," * 60_000),
        "$1," + ("11," * 30_000),
        "from " * 20_000,
        "x" + (" " * 40_000) + "y",
        "$ " * 20_000,
        "visa sponsorship is available not. " * 10_000,
    ],
)
def test_extract_rules_linear_time_on_adversarial_inputs(adversarial_text: str) -> None:
    salary_started = time.perf_counter()
    salary = extract_salary(None, "x", adversarial_text, fx=_test_fx())
    salary_elapsed = time.perf_counter() - salary_started
    assert salary_elapsed < 0.2
    assert salary.min_inr is None
    assert salary.max_inr is None

    visa_started = time.perf_counter()
    visa = extract_visa_sponsorship(adversarial_text)
    visa_elapsed = time.perf_counter() - visa_started
    assert visa_elapsed < 0.2
    assert visa is None

    started = time.perf_counter()
    fields = extract_rules(title="x", description=adversarial_text, fx=_test_fx())
    elapsed = time.perf_counter() - started
    assert elapsed < 2.0
    assert fields.salary_min_inr is None
    assert fields.salary_max_inr is None
    assert fields.visa_sponsorship is None


def test_normalize_and_extract_linear_time_on_u2028_runs() -> None:
    raw = RawPosting(
        external_id="syn-u2028",
        url="https://example.invalid/jobs/u2028",
        title="SYNTHETIC Engineer",
        company="Acme Labs",
        description="x" + ("\u2028" * 15_000) + "y",
    )
    started = time.perf_counter()
    normalized = normalize_posting(raw)
    fields = extract_rules_from_posting(normalized, fx=_test_fx())
    elapsed = time.perf_counter() - started
    assert elapsed < 0.5
    assert fields.salary_min_inr is None
    assert fields.salary_max_inr is None
