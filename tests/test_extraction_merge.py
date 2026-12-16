"""Tests for field precedence merging and posting_extractions Postgres persistence."""

from __future__ import annotations

import json

import httpx
import pytest
import respx
from psycopg import Connection
from psycopg.rows import TupleRow
from psycopg_pool import ConnectionPool

from jobmatch.config import FxConfig, IngestConfig, LlmFieldsEnabled, load_limits
from jobmatch.db import get_query, load_queries
from jobmatch.extraction.merge import (
    RULES_EXTRACTOR_NAME,
    extract_and_persist_posting,
    merge_fields,
    save_posting_extraction,
    source_fields_from_posting,
)
from jobmatch.ingest.adapters import AshbyAdapter, BoardConfig, LeverAdapter
from jobmatch.ingest.http import PoliteHttpClient
from jobmatch.ingest.normalize import normalize_posting
from jobmatch.ingest.runs import ensure_source
from jobmatch.ingest.upsert import upsert_posting
from jobmatch.models.extraction import ExtractedFields
from jobmatch.models.posting import RawPosting


def _test_fx() -> FxConfig:
    return FxConfig(
        as_of="2026-12-16",
        source="synthetic",
        inr_per={"INR": 1.0, "USD": 85.0, "EUR": None},
        periods={"hour": 2080.0, "day": 260.0, "week": 52.0, "month": 12.0, "year": 1.0},
    )


def test_extraction_sql_queries_loadable() -> None:
    queries = load_queries("extraction.sql")
    assert set(queries.keys()) == {
        "upsert_posting_extraction",
        "get_posting_extraction",
        "update_posting_filter_columns",
    }
    for name in queries:
        assert get_query(name, "extraction.sql") == queries[name]


def test_precedence_source_beats_llm_and_rules_and_llm_respects_feature_flags() -> None:
    source = ExtractedFields(
        remote_type="hybrid",
        salary_min_inr=5_000_000,
        salary_max_inr=7_000_000,
        salary_text="INR 50-70 LPA (source)",
        salary_currency="INR",
        salary_period="year",
    )
    llm = ExtractedFields(
        title_norm="llm title",
        role_family="ml_ai",
        seniority="staff_plus",
        min_years=6,
        remote_type="remote",
        countries=["GB"],
        cities=["London"],
        eligible_countries=["GB"],
        salary_min_inr=8_000_000,
        salary_max_inr=9_000_000,
        salary_text="£80k-£90k",
        salary_currency="GBP",
        salary_period="year",
        visa_sponsorship="yes",
        skills=["pytorch", "rust"],
    )
    rules = ExtractedFields(
        title_norm="rules title",
        role_family="backend",
        seniority="senior",
        min_years=4,
        remote_type="onsite",
        countries=["IN"],
        cities=["Bengaluru"],
        eligible_countries=["IN"],
        salary_min_inr=1_200_000,
        salary_max_inr=1_800_000,
        salary_text="₹12-18 LPA",
        salary_currency="INR",
        salary_period="year",
        visa_sponsorship="no",
        skills=["python", "sql"],
    )

    # 1. With all LLM flags disabled (default from config/limits.yaml):
    #    source wins for remote_type and salary; rules wins for everything else.
    default_flags = load_limits().extraction.llm_fields_enabled
    merged_default = merge_fields(
        source=source,
        llm=llm,
        rules=rules,
        llm_fields_enabled=default_flags,
    )
    assert merged_default.fields.remote_type == "hybrid"
    assert merged_default.fields.salary_min_inr == 5_000_000
    assert merged_default.fields.salary_max_inr == 7_000_000
    assert merged_default.fields.salary_text == "INR 50-70 LPA (source)"
    assert merged_default.fields.role_family == "backend"
    assert merged_default.fields.seniority == "senior"
    assert merged_default.fields.min_years == 4
    assert merged_default.fields.countries == ["IN"]
    assert merged_default.fields.cities == ["Bengaluru"]
    assert merged_default.fields.eligible_countries == ["IN"]
    assert merged_default.fields.visa_sponsorship == "no"
    assert merged_default.fields.skills == ["python", "sql"]
    assert merged_default.provenance["remote_type"] == "source"
    assert merged_default.provenance["salary"] == "source"
    assert merged_default.provenance["role_family"] == "rules"

    # 2. Switch on specific LLM fields (role_family, skills, remote_type, salary):
    #    source STILL beats enabled LLM on remote_type and salary;
    #    enabled LLM beats rules on role_family and skills;
    #    disabled LLM fields stay on rules.
    partial_flags = LlmFieldsEnabled(
        role_family=True,
        skills=True,
        remote_type=True,
        salary=True,
    )
    merged_partial = merge_fields(
        source=source,
        llm=llm,
        rules=rules,
        llm_fields_enabled=partial_flags,
    )
    assert merged_partial.fields.remote_type == "hybrid"
    assert merged_partial.fields.salary_min_inr == 5_000_000
    assert merged_partial.fields.role_family == "ml_ai"
    assert merged_partial.fields.skills == ["pytorch", "rust"]
    assert merged_partial.fields.seniority == "senior"
    assert merged_partial.fields.visa_sponsorship == "no"
    assert merged_partial.provenance["remote_type"] == "source"
    assert merged_partial.provenance["salary"] == "source"
    assert merged_partial.provenance["role_family"] == "llm"
    assert merged_partial.provenance["skills"] == "llm"
    assert merged_partial.provenance["seniority"] == "rules"

    # 3. Without source salary/remote_type, enabled LLM takes over for salary and remote_type.
    merged_no_source = merge_fields(
        source=None,
        llm=llm,
        rules=rules,
        llm_fields_enabled=partial_flags,
    )
    assert merged_no_source.fields.remote_type == "remote"
    assert merged_no_source.fields.salary_min_inr == 8_000_000
    assert merged_no_source.fields.salary_text == "£80k-£90k"
    assert merged_no_source.provenance["remote_type"] == "llm"
    assert merged_no_source.provenance["salary"] == "llm"


@pytest.mark.parametrize(
    "field_name",
    [
        "title_norm",
        "role_family",
        "seniority",
        "min_years",
        "remote_type",
        "countries",
        "cities",
        "eligible_countries",
        "salary",
        "visa_sponsorship",
        "skills",
    ],
)
def test_precedence_table_per_field_enablement(field_name: str) -> None:
    source = ExtractedFields()
    llm = ExtractedFields(
        title_norm="llm title",
        role_family="ml_ai",
        seniority="staff_plus",
        min_years=9,
        remote_type="remote",
        countries=["DE"],
        cities=["Berlin"],
        eligible_countries=["DE"],
        salary_min_inr=9_000_000,
        salary_max_inr=10_000_000,
        salary_text="EUR 90k-100k",
        visa_sponsorship="yes",
        skills=["rust"],
    )
    rules = ExtractedFields(
        title_norm="rules title",
        role_family="backend",
        seniority="mid",
        min_years=3,
        remote_type="onsite",
        countries=["IN"],
        cities=["Pune"],
        eligible_countries=["IN"],
        salary_min_inr=1_200_000,
        salary_max_inr=1_500_000,
        salary_text="₹12-15 LPA",
        visa_sponsorship="no",
        skills=["python"],
    )

    flags = LlmFieldsEnabled(**{field_name: True})
    merged = merge_fields(source=source, llm=llm, rules=rules, llm_fields_enabled=flags)
    assert merged.provenance[field_name] == "llm"
    for other_field, origin in merged.provenance.items():
        if other_field != field_name:
            assert origin == "rules"


def _fast_ingest_config() -> IngestConfig:
    return load_limits().ingest.model_copy(update={"seconds_between_requests": 0.0})


def _fetch_ashby_postings(jobs: list[dict[str, object]]) -> list[RawPosting]:
    board = BoardConfig(kind="ashby", slug="acmelabs", name="Acme Labs")
    payload = {"apiVersion": "1", "jobs": jobs}
    with respx.mock(assert_all_called=True) as mock:
        mock.get("https://api.ashbyhq.com/posting-api/job-board/acmelabs?includeCompensation=true").mock(
            return_value=httpx.Response(200, json=payload)
        )
        with PoliteHttpClient(_fast_ingest_config()) as client:
            return AshbyAdapter().fetch_board(board, client)


def _fetch_lever_postings(jobs: list[dict[str, object]]) -> list[RawPosting]:
    board = BoardConfig(kind="lever", slug="acmelabs", name="Acme Labs")
    with respx.mock(assert_all_called=True) as mock:
        mock.get("https://api.lever.co/v0/postings/acmelabs").mock(return_value=httpx.Response(200, json=jobs))
        with PoliteHttpClient(_fast_ingest_config()) as client:
            return LeverAdapter().fetch_board(board, client)


def test_source_fields_from_posting_extracts_structured_pay_and_remote_type_from_adapters() -> None:
    ashby_postings = _fetch_ashby_postings(
        [
            {
                "id": "ash-1",
                "title": "SYNTHETIC Staff Backend Engineer",
                "location": "Remote",
                "isListed": True,
                "workplaceType": "Hybrid",
                "jobUrl": "https://jobs.ashbyhq.com/acmelabs/ash-1",
                "descriptionPlain": "SYNTHETIC Use Python.",
                "compensation": {
                    "compensationTiers": [
                        {
                            "id": "t1",
                            "components": [
                                {
                                    "compensationType": "Salary",
                                    "interval": "1 YEAR",
                                    "currencyCode": "USD",
                                    "minValue": 120000,
                                    "maxValue": 150000,
                                }
                            ],
                        }
                    ]
                },
            },
            {
                "id": "ash-month",
                "title": "SYNTHETIC Backend Engineer",
                "location": "Bengaluru",
                "isListed": True,
                "workplaceType": "OnSite",
                "jobUrl": "https://jobs.ashbyhq.com/acmelabs/ash-month",
                "descriptionPlain": "SYNTHETIC Build APIs.",
                "compensation": {
                    "compensationTiers": [
                        {
                            "id": "t2",
                            "components": [
                                {
                                    "compensationType": "Salary",
                                    "interval": "1 MONTH",
                                    "currencyCode": "INR",
                                    "minValue": 150000,
                                    "maxValue": 250000,
                                }
                            ],
                        }
                    ]
                },
            },
            {
                "id": "ash-hour",
                "title": "SYNTHETIC Contract Engineer",
                "location": "Remote",
                "isListed": True,
                "workplaceType": "Remote",
                "jobUrl": "https://jobs.ashbyhq.com/acmelabs/ash-hour",
                "descriptionPlain": "SYNTHETIC Build tools.",
                "compensation": {
                    "compensationTiers": [
                        {
                            "id": "t3",
                            "components": [
                                {
                                    "compensationType": "Salary",
                                    "interval": "1 HOUR",
                                    "currencyCode": "USD",
                                    "minValue": 45,
                                    "maxValue": 60,
                                }
                            ],
                        }
                    ]
                },
            },
            {
                "id": "ash-quarter",
                "title": "SYNTHETIC Quarterly Role",
                "location": "Remote",
                "isListed": True,
                "workplaceType": "Remote",
                "jobUrl": "https://jobs.ashbyhq.com/acmelabs/ash-quarter",
                "descriptionPlain": "SYNTHETIC Build tools.",
                "compensation": {
                    "compensationTiers": [
                        {
                            "id": "t4",
                            "components": [
                                {
                                    "compensationType": "Salary",
                                    "interval": "1 QUARTER",
                                    "currencyCode": "USD",
                                    "minValue": 12000,
                                    "maxValue": 15000,
                                }
                            ],
                        }
                    ]
                },
            },
        ]
    )
    lever_postings = _fetch_lever_postings(
        [
            {
                "id": "lev-week",
                "text": "SYNTHETIC Weekly Contractor",
                "hostedUrl": "https://jobs.lever.co/acmelabs/lev-week",
                "workplaceType": "remote",
                "descriptionPlain": "SYNTHETIC Build services.",
                "salaryRange": {
                    "currency": "USD",
                    "min": 12000,
                    "max": 15000,
                    "interval": "per-week-salary",
                },
            }
        ]
    )

    fx = _test_fx()
    src_year = source_fields_from_posting(ashby_postings[0], fx=fx)
    assert src_year.remote_type == "hybrid"
    assert src_year.salary_min_inr == 10_200_000
    assert src_year.salary_max_inr == 12_750_000
    assert src_year.salary_period == "year"
    assert src_year.salary_text == "USD 120000 - 150000 (1 YEAR)"

    src_month = source_fields_from_posting(ashby_postings[1], fx=fx)
    assert src_month.salary_min_inr == 1_800_000
    assert src_month.salary_max_inr == 3_000_000
    assert src_month.salary_period == "month"

    src_hour = source_fields_from_posting(ashby_postings[2], fx=fx)
    assert src_hour.salary_min_inr == 7_956_000
    assert src_hour.salary_max_inr == 10_608_000
    assert src_hour.salary_period == "hour"

    src_quarter = source_fields_from_posting(ashby_postings[3], fx=fx)
    assert src_quarter.salary_min_inr is None
    assert src_quarter.salary_max_inr is None
    assert src_quarter.salary_text == "USD 12000 - 15000 (1 QUARTER)"

    src_week = source_fields_from_posting(lever_postings[0], fx=fx)
    assert src_week.salary_min_inr == 53_040_000
    assert src_week.salary_max_inr == 66_300_000
    assert src_week.salary_period == "week"


def test_extract_and_persist_posting_postgres_keeps_original_salary_text(
    db_pool: ConnectionPool[Connection[TupleRow]],
) -> None:
    raw = RawPosting(
        external_id="syn-db-1",
        url="https://example.invalid/jobs/db-1",
        title="SYNTHETIC Senior Backend Engineer",
        company="Examplecorp",
        location="Remote - India",
        description=(
            "Requires 4+ years of experience with Python, C++, and PostgreSQL. Salary: €45/hour. Visa sponsorship: Yes."
        ),
        pay="€45/hour",
        remote_type="remote",
        source_kind="greenhouse",
    )
    normalized = normalize_posting(raw)
    board = BoardConfig(kind="greenhouse", slug="examplecorp", name="Examplecorp")

    with db_pool.connection() as conn, conn.transaction():
        source_id = ensure_source(conn, board)
        upsert_res = upsert_posting(conn, source_id, normalized)

        # Persist using _test_fx() where EUR is null: salary_min/max stay NULL,
        # while original salary text '€45/hour' is still saved in posting_extractions.
        merged = extract_and_persist_posting(
            conn,
            posting_id=upsert_res.posting_id,
            posting=normalized,
            fx=_test_fx(),
        )
        assert merged.fields.salary_min_inr is None
        assert merged.fields.salary_max_inr is None
        assert merged.fields.salary_text == "€45/hour"

        # Idempotent re-save of extraction record succeeds without conflict error.
        save_posting_extraction(
            conn,
            posting_id=upsert_res.posting_id,
            content_hash=normalized.content_hash,
            extractor=RULES_EXTRACTOR_NAME,
            fields=merged.fields,
        )

        ext_row = conn.execute(
            get_query("get_posting_extraction", "extraction.sql"),
            {
                "posting_id": upsert_res.posting_id,
                "extractor": RULES_EXTRACTOR_NAME,
                "content_hash": normalized.content_hash,
            },
        ).fetchone()
        assert ext_row is not None
        stored_fields = ext_row[3]
        if isinstance(stored_fields, str):
            stored_fields = json.loads(stored_fields)
        assert isinstance(stored_fields, dict)
        assert stored_fields["salary_text"] == "€45/hour"
        assert stored_fields["salary_min_inr"] is None
        assert stored_fields["eligible_countries"] == ["IN"]
        assert stored_fields["skills"] == ["c++", "postgresql", "python"]

        posting_row = conn.execute(
            """
            SELECT title_norm, role_family, seniority, min_years, remote_type,
                   countries, cities, eligible_countries, salary_min_inr, salary_max_inr,
                   visa_sponsorship, skills
            FROM postings
            WHERE id = %s
            """,
            (upsert_res.posting_id,),
        ).fetchone()
        assert posting_row == (
            "synthetic senior backend engineer",
            "backend",
            "senior",
            None,  # rules never read minimum years from the description
            "remote",
            ["IN"],
            None,
            ["IN"],
            None,
            None,
            None,  # rules never read visa sponsorship from the description
            ["c++", "postgresql", "python"],
        )


def test_extract_and_persist_ashby_monthly_and_hostile_salary_postgres(
    db_pool: ConnectionPool[Connection[TupleRow]],
) -> None:
    ashby_raw = _fetch_ashby_postings(
        [
            {
                "id": "ash-db-month",
                "title": "SYNTHETIC Senior Backend Engineer",
                "location": "Bengaluru",
                "isListed": True,
                "workplaceType": "Hybrid",
                "jobUrl": "https://jobs.ashbyhq.com/acmelabs/ash-db-month",
                "descriptionPlain": "SYNTHETIC Python and Postgres.",
                "compensation": {
                    "compensationTiers": [
                        {
                            "id": "tier-1",
                            "components": [
                                {
                                    "compensationType": "Salary",
                                    "interval": "1 MONTH",
                                    "currencyCode": "INR",
                                    "minValue": 150000,
                                    "maxValue": 250000,
                                }
                            ],
                        }
                    ]
                },
            }
        ]
    )[0]
    hostile_raw_1 = RawPosting(
        external_id="syn-hostile-1",
        url="https://example.invalid/jobs/hostile-1",
        title="SYNTHETIC Engineer",
        company="Acme Labs",
        description="Salary: $99999999999999999999 per year.",
        source_kind="greenhouse",
    )
    hostile_raw_2 = RawPosting(
        external_id="syn-hostile-2",
        url="https://example.invalid/jobs/hostile-2",
        title="SYNTHETIC Engineer",
        company="Acme Labs",
        description="Salary: $" + ("9" * 400) + " per year.",
        source_kind="greenhouse",
    )

    ashby_norm = normalize_posting(ashby_raw)
    hostile_norm_1 = normalize_posting(hostile_raw_1)
    hostile_norm_2 = normalize_posting(hostile_raw_2)
    ashby_board = BoardConfig(kind="ashby", slug="acmelabs", name="Acme Labs")
    gh_board = BoardConfig(kind="greenhouse", slug="acmelabs", name="Acme Labs")

    with db_pool.connection() as conn, conn.transaction():
        ashby_source_id = ensure_source(conn, ashby_board)
        gh_source_id = ensure_source(conn, gh_board)

        ashby_upsert = upsert_posting(conn, ashby_source_id, ashby_norm)
        ashby_merged = extract_and_persist_posting(
            conn,
            posting_id=ashby_upsert.posting_id,
            posting=ashby_norm,
            fx=_test_fx(),
        )
        assert ashby_merged.provenance["salary"] == "source"
        assert ashby_merged.fields.salary_period == "month"
        assert ashby_merged.fields.salary_min_inr == 1_800_000
        assert ashby_merged.fields.salary_max_inr == 3_000_000

        ashby_row = conn.execute(
            "SELECT salary_min_inr, salary_max_inr FROM postings WHERE id = %s",
            (ashby_upsert.posting_id,),
        ).fetchone()
        assert ashby_row == (1_800_000, 3_000_000)

        for hostile_norm in (hostile_norm_1, hostile_norm_2):
            hostile_upsert = upsert_posting(conn, gh_source_id, hostile_norm)
            hostile_merged = extract_and_persist_posting(
                conn,
                posting_id=hostile_upsert.posting_id,
                posting=hostile_norm,
                fx=_test_fx(),
            )
            assert hostile_merged.fields.salary_min_inr is None
            assert hostile_merged.fields.salary_max_inr is None
            row = conn.execute(
                "SELECT salary_min_inr, salary_max_inr FROM postings WHERE id = %s",
                (hostile_upsert.posting_id,),
            ).fetchone()
            assert row == (None, None)


def test_cautious_rules_do_not_invent_columns_end_to_end_postgres(
    db_pool: ConnectionPool[Connection[TupleRow]],
) -> None:
    postings = [
        RawPosting(
            external_id="syn-cautious-1",
            url="https://example.invalid/jobs/cautious-1",
            title="SYNTHETIC Chief of Staff",
            company="Acme Labs",
            location="Albuquerque, New Mexico",
            description=(
                "Our founders have 20+ years of experience in fintech. Freshers welcome. "
                "This remote role is not open to candidates in India. "
                "You will manage an ad spend of $20,000 per month. "
                "Perks: gym membership worth $50/month. Salary: ₹30 LPA. "
                "We take swift action on customer feedback."
            ),
            source_kind="greenhouse",
        ),
        RawPosting(
            external_id="syn-cautious-2",
            url="https://example.invalid/jobs/cautious-2",
            title="SYNTHETIC Backend Engineer",
            company="Acme Labs",
            location="Bengaluru, India",
            description=(
                "Office role in Bengaluru. Perk: work from anywhere for 4 weeks a year. "
                "Join a team with 15+ years of combined experience. "
                "Requires 3+ years of experience with Python. "
                "We do not currently offer visa sponsorship."
            ),
            source_kind="greenhouse",
        ),
        RawPosting(
            external_id="syn-cautious-3",
            url="https://example.invalid/jobs/cautious-3",
            title="SYNTHETIC Backend Engineer",
            company="Acme Labs",
            location="Remote - anywhere but India",
            description=(
                "The CEO brings 18+ years of payments experience. "
                "We do not sponsor events or meetups. "
                "Whether we sponsor visas depends on the role. "
                "Compensation includes a $500/month housing stipend. "
                "We pay up to $2,000 per month for childcare. "
                "Stipend: ₹1.5 lakh for a 3 month internship."
            ),
            source_kind="greenhouse",
        ),
        RawPosting(
            external_id="syn-cautious-4",
            url="https://example.invalid/jobs/cautious-4",
            title="SYNTHETIC Backend Engineer",
            company="Acme Labs",
            location="Remote - Cambridge, MA",
            description="Requires Python. Salary: ₹1.5 lakh in hand per month.",
            source_kind="greenhouse",
        ),
    ]
    board = BoardConfig(kind="greenhouse", slug="acmelabs", name="Acme Labs")
    with db_pool.connection() as conn, conn.transaction():
        source_id = ensure_source(conn, board)

        p1_norm = normalize_posting(postings[0])
        p1_upsert = upsert_posting(conn, source_id, p1_norm)
        extract_and_persist_posting(conn, posting_id=p1_upsert.posting_id, posting=p1_norm, fx=_test_fx())
        row1 = conn.execute(
            """
            SELECT seniority, min_years, remote_type, countries, eligible_countries,
                   salary_min_inr, salary_max_inr, skills
            FROM postings
            WHERE id = %s
            """,
            (p1_upsert.posting_id,),
        ).fetchone()
        # "Albuquerque" is not a known city, so the whole location is unknown; salary in the description is
        # never read by the rules.
        assert row1 == (None, None, None, None, None, None, None, [])

        p2_norm = normalize_posting(postings[1])
        p2_upsert = upsert_posting(conn, source_id, p2_norm)
        extract_and_persist_posting(conn, posting_id=p2_upsert.posting_id, posting=p2_norm, fx=_test_fx())
        row2 = conn.execute(
            """
            SELECT min_years, remote_type, countries, cities, eligible_countries, visa_sponsorship, skills
            FROM postings
            WHERE id = %s
            """,
            (p2_upsert.posting_id,),
        ).fetchone()
        assert row2 == (None, None, ["IN"], ["Bengaluru"], None, None, ["python"])

        p3_norm = normalize_posting(postings[2])
        p3_upsert = upsert_posting(conn, source_id, p3_norm)
        extract_and_persist_posting(conn, posting_id=p3_upsert.posting_id, posting=p3_norm, fx=_test_fx())
        row3 = conn.execute(
            """
            SELECT min_years, countries, eligible_countries, salary_min_inr, salary_max_inr, visa_sponsorship
            FROM postings
            WHERE id = %s
            """,
            (p3_upsert.posting_id,),
        ).fetchone()
        assert row3 == (None, None, None, None, None, None)

        p4_norm = normalize_posting(postings[3])
        p4_upsert = upsert_posting(conn, source_id, p4_norm)
        extract_and_persist_posting(conn, posting_id=p4_upsert.posting_id, posting=p4_norm, fx=_test_fx())
        row4 = conn.execute(
            """
            SELECT countries, cities, eligible_countries, salary_min_inr, salary_max_inr
            FROM postings
            WHERE id = %s
            """,
            (p4_upsert.posting_id,),
        ).fetchone()
        # A city with a state gives a country but not eligibility; salary in the description is never read.
        assert row4 == (["US"], ["Cambridge"], None, None, None)


def test_review_regressions_stored_as_unknown_or_exact_values_postgres(
    db_pool: ConnectionPool[Connection[TupleRow]],
) -> None:
    """End-to-end Postgres checks for time zones, mixed global, title exclusions, title head, and prose skills."""
    cases = [
        (
            RawPosting(
                external_id="syn-rev-1",
                url="https://example.invalid/jobs/rev-1",
                title="SYNTHETIC Associate Product Manager",
                company="Acme Labs",
                location="Remote (Europe/Berlin)",
                description="Swift and accurate reporting. Design power transformers for substations.",
                source_kind="greenhouse",
            ),
            ("product", "entry", None, None, None, None, []),
        ),
        (
            RawPosting(
                external_id="syn-rev-2",
                url="https://example.invalid/jobs/rev-2",
                title="SYNTHETIC Technical Recruiter - Machine Learning",
                company="Acme Labs",
                location="Remote - US or Worldwide",
                description="Go above and beyond. You react quickly. Build guard rails. TS/SCI clearance.",
                source_kind="greenhouse",
            ),
            (None, None, "remote", ["US"], None, None, []),
        ),
        (
            RawPosting(
                external_id="syn-rev-3",
                url="https://example.invalid/jobs/rev-3",
                title="SYNTHETIC Executive Assistant, Office of the CTO",
                company="Acme Labs",
                location="Remote - India or anywhere",
                description="Python, Go, Rust.",
                source_kind="greenhouse",
            ),
            (None, None, "remote", ["IN"], None, None, ["go", "python", "rust"]),
        ),
        (
            RawPosting(
                external_id="syn-rev-4",
                url="https://example.invalid/jobs/rev-4",
                title="SYNTHETIC Backend Engineer - Remote - India - not eligible",
                company="Acme Labs",
                location=None,
                description="Account Executive, DevOps.",
                source_kind="greenhouse",
            ),
            ("backend", None, None, None, None, None, []),
        ),
        (
            RawPosting(
                external_id="syn-rev-5",
                url="https://example.invalid/jobs/rev-5",
                title="SYNTHETIC Postdoctoral Research Fellow",
                company="Acme Labs",
                location="Remote - America/New_York",
                description="Teaching Fellow and Senior Care Assistant.",
                source_kind="greenhouse",
            ),
            (None, None, None, None, None, None, []),
        ),
    ]
    board = BoardConfig(kind="greenhouse", slug="acmelabs", name="Acme Labs")
    with db_pool.connection() as conn, conn.transaction():
        source_id = ensure_source(conn, board)
        for raw, expected in cases:
            norm = normalize_posting(raw)
            upsert_res = upsert_posting(conn, source_id, norm)
            extract_and_persist_posting(conn, posting_id=upsert_res.posting_id, posting=norm, fx=_test_fx())
            row = conn.execute(
                """
                SELECT role_family, seniority, remote_type, countries, cities, eligible_countries, skills
                FROM postings
                WHERE id = %s
                """,
                (upsert_res.posting_id,),
            ).fetchone()
            assert row == expected, f"Mismatch for {raw.external_id}: got {row}, expected {expected}"
