"""Tests for field precedence merging and posting_extractions Postgres persistence."""

from __future__ import annotations

import json

import pytest
from psycopg import Connection
from psycopg.rows import TupleRow
from psycopg_pool import ConnectionPool

from jobmatch.config import FxConfig, LlmFieldsEnabled, load_limits
from jobmatch.db import get_query, load_queries
from jobmatch.extraction.merge import (
    RULES_EXTRACTOR_NAME,
    extract_and_persist_posting,
    merge_fields,
    save_posting_extraction,
    source_fields_from_posting,
)
from jobmatch.ingest.adapters.base import BoardConfig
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


def test_source_fields_from_posting_extracts_structured_pay_and_remote_type() -> None:
    raw = RawPosting(
        external_id="ash-1",
        url="https://example.invalid/ash-1",
        title="SYNTHETIC Staff Backend Engineer",
        company="Acme Labs",
        location="Remote",
        description="Use Python.",
        pay="USD 120000 - 150000 (Year)",
        source_kind="ashby",
        remote_type="hybrid",
    )
    src = source_fields_from_posting(raw, fx=_test_fx())
    assert src.remote_type == "hybrid"
    assert src.salary_min_inr == 10_200_000
    assert src.salary_max_inr == 12_750_000
    assert src.salary_text == "USD 120000 - 150000 (Year)"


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
            4,
            "remote",
            ["IN"],
            None,
            ["IN"],
            None,
            None,
            "yes",
            ["c++", "postgresql", "python"],
        )
