"""Tests for jobmatch.ingest.normalize and jobmatch.models.posting."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta, timezone

import pytest
from pydantic import ValidationError

from jobmatch.ingest.normalize import (
    compute_content_hash,
    html_to_text,
    normalize_company,
    normalize_posting,
    normalize_whitespace,
)
from jobmatch.models.posting import NormalizedPosting, RawPosting
from jobmatch.privacy.redact import (
    REDACTED_AADHAAR,
    REDACTED_EMAIL,
    REDACTED_PAN,
    REDACTED_PHONE,
    REDACTED_PROFILE,
)


def test_html_to_text_double_escaped_greenhouse() -> None:
    raw = (
        "&amp;lt;p&amp;gt;Join Examplecorp &amp;amp;amp; Acme Labs.&amp;lt;/p&amp;gt;"
        "&amp;lt;ul&amp;gt;"
        "&amp;lt;li&amp;gt;3+ years Python&amp;lt;/li&amp;gt;"
        "&amp;lt;li&amp;gt;C++17 systems&amp;lt;/li&amp;gt;"
        "&amp;lt;/ul&amp;gt;"
    )
    text = normalize_whitespace(html_to_text(raw), preserve_newlines=True)
    assert text == "Join Examplecorp & Acme Labs.\n\n3+ years Python\nC++17 systems"


def test_html_to_text_single_escaped_preserves_literal_angle_entities() -> None:
    raw = "&lt;p&gt;Use &amp;lt;script&amp;gt; carefully &amp;amp; know C++17.&lt;/p&gt;"
    text = normalize_whitespace(html_to_text(raw), preserve_newlines=True)
    assert text == "Use <script> carefully & know C++17."


def test_html_to_text_paragraphs_lists_and_breaks() -> None:
    raw = (
        "<h2>About the role</h2>"
        "<p>First paragraph.<br/>Line two.</p>"
        "<p>Second paragraph.</p>"
        "<ul><li>Item A</li><li>Item B</li></ul>"
    )
    text = normalize_whitespace(html_to_text(raw), preserve_newlines=True)
    assert text == "About the role\n\nFirst paragraph.\nLine two.\n\nSecond paragraph.\n\nItem A\nItem B"


def test_html_to_text_drops_script_and_style_contents() -> None:
    raw = (
        "<style>.hidden { color: red; } body { margin: 0; }</style>"
        "<p>Visible intro</p>"
        "<SCRIPT type='text/javascript'>alert('evil'); const x = 1;</SCRIPT>"
        "<script src='https://cdn.example.com/app.js' />"
        "<p>Visible outro</p>"
    )
    text = normalize_whitespace(html_to_text(raw), preserve_newlines=True)
    assert "color: red" not in text
    assert "alert" not in text
    assert "const x" not in text
    assert text == "Visible intro\n\nVisible outro"


def test_html_to_text_plain_text_angle_brackets_not_eaten() -> None:
    raw = "Looking for x<y knowledge and <3 years in Python &amp; SQL"
    text = normalize_whitespace(html_to_text(raw), preserve_newlines=True)
    assert text == "Looking for x<y knowledge and <3 years in Python & SQL"


@pytest.mark.parametrize(
    ("raw_name", "expected_norm"),
    [
        ("Acme Labs", "acme labs"),
        ("Acme Labs, Inc.", "acme labs"),
        ("Acme Labs Pvt. Ltd.", "acme labs"),
        ("Acme Labs Private Limited", "acme labs"),
        ("Acme Labs L.L.C.", "acme labs"),
        ("Examplecorp Co., Ltd.", "examplecorp"),
        ("Example.ai", "example ai"),
        ("  Example   AI  Inc. ", "example ai"),
    ],
)
def test_normalize_company(raw_name: str, expected_norm: str) -> None:
    assert normalize_company(raw_name) == expected_norm


def test_content_hash_stability_field_sensitivity_and_whitespace_invariance() -> None:
    base = compute_content_hash(
        title="Backend Engineer",
        company="Examplecorp",
        location="Bengaluru, IN",
        description="Build APIs.\n\nRun Postgres.",
        pay="₹12,00,000",
    )
    same = compute_content_hash(
        title="  Backend   Engineer ",
        company="Examplecorp\t",
        location="Bengaluru,\n  IN",
        description="  Build\t APIs.\r\n   Run Postgres.  ",
        pay=" ₹12,00,000 ",
    )
    assert base == same
    assert len(base) == 32

    assert (
        compute_content_hash(
            title="Senior Backend Engineer",
            company="Examplecorp",
            location="Bengaluru, IN",
            description="Build APIs.\n\nRun Postgres.",
            pay="₹12,00,000",
        )
        != base
    )
    assert (
        compute_content_hash(
            title="Backend Engineer",
            company="Acme Labs",
            location="Bengaluru, IN",
            description="Build APIs.\n\nRun Postgres.",
            pay="₹12,00,000",
        )
        != base
    )
    assert (
        compute_content_hash(
            title="Backend Engineer",
            company="Examplecorp",
            location="Remote",
            description="Build APIs.\n\nRun Postgres.",
            pay="₹12,00,000",
        )
        != base
    )
    assert (
        compute_content_hash(
            title="Backend Engineer",
            company="Examplecorp",
            location="Bengaluru, IN",
            description="Build APIs and search.",
            pay="₹12,00,000",
        )
        != base
    )
    assert (
        compute_content_hash(
            title="Backend Engineer",
            company="Examplecorp",
            location="Bengaluru, IN",
            description="Build APIs.\n\nRun Postgres.",
            pay="₹15,00,000",
        )
        != base
    )


def test_content_hash_none_vs_empty_and_no_delimiter_collision() -> None:
    h_none = compute_content_hash(title="Eng", company="Co", location=None, description="Desc", pay=None)
    h_empty = compute_content_hash(title="Eng", company="Co", location="   ", description="Desc", pay="")
    assert h_none == h_empty

    h_split1 = compute_content_hash(title="A", company="B | C", location=None, description="D", pay=None)
    h_split2 = compute_content_hash(title="A | B", company="C", location=None, description="D", pay=None)
    assert h_split1 != h_split2


def test_normalize_posting_never_stores_unredacted_pii() -> None:
    planted_email = "recruiter.secret@examplecorp.com"
    planted_phone_in = "+91 98765 43210"
    planted_phone_local = "98765-43211"
    planted_profile = "https://www.linkedin.com/in/hiring-lead-123"
    planted_aadhaar = "2345 6789 0123"
    planted_pan = "ABCDE1234F"

    raw = RawPosting(
        external_id="gh-101",
        source_kind="greenhouse",
        url="https://boards.greenhouse.io/examplecorp/jobs/101",
        apply_url="https://examplecorp.com/careers/apply/101",
        title=f"Staff Engineer ({planted_email})",
        company="Examplecorp, Inc.",
        location=f"Bengaluru 560001 · {planted_phone_local}",
        description=(
            "&amp;lt;style&amp;gt;.x{display:none}&amp;lt;/style&amp;gt;"
            "&amp;lt;p&amp;gt;Compensation ₹12,00,000. "
            f"Send CV to {planted_email} or call {planted_phone_in}.&amp;lt;/p&amp;gt;"
            f"&amp;lt;p&amp;gt;Lead: {planted_profile}. "
            f"IDs {planted_aadhaar} / {planted_pan}.&amp;lt;/p&amp;gt;"
            "&amp;lt;ul&amp;gt;&amp;lt;li&amp;gt;3+ years C++17&amp;lt;/li&amp;gt;"
            "&amp;lt;li&amp;gt;REQ-123456&amp;lt;/li&amp;gt;&amp;lt;/ul&amp;gt;"
            "&amp;lt;script&amp;gt;trackUser();&amp;lt;/script&amp;gt;"
        ),
        pay="₹12,00,000",
        posted_at=datetime(2026, 12, 16, 5, 30, tzinfo=timezone(timedelta(hours=5, minutes=30))),
    )

    normalized = normalize_posting(raw)
    serialized = normalized.model_dump_json()

    for secret in (
        planted_email,
        planted_phone_in,
        planted_phone_local,
        planted_profile,
        planted_aadhaar,
        planted_pan,
        "trackUser",
        "display:none",
    ):
        assert secret not in serialized

    assert REDACTED_EMAIL in normalized.title
    assert REDACTED_PHONE in (normalized.location_raw or "")
    assert REDACTED_EMAIL in normalized.description
    assert REDACTED_PHONE in normalized.description
    assert REDACTED_PROFILE in normalized.description
    assert REDACTED_AADHAAR in normalized.description
    assert REDACTED_PAN in normalized.description
    assert "₹12,00,000" in normalized.description
    assert "3+ years C++17" in normalized.description
    assert "REQ-123456" in normalized.description
    assert "560001" in (normalized.location_raw or "")
    assert normalized.company_norm == "examplecorp"
    assert normalized.posted_at == datetime(2026, 12, 16, 0, 0, tzinfo=UTC)
    assert len(normalized.content_hash) == 32
    assert normalized.content_hash_hex == normalized.content_hash.hex()


def test_raw_and_normalized_posting_validation() -> None:
    with pytest.raises(ValidationError):
        RawPosting(
            external_id="1",
            url="ftp://examplecorp.com/job",
            title="Engineer",
            company="Examplecorp",
            description="Hi",
        )

    with pytest.raises(ValidationError):
        RawPosting(
            external_id="1",
            url="https://examplecorp.com/job",
            title="Engineer",
            company="Examplecorp",
            description="Hi",
            posted_at=datetime(2026, 12, 16, 12, 0),  # naive datetime rejected
        )

    with pytest.raises(ValidationError):
        NormalizedPosting(
            external_id="1",
            url="https://examplecorp.com/job",
            title="Engineer",
            company="Examplecorp",
            company_norm="examplecorp",
            description="Hi",
            content_hash=b"short",
        )
