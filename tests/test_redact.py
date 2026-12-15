"""Tests for jobmatch.privacy.redact."""

from __future__ import annotations

import pytest

from jobmatch.privacy.redact import (
    REDACTED_AADHAAR,
    REDACTED_EMAIL,
    REDACTED_PAN,
    REDACTED_PHONE,
    REDACTED_PROFILE,
    redact_text,
)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Reach out to hr@examplecorp.com for details.", f"Reach out to {REDACTED_EMAIL} for details."),
        ("Email hr@examplecorp.com.", f"Email {REDACTED_EMAIL}."),
        (
            "Send CV to recruiting.team+india@sub.acme-labs.co.in!",
            f"Send CV to {REDACTED_EMAIL}!",
        ),
        ("Link: mailto:talent@examplecorp.org", f"Link: {REDACTED_EMAIL}"),
        ("Contact alice [at] examplecorp [dot] com.", f"Contact {REDACTED_EMAIL}."),
        ("Ping bob(at)acme-labs.io today", f"Ping {REDACTED_EMAIL} today"),
    ],
)
def test_redact_emails_in_several_formats(raw: str, expected: str) -> None:
    assert redact_text(raw) == expected


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Call +91 98765 43210", f"Call {REDACTED_PHONE}"),
        ("Call +91-98765-43210", f"Call {REDACTED_PHONE}"),
        ("Call +91.98765.43210", f"Call {REDACTED_PHONE}"),
        ("Call +919876543210", f"Call {REDACTED_PHONE}"),
        ("Call (+91) 98765 43210", f"Call {REDACTED_PHONE}"),
        ("Call 9876543210", f"Call {REDACTED_PHONE}"),
        ("Call 98765 43210", f"Call {REDACTED_PHONE}"),
        ("Call 98765-43210", f"Call {REDACTED_PHONE}"),
        ("Call 98765.43210", f"Call {REDACTED_PHONE}"),
        ("Call 09876543210", f"Call {REDACTED_PHONE}"),
        ("Call 080-23456789", f"Call {REDACTED_PHONE}"),
        ("Call 91-9876543210", f"Call {REDACTED_PHONE}"),
        ("US: +1 415 555 0199", f"US: {REDACTED_PHONE}"),
        ("US: +1 (415) 555-0199", f"US: {REDACTED_PHONE}"),
        ("US: (415) 555-0199", f"US: {REDACTED_PHONE}"),
        ("US: 415.555.0199", f"US: {REDACTED_PHONE}"),
        ("UK: +44 20 7946 0958", f"UK: {REDACTED_PHONE}"),
        ("DE: +49-30-12345678", f"DE: {REDACTED_PHONE}"),
        ("SG: +65 6123 4567", f"SG: {REDACTED_PHONE}"),
        ("Link tel:+91-98765-43210", f"Link {REDACTED_PHONE}"),
        ("Chat https://wa.me/919876543210", f"Chat {REDACTED_PHONE}"),
    ],
)
def test_redact_phones_in_several_formats(raw: str, expected: str) -> None:
    assert redact_text(raw) == expected


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Profile: https://www.linkedin.com/in/jane-doe/.", f"Profile: {REDACTED_PROFILE}."),
        ("Profile: http://in.linkedin.com/in/jane.doe", f"Profile: {REDACTED_PROFILE}"),
        ("Old: linkedin.com/pub/john-doe/1/2/3", f"Old: {REDACTED_PROFILE}"),
        ("Code: https://github.com/janedoe", f"Code: {REDACTED_PROFILE}"),
        ("Code: github.com/jane-doe.", f"Code: {REDACTED_PROFILE}."),
        ("Social: https://x.com/janedoe", f"Social: {REDACTED_PROFILE}"),
        ("Social: https://twitter.com/jane_doe/", f"Social: {REDACTED_PROFILE}"),
        ("SO: https://stackoverflow.com/users/123456/jane-doe", f"SO: {REDACTED_PROFILE}"),
        ("Kaggle: https://www.kaggle.com/janedoe", f"Kaggle: {REDACTED_PROFILE}"),
        ("LeetCode: https://leetcode.com/u/janedoe", f"LeetCode: {REDACTED_PROFILE}"),
        ("Blog: https://medium.com/@janedoe", f"Blog: {REDACTED_PROFILE}"),
        ("Telegram: https://t.me/janedoe", f"Telegram: {REDACTED_PROFILE}"),
    ],
)
def test_redact_web_profile_links(raw: str, expected: str) -> None:
    assert redact_text(raw) == expected


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Aadhaar: 2345 6789 0123", f"Aadhaar: {REDACTED_AADHAAR}"),
        ("Aadhaar: 2345-6789-0123", f"Aadhaar: {REDACTED_AADHAAR}"),
        ("Aadhaar: 234567890123", f"Aadhaar: {REDACTED_AADHAAR}"),
        ("ID: 1234 5678 9012", f"ID: {REDACTED_AADHAAR}"),
    ],
)
def test_redact_aadhaar_like_numbers(raw: str, expected: str) -> None:
    assert redact_text(raw) == expected


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("PAN: ABCDE1234F", f"PAN: {REDACTED_PAN}"),
        ("Tax id (BGLPS9012K).", f"Tax id ({REDACTED_PAN})."),
        ("my pan number is abcde1234f", f"my pan number is {REDACTED_PAN}"),
    ],
)
def test_redact_pan_like_numbers(raw: str, expected: str) -> None:
    assert redact_text(raw) == expected


@pytest.mark.parametrize(
    "surviving_text",
    [
        "Compensation: ₹12,00,000 - ₹18,00,000 per annum",
        "Requires 3+ years of backend experience",
        "Must know C++17 and Python 3.12",
        "Job ID: REQ-123456 and JOB-2026-0042 and JR102938",
        "Structured ID: JOB-1234-5678-9012",
        "Start date: 2026-12-16 or 16/12/2026 or 16-12-2026",
        "Versions: v2.14.3, 3.12.1, 1.0.0.42, 2026.12.15",
        "Apply at https://examplecorp.com/careers",
        "Apply via https://boards.greenhouse.io/examplecorp/jobs/9876543210",
        "Open source repo: https://github.com/examplecorp/open-source-sdk",
        "Company page: https://www.linkedin.com/company/examplecorp",
        "Offices in Bengaluru 560001, 560 001, San Francisco 94107-1234, London SW1A 1AA",
        "Pay band $150,000 with 99.95% SLA and <3 months onboarding",
        "Build tag build2026a and HTTP200",
    ],
)
def test_non_pii_survives_redaction(surviving_text: str) -> None:
    assert redact_text(surviving_text) == surviving_text
