"""Tests pinning the embedding document template and query prefix formatting."""

from __future__ import annotations

import pytest

from jobmatch.config import load_limits
from jobmatch.embed.templates import (
    DEFAULT_MAX_DESCRIPTION_TOKENS,
    DOC_TEMPLATE,
    format_document_text,
    format_query_text,
    truncate_description,
)


def test_embedding_template_is_pinned() -> None:
    """Pin the doc template: changing it invalidates stored vectors and requires a new embedding_models row."""
    expected_template = "title | company | skills | first ~400 tokens of description"
    assert DOC_TEMPLATE == "title | company | skills | first ~400 tokens of description"
    assert DEFAULT_MAX_DESCRIPTION_TOKENS == 400

    limits = load_limits()
    assert limits.embedding.doc_template == expected_template
    assert limits.embedding.doc_max_description_tokens == 400
    assert limits.embedding.query_prefix == "Represent this sentence for searching relevant passages: "


def test_format_document_text_exact_shape_and_no_prefix() -> None:
    limits = load_limits()
    formatted = format_document_text(
        title="  Senior   Backend Engineer ",
        company=" Examplecorp\n",
        skills=["python", " postgres ", "", "docker"],
        description="Build   distributed\n\tAPIs and storage engines.",
    )
    expected = (
        "Senior Backend Engineer | Examplecorp | python, postgres, docker | Build distributed APIs and storage engines."
    )
    assert formatted == expected
    assert not formatted.startswith(limits.embedding.query_prefix)


def test_format_document_text_omits_empty_skills_and_truncates_description() -> None:
    words = [f"word{i}" for i in range(450)]
    long_description = " ".join(words)
    excerpt = truncate_description(long_description, max_tokens=400)
    assert excerpt.split() == words[:400]

    formatted = format_document_text(
        title="ML Engineer",
        company="Acme Labs",
        skills=[],
        description=long_description,
    )
    assert formatted == f"ML Engineer | Acme Labs | {' '.join(words[:400])}"


def test_format_query_text_applies_prefix_once_and_rejects_empty() -> None:
    prefix = load_limits().embedding.query_prefix
    assert format_query_text("  python   backend engineer ", query_prefix=prefix) == (
        f"{prefix}python backend engineer"
    )
    already_prefixed = f"{prefix}python backend engineer"
    assert format_query_text(already_prefixed, query_prefix=prefix) == already_prefixed
    with pytest.raises(ValueError, match="empty"):
        format_query_text("", query_prefix=prefix)
    with pytest.raises(ValueError, match="empty"):
        format_query_text("   \t\n ", query_prefix=prefix)
