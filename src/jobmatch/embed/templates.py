"""Deterministic document and query text formatting templates for embedding."""

from __future__ import annotations

import itertools
import re
from collections.abc import Sequence

DOC_TEMPLATE = "title | company | skills | first ~400 tokens of description"
DEFAULT_MAX_DESCRIPTION_TOKENS = 400
_DESC_TOKEN_RE = re.compile(r"[A-Za-z0-9]+|[^\sA-Za-z0-9]")


def _collapse_whitespace(text: str) -> str:
    return " ".join(text.split())


def truncate_description(description: str, *, max_tokens: int = DEFAULT_MAX_DESCRIPTION_TOKENS) -> str:
    """Return the first `max_tokens` approximate word/punctuation tokens of normalised description."""
    if max_tokens <= 0:
        raise ValueError("max_tokens must be > 0")
    cleaned = _collapse_whitespace(description)
    if not cleaned:
        return ""

    end_index: int | None = None
    count = 0
    for match in itertools.islice(_DESC_TOKEN_RE.finditer(cleaned), max_tokens):
        end_index = match.end()
        count += 1

    if count < max_tokens or end_index is None or end_index >= len(cleaned):
        return cleaned
    return cleaned[:end_index].rstrip()


def format_document_text(
    *,
    title: str,
    company: str,
    skills: Sequence[str] = (),
    description: str = "",
    max_description_tokens: int = DEFAULT_MAX_DESCRIPTION_TOKENS,
) -> str:
    """Format a posting into the canonical embedding text (no query prefix).

    Template: ``title | company | skills | first ~400 tokens of description``.
    Changing this template invalidates existing embeddings and requires a new
    ``embedding_models`` row.
    """
    clean_title = _collapse_whitespace(title)
    clean_company = _collapse_whitespace(company)
    clean_skills = ", ".join(s for s in (_collapse_whitespace(skill) for skill in skills) if s)
    desc_excerpt = truncate_description(description, max_tokens=max_description_tokens)

    parts = [part for part in (clean_title, clean_company, clean_skills, desc_excerpt) if part]
    return " | ".join(parts)


def format_query_text(query: str, *, query_prefix: str) -> str:
    """Format a search query by prepending the configured query-only instruction prefix."""
    cleaned = _collapse_whitespace(query)
    if not cleaned:
        raise ValueError("Query text must not be empty")
    if not query_prefix:
        return cleaned
    if cleaned.startswith(query_prefix):
        return cleaned
    return f"{query_prefix}{cleaned}"
