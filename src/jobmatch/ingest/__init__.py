"""Ingestion pipeline: source adapters, normalisation, upsert, expiry, and dedup."""

from jobmatch.ingest.normalize import (
    compute_content_hash,
    html_to_text,
    normalize_company,
    normalize_posting,
    normalize_whitespace,
)

__all__ = [
    "compute_content_hash",
    "html_to_text",
    "normalize_company",
    "normalize_posting",
    "normalize_whitespace",
]
