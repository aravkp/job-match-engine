"""Ingestion pipeline: source adapters, normalisation, upsert, expiry, and dedup."""

from jobmatch.ingest.adapters import (
    AdapterPayloadError,
    AshbyAdapter,
    BoardConfig,
    BoardRegion,
    GreenhouseAdapter,
    LeverAdapter,
    SourceAdapter,
)
from jobmatch.ingest.http import (
    DuplicateBoardFetchError,
    HttpFetchError,
    HttpStatusError,
    PoliteHttpClient,
)
from jobmatch.ingest.normalize import (
    compute_content_hash,
    html_to_text,
    normalize_company,
    normalize_posting,
    normalize_whitespace,
)
from jobmatch.ingest.registry import (
    DEFAULT_REGISTRY,
    AdapterRegistry,
    BoardFetchResult,
    UnknownSourceError,
    create_default_registry,
    fetch_board,
    fetch_boards,
)

__all__ = [
    "AdapterPayloadError",
    "AdapterRegistry",
    "AshbyAdapter",
    "BoardConfig",
    "BoardFetchResult",
    "BoardRegion",
    "DEFAULT_REGISTRY",
    "DuplicateBoardFetchError",
    "GreenhouseAdapter",
    "HttpFetchError",
    "HttpStatusError",
    "LeverAdapter",
    "PoliteHttpClient",
    "SourceAdapter",
    "UnknownSourceError",
    "compute_content_hash",
    "create_default_registry",
    "fetch_board",
    "fetch_boards",
    "html_to_text",
    "normalize_company",
    "normalize_posting",
    "normalize_whitespace",
]
