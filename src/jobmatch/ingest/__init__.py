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
from jobmatch.ingest.expire import ExpiryResult, SourceRunStatus, evaluate_expiry_gate, expire_missing_postings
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
from jobmatch.ingest.runs import (
    BoardRunReport,
    SourceRunRecord,
    ensure_source,
    fail_source_run,
    finish_source_run,
    open_source_run,
    run_board_ingest,
    run_boards_ingest,
)
from jobmatch.ingest.upsert import (
    ENQUEUE_JOB_KINDS,
    BatchUpsertSummary,
    UpsertResult,
    upsert_posting,
    upsert_postings,
)

__all__ = [
    "AdapterPayloadError",
    "AdapterRegistry",
    "AshbyAdapter",
    "BatchUpsertSummary",
    "BoardConfig",
    "BoardFetchResult",
    "BoardRegion",
    "BoardRunReport",
    "DEFAULT_REGISTRY",
    "DuplicateBoardFetchError",
    "ENQUEUE_JOB_KINDS",
    "ExpiryResult",
    "GreenhouseAdapter",
    "HttpFetchError",
    "HttpStatusError",
    "LeverAdapter",
    "PoliteHttpClient",
    "SourceAdapter",
    "SourceRunRecord",
    "SourceRunStatus",
    "UnknownSourceError",
    "UpsertResult",
    "compute_content_hash",
    "create_default_registry",
    "ensure_source",
    "evaluate_expiry_gate",
    "expire_missing_postings",
    "fail_source_run",
    "fetch_board",
    "fetch_boards",
    "finish_source_run",
    "html_to_text",
    "normalize_company",
    "normalize_posting",
    "normalize_whitespace",
    "open_source_run",
    "run_board_ingest",
    "run_boards_ingest",
    "upsert_posting",
    "upsert_postings",
]
