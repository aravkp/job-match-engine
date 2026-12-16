"""Board token validation (`jobmatch boards check`) using run-scoped adapters."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from jobmatch.config import IngestConfig, load_limits
from jobmatch.ingest.adapters.base import AdapterPayloadError, BoardConfig
from jobmatch.ingest.http import HttpFetchError, HttpStatusError, PoliteHttpClient
from jobmatch.ingest.registry import DEFAULT_REGISTRY, AdapterRegistry, UnknownSourceError
from jobmatch.logging import log_event

BoardCheckStatus = Literal["live", "dead", "error", "disabled"]
_DEAD_HTTP_STATUSES = frozenset({404, 410})


class BoardCheckResult(BaseModel):
    """Result of probing a single configured board once."""

    model_config = ConfigDict(extra="forbid")

    board_key: str
    kind: str
    slug: str
    name: str
    status: BoardCheckStatus
    posting_count: int | None = Field(default=None, ge=0)
    status_code: int | None = Field(default=None, ge=100, le=599)
    error: str | None = None


class BoardsCheckReport(BaseModel):
    """Aggregate report returned by `check_boards`."""

    model_config = ConfigDict(extra="forbid")

    results: list[BoardCheckResult]
    live_count: int = Field(ge=0)
    dead_count: int = Field(ge=0)
    error_count: int = Field(ge=0)
    disabled_count: int = Field(ge=0)
    total_postings: int = Field(ge=0)

    @property
    def ok(self) -> bool:
        """Return True when no configured board is dead or errored."""
        return self.dead_count == 0 and self.error_count == 0


def _check_one_board(
    board: BoardConfig,
    *,
    client: PoliteHttpClient,
    registry: AdapterRegistry,
) -> BoardCheckResult:
    if not board.enabled:
        return BoardCheckResult(
            board_key=board.board_key,
            kind=board.kind,
            slug=board.slug,
            name=board.name,
            status="disabled",
        )

    try:
        postings = registry.fetch_board(board, client)
    except HttpStatusError as exc:
        status: BoardCheckStatus = "dead" if exc.status_code in _DEAD_HTTP_STATUSES else "error"
        log_event(
            "ingest.boards.check_failed",
            level=logging.WARNING,
            board_key=board.board_key,
            status=status,
            status_code=exc.status_code,
        )
        return BoardCheckResult(
            board_key=board.board_key,
            kind=board.kind,
            slug=board.slug,
            name=board.name,
            status=status,
            status_code=exc.status_code,
            error=str(exc),
        )
    except (HttpFetchError, AdapterPayloadError, UnknownSourceError, ValueError) as exc:
        log_event(
            "ingest.boards.check_failed",
            level=logging.WARNING,
            board_key=board.board_key,
            status="error",
            error_type=type(exc).__name__,
        )
        return BoardCheckResult(
            board_key=board.board_key,
            kind=board.kind,
            slug=board.slug,
            name=board.name,
            status="error",
            error=f"{type(exc).__name__}: {exc}",
        )

    return BoardCheckResult(
        board_key=board.board_key,
        kind=board.kind,
        slug=board.slug,
        name=board.name,
        status="live",
        posting_count=len(postings),
    )


def check_boards(
    boards: Sequence[BoardConfig],
    *,
    client: PoliteHttpClient | None = None,
    registry: AdapterRegistry | None = None,
    ingest_config: IngestConfig | None = None,
) -> BoardsCheckReport:
    """Call each configured board once and report dead tokens, errors, and posting counts."""
    active_registry = DEFAULT_REGISTRY if registry is None else registry
    active_config = load_limits().ingest if ingest_config is None else ingest_config

    results: list[BoardCheckResult] = []
    if client is not None:
        for board in boards:
            results.append(_check_one_board(board, client=client, registry=active_registry))
    else:
        with PoliteHttpClient(active_config) as managed_client:
            for board in boards:
                results.append(_check_one_board(board, client=managed_client, registry=active_registry))

    live_count = sum(1 for item in results if item.status == "live")
    dead_count = sum(1 for item in results if item.status == "dead")
    error_count = sum(1 for item in results if item.status == "error")
    disabled_count = sum(1 for item in results if item.status == "disabled")
    total_postings = sum(item.posting_count or 0 for item in results if item.status == "live")

    log_event(
        "ingest.boards.check_completed",
        live=live_count,
        dead=dead_count,
        error=error_count,
        disabled=disabled_count,
        total_postings=total_postings,
    )
    return BoardsCheckReport(
        results=results,
        live_count=live_count,
        dead_count=dead_count,
        error_count=error_count,
        disabled_count=disabled_count,
        total_postings=total_postings,
    )
