"""Source adapter registry and run-level board fetch orchestration."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

from jobmatch.ingest.adapters.ashby import AshbyAdapter
from jobmatch.ingest.adapters.base import BoardConfig, SourceAdapter
from jobmatch.ingest.adapters.greenhouse import GreenhouseAdapter
from jobmatch.ingest.adapters.hn import HNAdapter
from jobmatch.ingest.adapters.jobicy import JobicyAdapter
from jobmatch.ingest.adapters.lever import LeverAdapter
from jobmatch.ingest.adapters.recruitee import RecruiteeAdapter
from jobmatch.ingest.adapters.smartrecruiters import SmartRecruitersAdapter
from jobmatch.ingest.http import DuplicateBoardFetchError, PoliteHttpClient
from jobmatch.logging import log_event
from jobmatch.models.posting import RawPosting


class UnknownSourceError(KeyError):
    """Raised when no adapter is registered for a requested source kind."""


@dataclass(frozen=True, slots=True)
class BoardFetchResult:
    """Postings returned for one board within a fetch run."""

    board: BoardConfig
    postings: list[RawPosting]


# Adding a source requires one adapter module and one entry in this mapping.
_DEFAULT_ADAPTER_FACTORIES: dict[str, Callable[[], SourceAdapter]] = {
    "greenhouse": GreenhouseAdapter,
    "ashby": AshbyAdapter,
    "lever": LeverAdapter,
    "hn": HNAdapter,
    "smartrecruiters": SmartRecruitersAdapter,
    "recruitee": RecruiteeAdapter,
    "jobicy": JobicyAdapter,
}


class AdapterRegistry:
    """Maps source kind names to SourceAdapter implementations."""

    def __init__(self) -> None:
        self._adapters: dict[str, SourceAdapter] = {}

    def register(self, adapter: SourceAdapter, *, replace: bool = False) -> None:
        """Register an adapter under its normalized kind name."""
        kind = adapter.kind.strip().lower()
        if not kind:
            raise ValueError("Adapter kind must not be empty")
        if kind in self._adapters and not replace:
            raise ValueError(f"Adapter for source '{kind}' is already registered")
        self._adapters[kind] = adapter

    def get(self, kind: str) -> SourceAdapter:
        """Return the adapter registered for kind, or raise UnknownSourceError."""
        normalized = kind.strip().lower()
        if normalized not in self._adapters:
            raise UnknownSourceError(f"No adapter registered for source '{normalized}'")
        return self._adapters[normalized]

    def kinds(self) -> tuple[str, ...]:
        """Return registered source kinds in sorted order."""
        return tuple(sorted(self._adapters))

    def __contains__(self, kind: str) -> bool:
        return kind.strip().lower() in self._adapters

    def copy(self) -> AdapterRegistry:
        """Return a shallow copy of this registry with the same registered adapters."""
        cloned = AdapterRegistry()
        for adapter in self._adapters.values():
            cloned.register(adapter)
        return cloned

    def fetch_board(self, board: BoardConfig, client: PoliteHttpClient) -> list[RawPosting]:
        """Fetch postings for a single board once per run through its registered adapter."""
        adapter = self.get(board.kind)
        if client.is_board_fetched(board.board_key):
            raise DuplicateBoardFetchError(f"Board '{board.board_key}' has already been fetched in this run")
        postings = adapter.fetch_board(board, client)
        if not client.is_board_fetched(board.board_key):
            client.claim_board(board.board_key)
        log_event(
            "ingest.board.fetched",
            source_kind=board.kind,
            board_token=board.board_token,
            fetched_count=len(postings),
        )
        return postings

    def fetch_boards(
        self,
        boards: Sequence[BoardConfig],
        client: PoliteHttpClient,
    ) -> list[BoardFetchResult]:
        """Fetch postings for all enabled boards in sequence using one run-scoped client."""
        results: list[BoardFetchResult] = []
        for board in boards:
            if not board.enabled:
                continue
            postings = self.fetch_board(board, client)
            results.append(BoardFetchResult(board=board, postings=postings))
        return results


def create_default_registry() -> AdapterRegistry:
    """Build a fresh AdapterRegistry populated with all built-in source adapters."""
    registry = AdapterRegistry()
    for factory in _DEFAULT_ADAPTER_FACTORIES.values():
        registry.register(factory())
    return registry


DEFAULT_REGISTRY = create_default_registry()


def fetch_board(
    board: BoardConfig,
    *,
    client: PoliteHttpClient,
    registry: AdapterRegistry | None = None,
) -> list[RawPosting]:
    """Fetch a single board using the provided registry (or DEFAULT_REGISTRY)."""
    active_registry = DEFAULT_REGISTRY if registry is None else registry
    return active_registry.fetch_board(board, client)


def fetch_boards(
    boards: Sequence[BoardConfig],
    *,
    client: PoliteHttpClient,
    registry: AdapterRegistry | None = None,
) -> list[BoardFetchResult]:
    """Fetch a sequence of enabled boards using the provided registry (or DEFAULT_REGISTRY)."""
    active_registry = DEFAULT_REGISTRY if registry is None else registry
    return active_registry.fetch_boards(boards, client)
