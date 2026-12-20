"""Source adapters for job boards."""

from jobmatch.ingest.adapters.ashby import AshbyAdapter
from jobmatch.ingest.adapters.base import AdapterPayloadError, BoardConfig, BoardRegion, SourceAdapter
from jobmatch.ingest.adapters.greenhouse import GreenhouseAdapter
from jobmatch.ingest.adapters.hn import HNAdapter
from jobmatch.ingest.adapters.lever import LeverAdapter

__all__ = [
    "AdapterPayloadError",
    "AshbyAdapter",
    "BoardConfig",
    "BoardRegion",
    "GreenhouseAdapter",
    "HNAdapter",
    "LeverAdapter",
    "SourceAdapter",
]
