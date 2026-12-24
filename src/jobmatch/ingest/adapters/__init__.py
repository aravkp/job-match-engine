"""Source adapters for job boards."""

from jobmatch.ingest.adapters.ashby import AshbyAdapter
from jobmatch.ingest.adapters.base import AdapterPayloadError, BoardConfig, BoardRegion, SourceAdapter
from jobmatch.ingest.adapters.greenhouse import GreenhouseAdapter
from jobmatch.ingest.adapters.hn import HNAdapter
from jobmatch.ingest.adapters.jobicy import JobicyAdapter
from jobmatch.ingest.adapters.lever import LeverAdapter
from jobmatch.ingest.adapters.recruitee import RecruiteeAdapter
from jobmatch.ingest.adapters.smartrecruiters import SmartRecruitersAdapter

__all__ = [
    "AdapterPayloadError",
    "AshbyAdapter",
    "BoardConfig",
    "BoardRegion",
    "GreenhouseAdapter",
    "HNAdapter",
    "JobicyAdapter",
    "LeverAdapter",
    "RecruiteeAdapter",
    "SmartRecruitersAdapter",
    "SourceAdapter",
]
