"""Pydantic domain and boundary models."""

from jobmatch.models.extraction import (
    ExtractedFields,
    ExtractionOrigin,
    MergeResult,
    SalaryExtraction,
    Seniority,
    VisaSponsorship,
)
from jobmatch.models.posting import NormalizedPosting, RawPosting, RemoteType, SourceKind
from jobmatch.models.profile import Profile, ProfileLocations
from jobmatch.models.search import (
    FilterField,
    Filters,
    MatchFeatures,
    RetrieverHit,
    SearchResponse,
    SearchResult,
    StageScores,
)

__all__ = [
    "ExtractedFields",
    "ExtractionOrigin",
    "FilterField",
    "Filters",
    "MatchFeatures",
    "MergeResult",
    "NormalizedPosting",
    "Profile",
    "ProfileLocations",
    "RawPosting",
    "RemoteType",
    "RetrieverHit",
    "SalaryExtraction",
    "SearchResponse",
    "SearchResult",
    "Seniority",
    "SourceKind",
    "StageScores",
    "VisaSponsorship",
]
