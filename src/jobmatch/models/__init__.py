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

__all__ = [
    "ExtractedFields",
    "ExtractionOrigin",
    "MergeResult",
    "NormalizedPosting",
    "RawPosting",
    "RemoteType",
    "SalaryExtraction",
    "Seniority",
    "SourceKind",
    "VisaSponsorship",
]
