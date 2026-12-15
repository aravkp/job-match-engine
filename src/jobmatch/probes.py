"""Shared helpers for Phase 0 probe scripts."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Protocol

import httpx
from google.genai import types
from pydantic import BaseModel, ConfigDict

from jobmatch.config import LimitsConfig, load_limits

_SAFE_TOKEN_RE = re.compile(r"^[A-Za-z0-9._-]+$")


class ProbeConfigError(RuntimeError):
    """Raised when required probe configuration, credentials, or CLI arguments are missing."""


class ProbeFetchError(RuntimeError):
    """Raised when an ATS endpoint returns an error status or invalid payload."""


class GenAIModelsProtocol(Protocol):
    """Structural interface for google.genai client.models used by probe scripts."""

    def generate_content(
        self,
        *,
        model: str,
        contents: types.ContentListUnionDict,
        config: types.GenerateContentConfigOrDict | None = None,
    ) -> types.GenerateContentResponse:
        """Generate content for the given model, contents, and config."""
        ...


class GenAIClientProtocol(Protocol):
    """Structural interface for google.genai.Client used by probe scripts."""

    @property
    def models(self) -> GenAIModelsProtocol:
        """Return the models namespace."""
        ...


@dataclass(frozen=True, slots=True)
class ProbeOutcome:
    """Normalized outcome printed by every Phase 0 probe script."""

    passed: bool
    summary: str
    table_probe: str
    table_result: str
    checked_date: date = field(default_factory=lambda: datetime.now(UTC).date())

    def result_line(self) -> str:
        """Format the single-line PASS/FAIL summary."""
        prefix = "PASS" if self.passed else "FAIL"
        return f"{prefix}: {self.summary}"

    def decisions_row(self) -> str:
        """Format the Markdown row for the probe table in docs/DECISIONS.md."""
        return f"| {self.table_probe} | {self.table_result} | {self.checked_date.isoformat()} |"


class JobFieldSummary(BaseModel):
    """Sanitized field-name and count summary for ATS job-list payloads."""

    model_config = ConfigDict(extra="forbid")

    total_jobs: int
    dict_jobs: int
    with_field_present: int
    with_field_non_empty: int
    field_names: list[str]


def require_gemini_api_key() -> str:
    """Return GEMINI_API_KEY or GOOGLE_API_KEY from the environment, or raise ProbeConfigError."""
    raw = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or ""
    key = raw.strip()
    if not key:
        raise ProbeConfigError(
            "GEMINI_API_KEY (or GOOGLE_API_KEY) is not set in the environment; refusing to run LLM probe."
        )
    return key


def resolve_probe_model(
    limits: LimitsConfig,
    *,
    use_judge: bool = False,
    override: str | None = None,
) -> str:
    """Resolve the model name from config/limits.yaml (or an explicit CLI override)."""
    if override is not None:
        cleaned = override.strip()
        if not cleaned:
            raise ProbeConfigError("--model must not be empty.")
        return cleaned
    if use_judge:
        if limits.llm.judge_model is None or not limits.llm.judge_model.strip():
            raise ProbeConfigError(
                "llm.judge_model is null in config/limits.yaml; set llm.judge_model (and its entry under "
                "llm.models) in config/limits.yaml or pass --model <model-id>."
            )
        return limits.llm.judge_model
    return limits.llm.default_model


def require_board_token(token: str | None, source_name: str) -> str:
    """Validate and return a single ATS board token provided on the command line."""
    if token is None or not token.strip():
        article = "An" if source_name[:1].lower() in {"a", "e", "i", "o", "u"} else "A"
        raise ProbeConfigError(f"{article} {source_name} board token is required on the command line.")
    cleaned = token.strip()
    if not _SAFE_TOKEN_RE.match(cleaned):
        raise ProbeConfigError(f"Invalid {source_name} board token format; expected letters, digits, '.', '_' or '-'.")
    return cleaned


def load_probe_limits(limits_path: Path | None = None) -> LimitsConfig:
    """Load config/limits.yaml or raise ProbeConfigError if unreadable."""
    try:
        return load_limits(limits_path)
    except (FileNotFoundError, ValueError) as exc:
        raise ProbeConfigError(f"Failed to load limits config: {exc}") from exc


def build_probe_user_agent(limits: LimitsConfig) -> str:
    """Build an honest User-Agent header referencing config/limits.yaml contact URL."""
    return f"jobmatch-probe/0.1 (+{limits.ingest.user_agent_contact})"


def fetch_ats_json(
    url: str,
    *,
    limits: LimitsConfig,
    http_client: httpx.Client | None = None,
    timeout_seconds: float = 30.0,
) -> object:
    """Perform a single GET request to an ATS endpoint and return parsed JSON without echoing body on error."""
    headers = {"User-Agent": build_probe_user_agent(limits)}
    try:
        if http_client is not None:
            response = http_client.get(url, headers=headers, timeout=timeout_seconds)
        else:
            with httpx.Client(headers=headers, timeout=timeout_seconds) as client:
                response = client.get(url)
    except httpx.HTTPError as exc:
        raise ProbeFetchError(f"HTTP request failed ({type(exc).__name__})") from exc

    if response.status_code >= 400:
        raise ProbeFetchError(f"HTTP {response.status_code} from ATS endpoint")

    try:
        return response.json()
    except ValueError as exc:
        raise ProbeFetchError("ATS endpoint returned invalid JSON") from exc


def summarize_job_records(payload: object, *, required_field: str) -> JobFieldSummary:
    """Summarize job counts and top-level key names only, never storing or returning field values."""
    if not isinstance(payload, dict):
        raise ProbeFetchError("ATS payload is not a JSON object")
    jobs = payload.get("jobs")
    if not isinstance(jobs, list):
        raise ProbeFetchError("ATS payload is missing a 'jobs' list")

    field_names: set[str] = set()
    dict_jobs = 0
    with_present = 0
    with_non_empty = 0

    for item in jobs:
        if not isinstance(item, dict):
            continue
        dict_jobs += 1
        for key in item:
            if isinstance(key, str):
                field_names.add(key)
        if required_field in item:
            with_present += 1
            value = item[required_field]
            if value is not None and (not isinstance(value, str) or bool(value.strip())):
                with_non_empty += 1

    return JobFieldSummary(
        total_jobs=len(jobs),
        dict_jobs=dict_jobs,
        with_field_present=with_present,
        with_field_non_empty=with_non_empty,
        field_names=sorted(field_names),
    )


def emit_outcome(outcome: ProbeOutcome) -> int:
    """Print the result line and DECISIONS table row and return the process exit code."""
    print(outcome.result_line())
    print(outcome.decisions_row())
    return 0 if outcome.passed else 1


def run_ats_field_probe(
    *,
    probe_name: str,
    table_probe: str,
    url: str,
    required_field: str,
    limits: LimitsConfig,
    http_client: httpx.Client | None = None,
) -> ProbeOutcome:
    """Fetch an ATS board list once and report field names and counts without printing posting text."""
    try:
        payload = fetch_ats_json(url, limits=limits, http_client=http_client)
        summary = summarize_job_records(payload, required_field=required_field)
    except ProbeFetchError as exc:
        return ProbeOutcome(
            passed=False,
            summary=f"{probe_name} (error={exc})",
            table_probe=table_probe,
            table_result=f"FAIL ({exc})",
        )

    passed = summary.total_jobs > 0 and summary.with_field_non_empty == summary.total_jobs
    if summary.total_jobs == 0:
        table_result = "FAIL (0 jobs)"
    elif passed:
        table_result = f"YES ({summary.with_field_non_empty}/{summary.total_jobs} jobs)"
    elif summary.with_field_present > 0:
        table_result = f"PARTIAL ({summary.with_field_non_empty}/{summary.total_jobs} non-empty)"
    else:
        table_result = f"NO (0/{summary.total_jobs} jobs)"

    fields_csv = ",".join(summary.field_names)
    return ProbeOutcome(
        passed=passed,
        summary=(
            f"{probe_name} (jobs={summary.total_jobs}, present={summary.with_field_present}, "
            f"non_empty={summary.with_field_non_empty}, fields=[{fields_csv}])"
        ),
        table_probe=table_probe,
        table_result=table_result,
    )
