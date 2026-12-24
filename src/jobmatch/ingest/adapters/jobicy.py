"""Jobicy public remote-jobs API adapter.

The board token is Jobicy's region filter, such as `apac`, which also returns jobs open to anywhere. The API covers the
last 7 days. Its terms ask for a credit and for every link, Apply included, to go to the Jobicy page.
"""

from __future__ import annotations

from jobmatch.ingest.adapters.base import (
    AdapterPayloadError,
    BoardConfig,
    clean_block_text,
    clean_inline_text,
    dedupe_strings,
    format_salary_range,
    parse_iso_datetime_utc,
)
from jobmatch.ingest.http import PoliteHttpClient
from jobmatch.models.posting import RawPosting

_JOBS_URL = "https://jobicy.com/api/jobs"
_PAGE_SIZE = 100
_MAX_PAGES = 10


def _location(value: object) -> str:
    places = dedupe_strings(value.split(",")) if isinstance(value, str) else []
    return f"Remote - {', '.join(places)}" if places else "Remote"


class JobicyAdapter:
    """Fetch the last week of remote jobs for one Jobicy region."""

    kind: str = "jobicy"

    def fetch_board(self, board: BoardConfig, client: PoliteHttpClient) -> list[RawPosting]:
        """Page through one region's jobs with the API's cursor."""
        client.claim_board(board.board_key)
        params: dict[str, str | int | float] = {"count": _PAGE_SIZE, "geo": board.board_token}
        postings: list[RawPosting] = []
        for _ in range(_MAX_PAGES):
            payload = client.get_json(_JOBS_URL, params=params)
            jobs = payload.get("jobs") if isinstance(payload, dict) else None
            if not isinstance(payload, dict) or not isinstance(jobs, list):
                raise AdapterPayloadError(f"Expected 'jobs' list from Jobicy region '{board.board_token}'")
            postings.extend(self._to_posting(job, board) for job in jobs)
            cursor = payload.get("nextCursor")
            if payload.get("hasMore") is not True or not isinstance(cursor, str) or not jobs:
                break
            params["cursor"] = cursor
        return postings

    def _to_posting(self, job: object, board: BoardConfig) -> RawPosting:
        if not isinstance(job, dict):
            raise AdapterPayloadError(f"Expected job object in Jobicy region '{board.board_token}'")
        title = clean_inline_text(job.get("jobTitle"))
        company = clean_inline_text(job.get("companyName"))
        url = clean_inline_text(job.get("url"))
        job_id = job.get("id")
        if title is None or company is None or url is None or isinstance(job_id, bool) or not isinstance(job_id, int):
            raise AdapterPayloadError(f"Missing job fields in Jobicy region '{board.board_token}'")
        return RawPosting(
            external_id=str(job_id),
            url=url,
            apply_url=url,
            title=title,
            company=company,
            location=_location(job.get("jobGeo")),
            description=clean_block_text(job.get("jobDescription")),
            pay=format_salary_range(
                currency=job.get("salaryCurrency"),
                min_value=job.get("salaryMin"),
                max_value=job.get("salaryMax"),
                interval=job.get("salaryPeriod"),
            ),
            posted_at=parse_iso_datetime_utc(job.get("pubDate")),
            source_kind="jobicy",
            remote_type="remote",
        )
