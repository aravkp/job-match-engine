"""Job detail and side-by-side comparison routes (GET /v1/jobs/{id}, POST /v1/jobs/compare)."""

from __future__ import annotations

from datetime import datetime
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, Path
from psycopg import Connection
from psycopg.rows import TupleRow
from psycopg_pool import ConnectionPool

from jobmatch.api.auth import AuthenticatedUser, require_authenticated_user
from jobmatch.api.errors import ApiError
from jobmatch.api.runtime import get_pool
from jobmatch.api.schemas import CompareJobsRequest, CompareJobsResponse, JobDetail
from jobmatch.db.sql import get_query
from jobmatch.models.extraction import Seniority, VisaSponsorship
from jobmatch.models.posting import RemoteType

router = APIRouter(prefix="/v1/jobs", tags=["jobs"])

_SENIORITY_MAP: dict[str, Seniority] = {
    "intern": "intern",
    "entry": "entry",
    "mid": "mid",
    "senior": "senior",
    "staff_plus": "staff_plus",
    "manager": "manager",
}
_REMOTE_TYPE_MAP: dict[str, RemoteType] = {
    "remote": "remote",
    "hybrid": "hybrid",
    "onsite": "onsite",
}
_VISA_MAP: dict[str, VisaSponsorship] = {
    "yes": "yes",
    "no": "no",
}


def _opt_str(value: object) -> str | None:
    return str(value) if value is not None else None


def _opt_int(value: object) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"Expected int | None, got {type(value).__name__}")
    return value


def _opt_datetime(value: object) -> datetime | None:
    if value is None:
        return None
    if not isinstance(value, datetime):
        raise TypeError(f"Expected datetime | None, got {type(value).__name__}")
    return value


def _req_datetime(value: object) -> datetime:
    if not isinstance(value, datetime):
        raise TypeError(f"Expected datetime, got {type(value).__name__}")
    return value


def _opt_str_list(value: object) -> list[str] | None:
    if value is None:
        return None
    if not isinstance(value, list):
        raise TypeError(f"Expected list | None, got {type(value).__name__}")
    return [str(item) for item in value]


def _posting_status(value: object) -> Literal["active", "expired"]:
    if value == "active":
        return "active"
    if value == "expired":
        return "expired"
    raise ValueError(f"Unexpected posting status: {value!r}")


def _opt_seniority(value: object) -> Seniority | None:
    if value is None:
        return None
    if isinstance(value, str) and value in _SENIORITY_MAP:
        return _SENIORITY_MAP[value]
    raise ValueError(f"Unexpected seniority value: {value!r}")


def _opt_remote_type(value: object) -> RemoteType | None:
    if value is None:
        return None
    if isinstance(value, str) and value in _REMOTE_TYPE_MAP:
        return _REMOTE_TYPE_MAP[value]
    raise ValueError(f"Unexpected remote_type value: {value!r}")


def _opt_visa(value: object) -> VisaSponsorship | None:
    if value is None:
        return None
    if isinstance(value, str) and value in _VISA_MAP:
        return _VISA_MAP[value]
    raise ValueError(f"Unexpected visa_sponsorship value: {value!r}")


def _row_to_job_detail(row: tuple[object, ...]) -> JobDetail:
    raw_skills = _opt_str_list(row[25])
    return JobDetail(
        posting_id=int(str(row[0])),
        title=str(row[1]),
        company=str(row[2]),
        location=_opt_str(row[3]),
        source_url=str(row[4]),
        apply_url=_opt_str(row[5]),
        source_kind=str(row[6]),
        source_name=str(row[7]),
        status=_posting_status(row[8]),
        canonical_id=_opt_int(row[9]),
        posted_at=_opt_datetime(row[10]),
        first_seen_at=_req_datetime(row[11]),
        last_seen_at=_req_datetime(row[12]),
        description=str(row[13]),
        title_norm=_opt_str(row[14]),
        role_family=_opt_str(row[15]),
        seniority=_opt_seniority(row[16]),
        min_years=_opt_int(row[17]),
        remote_type=_opt_remote_type(row[18]),
        countries=_opt_str_list(row[19]),
        cities=_opt_str_list(row[20]),
        eligible_countries=_opt_str_list(row[21]),
        salary_min_inr=_opt_int(row[22]),
        salary_max_inr=_opt_int(row[23]),
        visa_sponsorship=_opt_visa(row[24]),
        skills=raw_skills if raw_skills is not None else [],
    )


def fetch_job_detail(
    pool: ConnectionPool[Connection[TupleRow]],
    job_id: int,
) -> JobDetail:
    """Fetch stored fields and description for a single job posting or raise 404 ApiError."""
    with pool.connection() as conn:
        row = conn.execute(
            get_query("get_job_detail", "api.sql"),
            {"posting_id": job_id},
        ).fetchone()
    if row is None:
        raise ApiError(
            status_code=404,
            code="job_not_found",
            message=f"Job {job_id} not found.",
        )
    return _row_to_job_detail(row)


@router.get("/{job_id}", response_model=JobDetail)
def get_job(
    job_id: Annotated[int, Path(gt=0)],
    user: Annotated[AuthenticatedUser, Depends(require_authenticated_user)],
    pool: Annotated[ConnectionPool[Connection[TupleRow]], Depends(get_pool)],
) -> JobDetail:
    """Fetch stored fields and description for a single job posting."""
    del user
    return fetch_job_detail(pool, job_id)


@router.post("/compare", response_model=CompareJobsResponse)
def compare_jobs(
    body: CompareJobsRequest,
    user: Annotated[AuthenticatedUser, Depends(require_authenticated_user)],
    pool: Annotated[ConnectionPool[Connection[TupleRow]], Depends(get_pool)],
) -> CompareJobsResponse:
    """Return 2 to 4 job postings side by side in the requested order."""
    del user
    with pool.connection() as conn:
        rows = conn.execute(
            get_query("get_jobs_by_ids_for_compare", "api.sql"),
            {"posting_ids": body.ids},
        ).fetchall()

    by_id: dict[int, JobDetail] = {}
    for row in rows:
        detail = _row_to_job_detail(row)
        by_id[detail.posting_id] = detail

    missing = [job_id for job_id in body.ids if job_id not in by_id]
    if missing:
        missing_str = ", ".join(str(job_id) for job_id in missing)
        raise ApiError(
            status_code=404,
            code="job_not_found",
            message=f"Jobs not found: {missing_str}",
        )

    return CompareJobsResponse(jobs=[by_id[job_id] for job_id in body.ids])
