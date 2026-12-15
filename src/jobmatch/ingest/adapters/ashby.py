"""Ashby public job posting API adapter."""

from __future__ import annotations

from urllib.parse import quote, urlsplit

from jobmatch.ingest.adapters.base import (
    AdapterPayloadError,
    BoardConfig,
    clean_block_text,
    clean_inline_text,
    dedupe_strings,
    format_salary_range,
    map_workplace_type,
    parse_iso_datetime_utc,
)
from jobmatch.ingest.http import PoliteHttpClient
from jobmatch.models.posting import RawPosting

_ASHBY_URL_TEMPLATE = "https://api.ashbyhq.com/posting-api/job-board/{token}?includeCompensation=true"
ASHBY_TIMEOUT_SECONDS = 120.0


def _extract_id(job: dict[str, object], job_url: str, board_token: str) -> str:
    raw_id = job.get("id")
    if raw_id is not None and not isinstance(raw_id, bool):
        cleaned = str(raw_id).strip()
        if cleaned:
            return cleaned

    path = urlsplit(job_url).path.rstrip("/")
    segment = path.rsplit("/", 1)[-1].strip() if path else ""
    if not segment:
        raise AdapterPayloadError(f"Unable to derive external_id from Ashby jobUrl in board '{board_token}'")
    return segment


def _format_postal_address(address_obj: object) -> str | None:
    if not isinstance(address_obj, dict):
        return None
    postal = address_obj.get("postalAddress")
    if not isinstance(postal, dict):
        return None
    parts = [
        clean_inline_text(postal.get("addressLocality")),
        clean_inline_text(postal.get("addressRegion")),
        clean_inline_text(postal.get("addressCountry")),
    ]
    non_empty = [part for part in parts if part is not None]
    return ", ".join(non_empty) if non_empty else None


def _extract_locations(job: dict[str, object]) -> str | None:
    locations: list[str | None] = []
    primary = _format_postal_address(job.get("address")) or clean_inline_text(job.get("location"))
    locations.append(primary)

    secondary = job.get("secondaryLocations")
    if isinstance(secondary, list):
        for entry in secondary:
            if not isinstance(entry, dict):
                continue
            loc = _format_postal_address(entry.get("address")) or clean_inline_text(entry.get("location"))
            locations.append(loc)

    unique = dedupe_strings(locations)
    return "; ".join(unique) if unique else None


def _extract_salary_pay(job: dict[str, object]) -> str | None:
    comp = job.get("compensation")
    if not isinstance(comp, dict):
        return None
    tiers = comp.get("compensationTiers")
    if not isinstance(tiers, list):
        return None

    salary_parts: list[str | None] = []
    for tier in tiers:
        if not isinstance(tier, dict):
            continue
        components = tier.get("components")
        if not isinstance(components, list):
            continue
        for component in components:
            if not isinstance(component, dict):
                continue
            comp_type = component.get("compensationType")
            if not isinstance(comp_type, str) or comp_type.strip() != "Salary":
                continue
            formatted = format_salary_range(
                currency=component.get("currencyCode"),
                min_value=component.get("minValue"),
                max_value=component.get("maxValue"),
                interval=component.get("interval"),
            )
            if formatted is None:
                formatted = clean_inline_text(component.get("summary"))
            salary_parts.append(formatted)

    unique = dedupe_strings(salary_parts)
    return "; ".join(unique) if unique else None


class AshbyAdapter:
    """Fetch postings from the public Ashby job board API."""

    kind: str = "ashby"

    def __init__(self, *, timeout_seconds: float = ASHBY_TIMEOUT_SECONDS) -> None:
        self._timeout_seconds = timeout_seconds

    def fetch_board(self, board: BoardConfig, client: PoliteHttpClient) -> list[RawPosting]:
        """Fetch all listed postings for an Ashby board using a generous timeout for large boards."""
        client.claim_board(board.board_key)
        url = _ASHBY_URL_TEMPLATE.format(token=quote(board.board_token, safe=""))
        payload = client.get_json(url, timeout=self._timeout_seconds)
        if not isinstance(payload, dict):
            raise AdapterPayloadError(f"Expected JSON object from Ashby board '{board.board_token}'")
        jobs = payload.get("jobs")
        if not isinstance(jobs, list):
            raise AdapterPayloadError(f"Expected 'jobs' list from Ashby board '{board.board_token}'")

        postings: list[RawPosting] = []
        for item in jobs:
            if not isinstance(item, dict):
                raise AdapterPayloadError(f"Expected job object in Ashby board '{board.board_token}'")

            # Unlisted Ashby postings are direct-link only and must not be indexed.
            if item.get("isListed") is False:
                continue

            raw_job_url = item.get("jobUrl")
            if not isinstance(raw_job_url, str) or not raw_job_url.strip():
                raise AdapterPayloadError(f"Missing 'jobUrl' in Ashby board '{board.board_token}'")
            job_url = raw_job_url.strip()

            external_id = _extract_id(item, job_url, board.board_token)
            title = clean_inline_text(item.get("title"))
            if title is None:
                raise AdapterPayloadError(f"Missing 'title' for Ashby job '{external_id}'")

            description = clean_block_text(item.get("descriptionHtml"))
            if not description:
                description = clean_block_text(item.get("descriptionPlain"))

            # Never infer remote_type from isRemote: Ashby sets isRemote=true for Hybrid jobs too.
            remote_type = map_workplace_type(item.get("workplaceType"))

            postings.append(
                RawPosting(
                    external_id=external_id,
                    url=job_url,
                    apply_url=clean_inline_text(item.get("applyUrl")),
                    title=title,
                    company=board.name,
                    location=_extract_locations(item),
                    description=description,
                    pay=_extract_salary_pay(item),
                    posted_at=parse_iso_datetime_utc(item.get("publishedAt")),
                    source_kind="ashby",
                    remote_type=remote_type,
                )
            )
        return postings
