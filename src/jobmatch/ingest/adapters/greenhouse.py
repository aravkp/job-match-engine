"""Greenhouse Job Board API adapter."""

from __future__ import annotations

from urllib.parse import quote

from jobmatch.ingest.adapters.base import (
    AdapterPayloadError,
    BoardConfig,
    clean_block_text,
    clean_inline_text,
    dedupe_strings,
    parse_iso_datetime_utc,
)
from jobmatch.ingest.http import PoliteHttpClient
from jobmatch.models.posting import RawPosting

_GREENHOUSE_URL_TEMPLATE = "https://boards-api.greenhouse.io/v1/boards/{token}/jobs?content=true"


def _extract_location(job: dict[str, object]) -> str | None:
    loc_obj = job.get("location")
    if isinstance(loc_obj, dict):
        primary = clean_inline_text(loc_obj.get("name"))
        if primary is not None:
            return primary

    offices = job.get("offices")
    if isinstance(offices, list):
        office_locs: list[str | None] = []
        for office in offices:
            if not isinstance(office, dict):
                continue
            office_locs.append(clean_inline_text(office.get("location")) or clean_inline_text(office.get("name")))
        unique = dedupe_strings(office_locs)
        if unique:
            return "; ".join(unique)
    return None


class GreenhouseAdapter:
    """Fetch postings from the public Greenhouse Job Board list endpoint."""

    kind: str = "greenhouse"

    def fetch_board(self, board: BoardConfig, client: PoliteHttpClient) -> list[RawPosting]:
        """Fetch all postings for a Greenhouse board in a single list request."""
        client.claim_board(board.board_key)
        url = _GREENHOUSE_URL_TEMPLATE.format(token=quote(board.board_token, safe=""))
        payload = client.get_json(url)
        if not isinstance(payload, dict):
            raise AdapterPayloadError(f"Expected JSON object from Greenhouse board '{board.board_token}'")
        jobs = payload.get("jobs")
        if not isinstance(jobs, list):
            raise AdapterPayloadError(f"Expected 'jobs' list from Greenhouse board '{board.board_token}'")

        postings: list[RawPosting] = []
        for item in jobs:
            if not isinstance(item, dict):
                raise AdapterPayloadError(f"Expected job object in Greenhouse board '{board.board_token}'")

            raw_id = item.get("id")
            if raw_id is None or isinstance(raw_id, bool):
                raise AdapterPayloadError(f"Missing job 'id' in Greenhouse board '{board.board_token}'")
            external_id = str(raw_id).strip()

            raw_url = item.get("absolute_url")
            if not isinstance(raw_url, str) or not raw_url.strip():
                raise AdapterPayloadError(f"Missing 'absolute_url' for Greenhouse job '{external_id}'")

            title = clean_inline_text(item.get("title"))
            if title is None:
                raise AdapterPayloadError(f"Missing 'title' for Greenhouse job '{external_id}'")

            # docs/SOURCES.md: first_published is optional on list endpoints; never substitute updated_at.
            posted_at = parse_iso_datetime_utc(item.get("first_published"))

            postings.append(
                RawPosting(
                    external_id=external_id,
                    url=raw_url,
                    apply_url=None,
                    title=title,
                    company=board.name,
                    location=_extract_location(item),
                    description=clean_block_text(item.get("content")),
                    pay=None,
                    posted_at=posted_at,
                    source_kind="greenhouse",
                    remote_type=None,
                )
            )
        return postings
