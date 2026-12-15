"""Lever Postings API adapter."""

from __future__ import annotations

from urllib.parse import quote

from jobmatch.ingest.adapters.base import (
    AdapterPayloadError,
    BoardConfig,
    clean_block_text,
    clean_inline_text,
    dedupe_strings,
    format_salary_range,
    map_workplace_type,
    parse_timestamp_utc,
)
from jobmatch.ingest.http import PoliteHttpClient
from jobmatch.models.posting import RawPosting

_LEVER_GLOBAL_HOST = "api.lever.co"
_LEVER_EU_HOST = "api.eu.lever.co"
_LEVER_URL_TEMPLATE = "https://{host}/v0/postings/{site}"
DEFAULT_LEVER_PAGE_SIZE = 100


def _extract_location(job: dict[str, object]) -> str | None:
    categories = job.get("categories")
    raw_locs: list[str | None] = []
    if isinstance(categories, dict):
        all_locations = categories.get("allLocations")
        if isinstance(all_locations, list):
            for loc in all_locations:
                raw_locs.append(clean_inline_text(loc))
        if not any(raw_locs):
            raw_locs.append(clean_inline_text(categories.get("location")))

    unique = dedupe_strings(raw_locs)
    country = clean_inline_text(job.get("country"))

    if not unique:
        return country
    if len(unique) == 1 and country is not None:
        parts = [part.strip().casefold() for part in unique[0].split(",")]
        if country.casefold() not in parts:
            return f"{unique[0]}, {country}"
    return "; ".join(unique)


def _extract_description(job: dict[str, object]) -> str:
    sections: list[str] = []

    desc = clean_block_text(job.get("description"))
    if not desc:
        desc = clean_block_text(job.get("descriptionPlain"))
    if desc:
        sections.append(desc)

    lists_obj = job.get("lists")
    if isinstance(lists_obj, list):
        for entry in lists_obj:
            if not isinstance(entry, dict):
                continue
            heading = clean_inline_text(entry.get("text"))
            content = clean_block_text(entry.get("content"))
            if heading and content:
                sections.append(f"{heading}\n{content}")
            elif heading:
                sections.append(heading)
            elif content:
                sections.append(content)

    additional = clean_block_text(job.get("additional"))
    if not additional:
        additional = clean_block_text(job.get("additionalPlain"))
    if additional:
        sections.append(additional)

    return "\n\n".join(sections)


def _extract_salary_pay(job: dict[str, object]) -> str | None:
    salary_range = job.get("salaryRange")
    if not isinstance(salary_range, dict):
        return None
    return format_salary_range(
        currency=salary_range.get("currency"),
        min_value=salary_range.get("min"),
        max_value=salary_range.get("max"),
        interval=salary_range.get("interval"),
    )


class LeverAdapter:
    """Fetch postings from the public Lever Postings API (global and EU hosts)."""

    kind: str = "lever"

    def __init__(self, *, page_size: int = DEFAULT_LEVER_PAGE_SIZE) -> None:
        if page_size <= 0:
            raise ValueError("page_size must be > 0")
        self._page_size = page_size

    def fetch_board(self, board: BoardConfig, client: PoliteHttpClient) -> list[RawPosting]:
        """Fetch all paginated postings for a Lever board using skip/limit."""
        client.claim_board(board.board_key)
        host = _LEVER_EU_HOST if board.region == "eu" else _LEVER_GLOBAL_HOST
        url = _LEVER_URL_TEMPLATE.format(host=host, site=quote(board.board_token, safe=""))

        postings: list[RawPosting] = []
        skip = 0

        while True:
            payload = client.get_json(
                url,
                params={"mode": "json", "skip": skip, "limit": self._page_size},
            )
            if not isinstance(payload, list):
                raise AdapterPayloadError(f"Expected JSON array from Lever board '{board.board_token}'")
            if not payload:
                break

            for item in payload:
                if not isinstance(item, dict):
                    raise AdapterPayloadError(f"Expected posting object in Lever board '{board.board_token}'")

                raw_id = item.get("id")
                if raw_id is None or isinstance(raw_id, bool):
                    raise AdapterPayloadError(f"Missing posting 'id' in Lever board '{board.board_token}'")
                external_id = str(raw_id).strip()

                raw_url = item.get("hostedUrl")
                if not isinstance(raw_url, str) or not raw_url.strip():
                    raise AdapterPayloadError(f"Missing 'hostedUrl' for Lever posting '{external_id}'")

                title = clean_inline_text(item.get("text"))
                if title is None:
                    raise AdapterPayloadError(f"Missing 'text' title for Lever posting '{external_id}'")

                postings.append(
                    RawPosting(
                        external_id=external_id,
                        url=raw_url,
                        apply_url=clean_inline_text(item.get("applyUrl")),
                        title=title,
                        company=board.name,
                        location=_extract_location(item),
                        description=_extract_description(item),
                        pay=_extract_salary_pay(item),
                        posted_at=parse_timestamp_utc(item.get("createdAt")),
                        source_kind="lever",
                        remote_type=map_workplace_type(item.get("workplaceType")),
                    )
                )

            if len(payload) < self._page_size:
                break
            skip += len(payload)

        return postings
