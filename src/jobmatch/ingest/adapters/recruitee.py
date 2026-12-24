"""Recruitee public careers-site API adapter: one request returns every published offer with its full text."""

from __future__ import annotations

import re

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
from jobmatch.models.posting import RawPosting, RemoteType

# The token becomes part of the host name, so only a plain DNS label is accepted.
_SUBDOMAIN_RE = re.compile(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?")


def _location(offer: dict[str, object]) -> str | None:
    places: list[str | None] = []
    locations = offer.get("locations")
    for item in locations if isinstance(locations, list) else []:
        if isinstance(item, dict):
            parts = dedupe_strings([clean_inline_text(item.get("city")), clean_inline_text(item.get("country"))])
            places.append(", ".join(parts))
    return "; ".join(dedupe_strings(places)) or clean_inline_text(offer.get("location"))


def _remote_type(offer: dict[str, object]) -> RemoteType | None:
    if offer.get("hybrid") is True:
        return "hybrid"
    if offer.get("remote") is True:
        return "remote"
    return "onsite" if offer.get("on_site") is True else None


def _number(value: object) -> object:
    """Recruitee sends salary bounds as strings."""
    if isinstance(value, str):
        try:
            return float(value)
        except ValueError:
            return None
    return value


def _pay(value: object) -> str | None:
    if not isinstance(value, dict):
        return None
    return format_salary_range(
        currency=value.get("currency"),
        min_value=_number(value.get("min")),
        max_value=_number(value.get("max")),
        interval=value.get("period"),
    )


class RecruiteeAdapter:
    """Fetch published offers from one Recruitee careers site."""

    kind: str = "recruitee"

    def fetch_board(self, board: BoardConfig, client: PoliteHttpClient) -> list[RawPosting]:
        """Fetch every published offer of one company."""
        client.claim_board(board.board_key)
        token = board.board_token.lower()
        if _SUBDOMAIN_RE.fullmatch(token) is None:
            raise AdapterPayloadError("Recruitee token must be the plain subdomain of the careers site")
        payload = client.get_json(f"https://{token}.recruitee.com/api/offers/")
        offers = payload.get("offers") if isinstance(payload, dict) else None
        if not isinstance(offers, list):
            raise AdapterPayloadError(f"Expected 'offers' list from Recruitee board '{token}'")

        postings: list[RawPosting] = []
        for offer in offers:
            if not isinstance(offer, dict):
                raise AdapterPayloadError(f"Expected offer object in Recruitee board '{token}'")
            if offer.get("status") not in (None, "published"):
                continue
            title = clean_inline_text(offer.get("title"))
            url = clean_inline_text(offer.get("careers_url"))
            offer_id = offer.get("id")
            if title is None or url is None or isinstance(offer_id, bool) or not isinstance(offer_id, int | str):
                raise AdapterPayloadError(f"Missing 'id', 'title' or 'careers_url' in Recruitee board '{token}'")
            published = offer.get("published_at")
            blocks = [clean_block_text(offer.get("description")), clean_block_text(offer.get("requirements"))]
            postings.append(
                RawPosting(
                    external_id=str(offer_id),
                    url=url,
                    apply_url=clean_inline_text(offer.get("careers_apply_url")),
                    title=title,
                    company=board.name,
                    location=_location(offer),
                    description="\n\n".join(block for block in blocks if block),
                    pay=_pay(offer.get("salary")),
                    # "2026-12-08 09:00:31 UTC"
                    posted_at=parse_iso_datetime_utc(
                        published.replace(" UTC", "+00:00") if isinstance(published, str) else None
                    ),
                    source_kind="recruitee",
                    remote_type=_remote_type(offer),
                )
            )
        return postings
