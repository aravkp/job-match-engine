"""SmartRecruiters public Posting API adapter.

The list has no descriptions, so each posting costs one more request. To keep that small, the list is limited to one
country (`country` on the board) and to postings recent enough to be kept, and is capped.
"""

from __future__ import annotations

from urllib.parse import quote

from jobmatch.ingest.adapters.base import (
    AdapterPayloadError,
    BoardConfig,
    clean_block_text,
    clean_inline_text,
    dedupe_strings,
    format_salary_range,
    parse_iso_datetime_utc,
)
from jobmatch.ingest.http import HttpStatusError, PoliteHttpClient
from jobmatch.logging import log_event
from jobmatch.models.posting import RawPosting, RemoteType

_LIST_URL_TEMPLATE = "https://api.smartrecruiters.com/v1/companies/{token}/postings"
_PAGE_SIZE = 100
MAX_POSTINGS_PER_BOARD = 400
_SECTION_ORDER = ("jobDescription", "qualifications", "additionalInformation", "companyDescription")
_GONE_STATUSES = frozenset({404, 410})


def _location(value: object) -> str | None:
    """City and country name. The region is a bare code ("KA") that the location rules cannot read."""
    if not isinstance(value, dict):
        return None
    full = clean_inline_text(value.get("fullLocation"))
    country = clean_inline_text(full.rsplit(",", 1)[-1]) if full else None
    parts = dedupe_strings([clean_inline_text(value.get("city")), country])
    return ", ".join(parts) or None


def _remote_type(value: object) -> RemoteType | None:
    """Only a true flag says anything: both flags are false by default, so false does not mean on-site."""
    if not isinstance(value, dict):
        return None
    if value.get("hybrid") is True:
        return "hybrid"
    if value.get("remote") is True:
        return "remote"
    return None


def _description(detail: dict[str, object]) -> str:
    job_ad = detail.get("jobAd")
    sections = job_ad.get("sections") if isinstance(job_ad, dict) else None
    if not isinstance(sections, dict):
        return ""
    blocks: list[str] = []
    for key in _SECTION_ORDER:
        section = sections.get(key)
        if not isinstance(section, dict):
            continue
        text = clean_block_text(section.get("text"))
        if text:
            title = clean_inline_text(section.get("title"))
            blocks.append(f"{title}\n{text}" if title else text)
    return "\n\n".join(blocks)


def _pay(value: object) -> str | None:
    if not isinstance(value, dict):
        return None
    return format_salary_range(
        currency=value.get("currency"),
        min_value=value.get("min"),
        max_value=value.get("max"),
        interval=value.get("period"),
    )


class SmartRecruitersAdapter:
    """Fetch recent public postings of one SmartRecruiters company."""

    kind: str = "smartrecruiters"

    def fetch_board(self, board: BoardConfig, client: PoliteHttpClient) -> list[RawPosting]:
        """List one company's recent postings, then read each posting's text."""
        client.claim_board(board.board_key)
        list_url = _LIST_URL_TEMPLATE.format(token=quote(board.board_token, safe=""))
        postings: list[RawPosting] = []
        for job_id in self._list_ids(board, client, list_url):
            try:
                detail = client.get_json(f"{list_url}/{quote(job_id, safe='')}")
            except HttpStatusError as exc:
                if exc.status_code in _GONE_STATUSES:  # closed between the list and this request
                    continue
                raise
            if not isinstance(detail, dict):
                raise AdapterPayloadError(f"Expected JSON object for SmartRecruiters job '{job_id}'")
            if detail.get("active") is False:
                continue
            postings.append(self._to_posting(board, job_id, detail))
        return postings

    def _list_ids(self, board: BoardConfig, client: PoliteHttpClient, list_url: str) -> list[str]:
        params: dict[str, str | int | float] = {"limit": _PAGE_SIZE}
        if board.country is not None:
            params["country"] = board.country
        released_after = client.oldest_allowed_posting()
        if released_after is not None:
            params["releasedAfter"] = released_after.strftime("%Y-%m-%dT%H:%M:%S.000Z")

        ids: dict[str, None] = {}
        offset = 0
        while True:
            payload = client.get_json(list_url, params={**params, "offset": offset})
            content = payload.get("content") if isinstance(payload, dict) else None
            total = payload.get("totalFound") if isinstance(payload, dict) else None
            if not isinstance(content, list) or isinstance(total, bool) or not isinstance(total, int):
                raise AdapterPayloadError(f"Unexpected list from SmartRecruiters board '{board.board_token}'")
            for item in content:
                raw_id = item.get("id") if isinstance(item, dict) else None
                if not isinstance(raw_id, str) or not raw_id.strip():
                    raise AdapterPayloadError(f"Missing 'id' in SmartRecruiters board '{board.board_token}'")
                if item.get("visibility") in (None, "PUBLIC"):
                    ids[raw_id.strip()] = None
            offset += len(content)
            if len(ids) >= MAX_POSTINGS_PER_BOARD:
                log_event("ingest.board.capped", board_token=board.board_token, total=total, cap=MAX_POSTINGS_PER_BOARD)
                return list(ids)[:MAX_POSTINGS_PER_BOARD]
            if not content or offset >= total:
                return list(ids)

    def _to_posting(self, board: BoardConfig, job_id: str, detail: dict[str, object]) -> RawPosting:
        title = clean_inline_text(detail.get("name"))
        url = clean_inline_text(detail.get("postingUrl"))
        if title is None or url is None:
            raise AdapterPayloadError(f"Missing 'name' or 'postingUrl' for SmartRecruiters job '{job_id}'")
        return RawPosting(
            external_id=job_id,
            url=url,
            apply_url=clean_inline_text(detail.get("applyUrl")),
            title=title,
            company=board.name,
            location=_location(detail.get("location")),
            description=_description(detail),
            pay=_pay(detail.get("compensation")),
            posted_at=parse_iso_datetime_utc(detail.get("releasedDate")),
            source_kind="smartrecruiters",
            remote_type=_remote_type(detail.get("location")),
        )
