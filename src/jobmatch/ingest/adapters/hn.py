"""Hacker News 'Who is hiring' Algolia API adapter."""

from __future__ import annotations

import re
from datetime import datetime
from urllib.parse import quote

from jobmatch.ingest.adapters.base import (
    AdapterPayloadError,
    BoardConfig,
    clean_block_text,
    dedupe_strings,
    parse_timestamp_utc,
)
from jobmatch.ingest.http import PoliteHttpClient
from jobmatch.models.posting import RawPosting
from jobmatch.privacy.redact import redact_text

_HN_SEARCH_URL = "https://hn.algolia.com/api/v1/search_by_date"
_HN_ITEM_URL_TEMPLATE = "https://hn.algolia.com/api/v1/items/{story_id}"
_HN_COMMENT_URL_TEMPLATE = "https://news.ycombinator.com/item?id={comment_id}"

_DEFAULT_AUTHOR_ALIASES = frozenset({"whoishiring", "who-is-hiring", "who_is_hiring"})
_SKIP_COMMENT_TEXTS = frozenset({"", "[deleted]", "[dead]"})
_URL_ONLY_RE = re.compile(r"^https?://\S+$", re.IGNORECASE)
_INLINE_URL_RE = re.compile(r"https?://\S+", re.IGNORECASE)
_BULLET_LINE_RE = re.compile(r"^\s*(?:[-*•]|(?:\d+[.)]))\s+(.+)$")
_ROLE_HEADER_RE = re.compile(r"^(?:open\s+)?(?:roles|positions|hiring(?:\s+for)?)\s*:\s*(.+)$", re.IGNORECASE)
_IS_HIRING_RE = re.compile(r"^(.{2,80}?)\s+is\s+hiring\b", re.IGNORECASE)

_ROLE_KEYWORD_RE = re.compile(
    r"\b(?:engineer|developer|scientist|designer|manager|analyst|architect|intern|"
    r"sre|devops|researcher|programmer|specialist|consultant|lead|director|"
    r"vp|head\s+of|cto|staff|principal|sdet|roles?|positions?)\b",
    re.IGNORECASE,
)
_LOCATION_KEYWORD_RE = re.compile(
    r"\b(?:remote|hybrid|on-?site|in-?person|worldwide|anywhere|relocation|"
    r"usa?|u\.s\.|uk|u\.k\.|eu|europe|emea|apac|latam|india|canada|germany|singapore|"
    r"bengaluru|bangalore|mumbai|hyderabad|pune|delhi|chennai|san\s+francisco|"
    r"new\s+york|nyc|sf|london|berlin|toronto|seattle|austin|boston)\b",
    re.IGNORECASE,
)
_META_SEGMENT_RE = re.compile(
    r"^(?:full[- ]?time|part[- ]?time|contract|freelance|internship|visa(?:\s+sponsorship)?|"
    r"h1b|no\s+recruiters?|onsite\s+only)$",
    re.IGNORECASE,
)
_CURRENCY_OR_PAY_RE = re.compile(r"(?:₹|\$|€|£|\b(?:USD|INR|EUR|GBP|CAD|AUD|SGD|LPA)\b)", re.IGNORECASE)
_CITY_REGION_RE = re.compile(r"^[A-Z][A-Za-z .'-]+,\s*[A-Z]{2,}(?:\s*/\s*.+)?$")


def _resolve_author_tag(board_token: str) -> str:
    cleaned = board_token.strip()
    if cleaned.lower() in _DEFAULT_AUTHOR_ALIASES:
        return "story,author_whoishiring"
    return f"story,author_{cleaned}"


def _extract_story_id(hit: dict[str, object]) -> str | None:
    for key in ("objectID", "story_id", "id"):
        raw = hit.get(key)
        if raw is not None and not isinstance(raw, bool):
            cleaned = str(raw).strip()
            if cleaned:
                return cleaned
    return None


def _hit_sort_key(hit: dict[str, object]) -> tuple[float, int]:
    dt: datetime | None = parse_timestamp_utc(hit.get("created_at_i"))
    if dt is None:
        dt = parse_timestamp_utc(hit.get("created_at"))
    ts = dt.timestamp() if dt is not None else 0.0
    sid = _extract_story_id(hit) or "0"
    num_id = int(sid) if sid.isdigit() else 0
    return (ts, num_id)


def _select_latest_hiring_story_id(payload: object, board_token: str) -> str | None:
    if not isinstance(payload, dict):
        raise AdapterPayloadError(f"Expected JSON object from Algolia search for '{board_token}'")
    hits = payload.get("hits")
    if not isinstance(hits, list):
        raise AdapterPayloadError(f"Expected 'hits' list from Algolia search for '{board_token}'")

    matching: list[dict[str, object]] = []
    for hit in hits:
        if not isinstance(hit, dict):
            continue
        title = hit.get("title")
        if not isinstance(title, str):
            continue
        if "who is hiring" in title.casefold() and _extract_story_id(hit) is not None:
            matching.append(hit)

    if not matching:
        return None
    latest = max(matching, key=_hit_sort_key)
    return _extract_story_id(latest)


def _split_role_items(segment: str) -> list[str]:
    cleaned = _INLINE_URL_RE.sub("", segment).strip(" .,:;-–—")
    if not cleaned:
        return []
    # Split on commas, semicolons, spaced slashes, or " and " without breaking "UI/UX" or "CI/CD".
    raw_parts = re.split(r"\s*[,;]\s*|\s+/\s+|\s+and\s+", cleaned)
    roles: list[str] = []
    for part in raw_parts:
        candidate = " ".join(part.split()).strip(" .,:;-–—")
        if candidate and not _URL_ONLY_RE.match(candidate):
            roles.append(candidate)
    return dedupe_strings(roles)


def _looks_like_location(segment: str) -> bool:
    if _ROLE_KEYWORD_RE.search(segment):
        return False
    return bool(_LOCATION_KEYWORD_RE.search(segment) or _CITY_REGION_RE.match(segment))


def _format_title_from_roles(roles: list[str], fallback: str) -> str:
    if not roles:
        return fallback
    joined = ", ".join(roles)
    if len(joined) <= 200:
        return joined
    kept: list[str] = []
    total = 0
    for role in roles:
        extra = len(role) + (2 if kept else 0)
        if total + extra > 170 and kept:
            break
        kept.append(role)
        total += extra
    remaining = len(roles) - len(kept)
    if remaining > 0:
        return f"{', '.join(kept)} (+{remaining} more)"
    return ", ".join(kept)


def _parse_hn_comment(redacted_text: str) -> tuple[str, str, str | None, str]:
    """Extract (company, title, location, description_with_roles) from a redacted HN comment."""
    lines = [line.strip() for line in redacted_text.splitlines() if line.strip()]
    first_line = lines[0] if lines else ""
    body_lines = lines[1:] if len(lines) > 1 else []

    company = ""
    roles: list[str] = []
    locations: list[str] = []
    fallback_role_segment: str | None = None

    if "|" in first_line:
        segments = [seg.strip() for seg in first_line.split("|") if seg.strip()]
        non_url_segments = [seg for seg in segments if not _URL_ONLY_RE.match(seg)]
        if non_url_segments:
            company = _INLINE_URL_RE.sub("", non_url_segments[0]).strip(" -–—,:;")
            for seg in non_url_segments[1:]:
                clean_seg = _INLINE_URL_RE.sub("", seg).strip(" -–—,:;")
                if not clean_seg:
                    continue
                if _META_SEGMENT_RE.match(clean_seg) or _CURRENCY_OR_PAY_RE.search(clean_seg):
                    continue
                if _looks_like_location(clean_seg):
                    locations.append(clean_seg)
                elif _ROLE_KEYWORD_RE.search(clean_seg):
                    roles.extend(_split_role_items(clean_seg))
                elif fallback_role_segment is None:
                    fallback_role_segment = clean_seg
                else:
                    locations.append(clean_seg)
    else:
        match = _IS_HIRING_RE.match(first_line)
        company = match.group(1).strip(" -–—,:;") if match else _INLINE_URL_RE.sub("", first_line).strip(" -–—,:;")[:80]

    for line in body_lines:
        header_match = _ROLE_HEADER_RE.match(line)
        if header_match:
            roles.extend(_split_role_items(header_match.group(1)))
            continue
        bullet_match = _BULLET_LINE_RE.match(line)
        if bullet_match:
            item = bullet_match.group(1).strip()
            if _ROLE_KEYWORD_RE.search(item) and len(item) <= 120:
                roles.extend(_split_role_items(item))

    if not roles and fallback_role_segment is not None:
        roles.extend(_split_role_items(fallback_role_segment))
    roles = dedupe_strings(roles)

    safe_company = company or "Unknown (Hacker News)"
    fallback_title = f"{safe_company} — Engineering Roles"
    title = _format_title_from_roles(roles, fallback_title)
    location = "; ".join(dedupe_strings(locations)) if locations else None

    if roles and not any(line.lower().startswith("roles:") for line in lines):
        description = f"Roles: {', '.join(roles)}\n\n{redacted_text}"
    else:
        description = redacted_text

    return safe_company, title, location, description


class HNAdapter:
    """Fetch postings from the latest Hacker News 'Who is hiring' thread via Algolia."""

    kind: str = "hn"

    def fetch_board(self, board: BoardConfig, client: PoliteHttpClient) -> list[RawPosting]:
        """Find the latest monthly 'Who is hiring' thread and convert top-level comments to RawPostings."""
        client.claim_board(board.board_key)
        search_payload = client.get_json(
            _HN_SEARCH_URL,
            params={"tags": _resolve_author_tag(board.board_token)},
        )
        story_id = _select_latest_hiring_story_id(search_payload, board.board_token)
        if story_id is None:
            return []

        item_url = _HN_ITEM_URL_TEMPLATE.format(story_id=quote(story_id, safe=""))
        thread_payload = client.get_json(item_url)
        if not isinstance(thread_payload, dict):
            raise AdapterPayloadError(f"Expected JSON object for HN thread '{story_id}'")
        children = thread_payload.get("children")
        if not isinstance(children, list):
            raise AdapterPayloadError(f"Expected 'children' list for HN thread '{story_id}'")

        postings: list[RawPosting] = []
        for comment in children:
            if not isinstance(comment, dict):
                raise AdapterPayloadError(f"Expected comment object in HN thread '{story_id}'")

            comment_type = comment.get("type")
            if comment_type is not None and comment_type != "comment":
                continue
            if comment.get("deleted") is True or comment.get("dead") is True:
                continue

            parent_id = comment.get("parent_id")
            if parent_id is not None and not isinstance(parent_id, bool) and str(parent_id).strip() != story_id:
                continue

            raw_id = comment.get("id")
            if raw_id is None or isinstance(raw_id, bool):
                raw_id = comment.get("objectID")
            if raw_id is None or isinstance(raw_id, bool):
                raise AdapterPayloadError(f"Missing comment 'id' in HN thread '{story_id}'")
            comment_id = str(raw_id).strip()
            if not comment_id:
                raise AdapterPayloadError(f"Blank comment 'id' in HN thread '{story_id}'")

            # Commenter username (`author`) is deliberately never read or stored.
            plain_text = clean_block_text(comment.get("text"))
            redacted = redact_text(plain_text).strip()
            if redacted.casefold() in _SKIP_COMMENT_TEXTS:
                continue

            company, title, location, description = _parse_hn_comment(redacted)
            posted_at = parse_timestamp_utc(comment.get("created_at"))
            if posted_at is None:
                posted_at = parse_timestamp_utc(comment.get("created_at_i"))

            postings.append(
                RawPosting(
                    external_id=comment_id,
                    url=_HN_COMMENT_URL_TEMPLATE.format(comment_id=comment_id),
                    apply_url=None,
                    title=title,
                    company=company,
                    location=location,
                    description=description,
                    pay=None,
                    posted_at=posted_at,
                    source_kind="hn",
                    remote_type=None,
                )
            )

        return postings
