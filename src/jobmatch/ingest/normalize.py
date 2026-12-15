"""HTML-to-text conversion, whitespace normalisation, redaction, and content hashing."""

from __future__ import annotations

import hashlib
import html
import re
import unicodedata
from html.parser import HTMLParser

from jobmatch.models.posting import NormalizedPosting, RawPosting
from jobmatch.privacy.redact import redact_text

_HTML_TAG_RE = re.compile(
    r"</?(?:p|div|span|br|hr|ul|ol|li|h[1-6]|strong|b|em|i|u|s|a|"
    r"table|thead|tbody|tfoot|tr|td|th|section|article|header|footer|aside|main|nav|"
    r"pre|code|blockquote|script|style|noscript|html|head|body|meta|link|img|"
    r"dl|dt|dd|sub|sup|small|mark|abbr|cite|font|center|figure|figcaption|address)"
    r"(?:\s[^<>]*)?\s*/?>",
    re.IGNORECASE,
)

_PARAGRAPH_TAGS = frozenset(
    {
        "p",
        "div",
        "section",
        "article",
        "header",
        "footer",
        "aside",
        "main",
        "nav",
        "blockquote",
        "pre",
        "h1",
        "h2",
        "h3",
        "h4",
        "h5",
        "h6",
        "ul",
        "ol",
        "dl",
        "table",
        "hr",
    }
)
_LINE_BREAK_TAGS = frozenset({"br", "tr", "li", "dt", "dd"})
_CELL_TAGS = frozenset({"td", "th"})
_SKIP_TAGS = frozenset({"script", "style"})

_HORIZONTAL_WS_RE = re.compile(r"[ \t\f\v]+")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")
_ANY_WS_RE = re.compile(r"\s+")

_COMPANY_LEGAL_SUFFIX_RE = re.compile(
    r"(?:\s+(?:"
    r"private\s+limited|pvt\s+limited|pvt\s+ltd|p\s+ltd"
    r"|incorporated|inc"
    r"|limited|ltd"
    r"|llc|llp|lp|plc"
    r"|corporation|corp"
    r"|pte\s+ltd|pty\s+ltd|pte|pty|gmbh|sarl|sas|srl"
    r"|company|co"
    r"))+$"
)


class _TextExtractor(HTMLParser):
    """Strip HTML tags, preserve paragraph/list breaks, and drop script/style contents."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._parts: list[str] = []
        self._skip_depth = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        del attrs
        lowered = tag.lower()
        if lowered in _SKIP_TAGS:
            self._skip_depth += 1
            return
        if self._skip_depth > 0:
            return
        if lowered in _PARAGRAPH_TAGS:
            self._parts.append("\n\n")
        elif lowered == "br":
            self._parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        lowered = tag.lower()
        if lowered in _SKIP_TAGS:
            self._skip_depth = max(0, self._skip_depth - 1)
            return
        if self._skip_depth > 0:
            return
        if lowered in _PARAGRAPH_TAGS:
            self._parts.append("\n\n")
        elif lowered in _LINE_BREAK_TAGS and lowered != "br":
            self._parts.append("\n")
        elif lowered in _CELL_TAGS:
            self._parts.append(" ")

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        del attrs
        if self._skip_depth > 0:
            return
        lowered = tag.lower()
        if lowered == "hr":
            self._parts.append("\n\n")
        elif lowered == "br":
            self._parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self._skip_depth == 0:
            self._parts.append(data)

    def get_text(self) -> str:
        return "".join(self._parts)


def html_to_text(raw_html: str) -> str:
    """Convert raw, single-escaped, or double-escaped HTML into plain text."""
    if not raw_html:
        return ""

    current = raw_html.replace("\x00", "")
    # Greenhouse and some ATS feeds escape HTML once or twice (&amp;lt;p&amp;gt;).
    # Only unescape prior to parsing when no real HTML tags are visible yet, so
    # escaped code examples like &lt;script&gt; inside real HTML stay literal text.
    for _ in range(2):
        if _HTML_TAG_RE.search(current):
            break
        unescaped = html.unescape(current)
        if unescaped == current:
            break
        current = unescaped

    if not _HTML_TAG_RE.search(current):
        return current

    parser = _TextExtractor()
    parser.feed(current)
    parser.close()
    return parser.get_text()


def normalize_whitespace(text: str, *, preserve_newlines: bool = True) -> str:
    """Normalize Unicode, space characters, and line breaks."""
    if not text:
        return ""

    cleaned = unicodedata.normalize("NFC", text)
    cleaned = cleaned.replace("\x00", "")
    cleaned = cleaned.replace("\r\n", "\n").replace("\r", "\n")
    cleaned = cleaned.replace("\u00a0", " ").replace("\u2007", " ").replace("\u202f", " ")
    cleaned = cleaned.replace("\u200b", "").replace("\u200c", "").replace("\u200d", "").replace("\ufeff", "")

    if not preserve_newlines:
        return _ANY_WS_RE.sub(" ", cleaned).strip()

    lines = [_HORIZONTAL_WS_RE.sub(" ", line).strip() for line in cleaned.split("\n")]
    joined = "\n".join(lines)
    joined = _MULTI_NEWLINE_RE.sub("\n\n", joined)
    return joined.strip()


def normalize_company(company: str) -> str:
    """Produce a normalised company key for grouping and deduplication."""
    plain = normalize_whitespace(html_to_text(company), preserve_newlines=False)
    folded = unicodedata.normalize("NFKC", plain).casefold()
    # Collapse single-letter abbreviation dots (e.g. "l.l.c." -> "llc") while turning
    # domain/punctuation dots (e.g. "example.ai") into word separators.
    no_abbr_dots = re.sub(r"\b([a-z])\.([a-z])\.(?:([a-z])\.)?", r"\1\2\3", folded)
    tokens_only = re.sub(r"[^\w\s&+-]", " ", no_abbr_dots)
    collapsed = _ANY_WS_RE.sub(" ", tokens_only).strip()
    stripped = _COMPANY_LEGAL_SUFFIX_RE.sub("", collapsed).strip()
    return stripped or collapsed or folded


def _hash_part(value: str | None) -> str:
    if not value:
        return ""
    cleaned = value.replace("\x00", "")
    return _ANY_WS_RE.sub(" ", cleaned).strip()


def compute_content_hash(
    *,
    title: str,
    company: str,
    location: str | None,
    description: str,
    pay: str | None,
) -> bytes:
    """Compute sha256(title | company | location | description | pay) ignoring whitespace."""
    parts = (
        _hash_part(title),
        _hash_part(company),
        _hash_part(location),
        _hash_part(description),
        _hash_part(pay),
    )
    payload = "\x00".join(parts).encode("utf-8")
    return hashlib.sha256(payload).digest()


def normalize_posting(raw: RawPosting) -> NormalizedPosting:
    """Normalise, redact PII from, and hash a RawPosting."""
    title = normalize_whitespace(redact_text(html_to_text(raw.title)), preserve_newlines=False)
    if not title:
        raise ValueError("title must not be empty after normalisation")

    company = normalize_whitespace(redact_text(html_to_text(raw.company)), preserve_newlines=False)
    if not company:
        raise ValueError("company must not be empty after normalisation")

    company_norm = normalize_company(company)

    location_raw: str | None = None
    if raw.location is not None:
        loc_norm = normalize_whitespace(redact_text(html_to_text(raw.location)), preserve_newlines=False)
        location_raw = loc_norm or None

    desc_plain = normalize_whitespace(html_to_text(raw.description), preserve_newlines=True)
    description = normalize_whitespace(redact_text(desc_plain), preserve_newlines=True)

    pay: str | None = None
    if raw.pay is not None:
        pay_norm = normalize_whitespace(redact_text(html_to_text(raw.pay)), preserve_newlines=False)
        pay = pay_norm or None

    content_hash = compute_content_hash(
        title=title,
        company=company,
        location=location_raw,
        description=description,
        pay=pay,
    )

    return NormalizedPosting(
        external_id=raw.external_id,
        url=raw.url,
        apply_url=raw.apply_url,
        title=title,
        company=company,
        company_norm=company_norm,
        location_raw=location_raw,
        description=description,
        pay=pay,
        posted_at=raw.posted_at,
        source_kind=raw.source_kind,
        remote_type=raw.remote_type,
        content_hash=content_hash,
    )
