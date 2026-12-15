"""Pattern-based PII redaction for posting descriptions and chat messages.

Runs at ingestion before posting text is stored and on chat text before it is
stored or sent to an LLM. Pattern-based by design: misses things such as
personal names, as documented in docs/PRIVACY.md.
"""

from __future__ import annotations

import re

REDACTED_EMAIL = "[email]"
REDACTED_PHONE = "[phone]"
REDACTED_PROFILE = "[profile]"
REDACTED_AADHAAR = "[aadhaar]"
REDACTED_PAN = "[pan]"

_EMAIL_RE = re.compile(
    r"(?i)(?:mailto:)?(?<![A-Za-z0-9._%+-])"
    r"[A-Za-z0-9_][A-Za-z0-9._%+-]*@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+"
    r"(?![A-Za-z0-9_%+-]|\.[A-Za-z0-9])"
)

_OBFUSCATED_EMAIL_RE = re.compile(
    r"(?i)(?<![A-Za-z0-9._%+-])"
    r"[A-Za-z0-9_][A-Za-z0-9._%+-]*\s*(?:\[at\]|\(at\))\s*"
    r"[A-Za-z0-9-]+(?:\s*(?:\[dot\]|\(dot\)|\.)\s*[A-Za-z0-9-]+)+"
    r"(?![A-Za-z0-9_%+-]|\.[A-Za-z0-9])"
)

_TEL_LINK_RE = re.compile(r"(?i)(?<![A-Za-z0-9])tel:\+?[0-9][0-9 .()-]{6,18}[0-9]")

_WHATSAPP_URL_RE = re.compile(r"(?i)(?<![A-Za-z0-9.-])(?:https?://)?(?:www\.)?wa\.me/\d{7,15}/?(?:\?[^\s<>\"')\]]*)?")

_PROFILE_URL_RE = re.compile(
    r"(?i)(?<![A-Za-z0-9.-])(?:https?://)?(?:"
    # LinkedIn personal profiles (/in/ or /pub/, excluding /company/ and /jobs/)
    r"(?:[a-z]{2,3}\.)?linkedin\.com/(?:in|pub)/(?:[A-Za-z0-9%_-]|\.(?=[A-Za-z0-9%_-]))+"
    r"(?:/(?:[A-Za-z0-9%_-]|\.(?=[A-Za-z0-9%_-]))+)*/?(?:\?[^\s<>\"')\]]*)?"
    # GitHub / GitLab / Bitbucket single-segment user profiles (repos with 2+ segments survive)
    r"|(?:www\.)?(?:github\.com|gitlab\.com|bitbucket\.org)/"
    r"(?!orgs/|topics/|explore|features|pricing|enterprise|about|careers|jobs|marketplace|sponsors|settings|login|signup|trending|collections|events|security|solutions|team|customers|resources|blog|docs|contact|terms|privacy|site/)"
    r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,38})(?:\?[^\s<>\"')\]]*)?(?:/(?![A-Za-z0-9._~-])|(?![A-Za-z0-9/-]))"
    # X / Twitter user profiles (single segment)
    r"|(?:www\.|mobile\.)?(?:twitter\.com|x\.com)/"
    r"(?!search|explore|i/|intent/|hashtag|home|notifications|messages|settings|tos|privacy|jobs|careers)"
    r"[A-Za-z0-9_]{1,30}(?:\?[^\s<>\"')\]]*)?(?:/(?![A-Za-z0-9._~-])|(?![A-Za-z0-9_/-]))"
    # Stack Overflow user profiles
    r"|(?:www\.)?stackoverflow\.com/users/\d+(?:/(?:[A-Za-z0-9_-]|\.(?=[A-Za-z0-9_-]))+)?/?(?:\?[^\s<>\"')\]]*)?"
    # Kaggle user profiles
    r"|(?:www\.)?kaggle\.com/"
    r"(?!datasets|competitions|code|learn|models|discussions|docs|terms|privacy)"
    r"[A-Za-z0-9_-]+(?:\?[^\s<>\"')\]]*)?(?:/(?![A-Za-z0-9._~-])|(?![A-Za-z0-9_/-]))"
    # LeetCode, HackerRank, Codeforces user profiles
    r"|(?:www\.)?leetcode\.com/(?:u/)?"
    r"(?!problems|contest|discuss|explore|studyplan|company|jobs|careers)"
    r"[A-Za-z0-9_-]+(?:\?[^\s<>\"')\]]*)?(?:/(?![A-Za-z0-9._~-])|(?![A-Za-z0-9_/-]))"
    r"|(?:www\.)?hackerrank\.com/(?:profile/)?"
    r"(?!domains|contests|skills-verification|products|solutions|customers|careers|jobs|about)"
    r"[A-Za-z0-9_-]+(?:\?[^\s<>\"')\]]*)?(?:/(?![A-Za-z0-9._~-])|(?![A-Za-z0-9_/-]))"
    r"|(?:www\.)?codeforces\.com/profile/(?:[A-Za-z0-9_-]|\.(?=[A-Za-z0-9_-]))+/?"
    # Medium, Dev.to, Dribbble, Behance, Wellfound, Telegram, Instagram, Facebook, Threads
    r"|(?:www\.)?medium\.com/@(?:[A-Za-z0-9_-]|\.(?=[A-Za-z0-9_-]))+/?(?:\?[^\s<>\"')\]]*)?"
    r"|(?:www\.)?dev\.to/"
    r"(?!t/|top/|latest|tags|listings|pod|videos|about|contact|terms|privacy)"
    r"[A-Za-z0-9_]+(?:\?[^\s<>\"')\]]*)?(?:/(?![A-Za-z0-9._~-])|(?![A-Za-z0-9_/-]))"
    r"|(?:www\.)?(?:dribbble\.com|behance\.net)/"
    r"(?!shots|jobs|hiring|hire|search|about|careers)"
    r"[A-Za-z0-9_-]+(?:\?[^\s<>\"')\]]*)?(?:/(?![A-Za-z0-9._~-])|(?![A-Za-z0-9_/-]))"
    r"|(?:www\.)?wellfound\.com/u/[A-Za-z0-9_-]+/?"
    r"|(?:www\.)?t\.me/[A-Za-z0-9_]{3,}/?"
    r"|(?:www\.)?(?:instagram\.com|facebook\.com|threads\.net)/"
    r"(?!jobs|careers|about|business|help|legal|privacy|terms)"
    r"(?:[A-Za-z0-9_]+|\.(?=[A-Za-z0-9_]))+(?:\?[^\s<>\"')\]]*)?(?:/(?![A-Za-z0-9._~-])|(?![A-Za-z0-9_/-]))"
    r")"
)

_URL_SPLIT_RE = re.compile(r"(https?://[^\s<>\"']+)")

_INTL_PHONE_RE = re.compile(
    r"(?<![A-Za-z0-9+])(?:\(\+[1-9]\d{0,2}\)|\+[1-9]\d{0,2})"
    r"(?:[ .-]?(?:\(\d{1,5}\)|\d{1,5})){1,5}(?![A-Za-z0-9])"
)

_LOCAL_PHONE_RE = re.compile(
    r"(?<![A-Za-z0-9.,₹$€£+_-])(?:"
    # Leading 0 + Indian 10-digit mobile or STD landline
    r"0(?:[6-9]\d{4}[ .-]?\d{5}|\d{2,4}[ .-]\d{6,8}|\d{2,4}[ .-]\d{3,4}[ .-]\d{4})"
    # 91 prefix (without +) + separator + Indian 10-digit mobile
    r"|91[ .-][6-9]\d{4}[ .-]?\d{5}"
    r"|91[ .-][6-9]\d{2}[ .-]\d{3}[ .-]\d{4}"
    # Indian 10-digit mobile (plain, 5-5, 3-3-4, 4-3-3)
    r"|[6-9]\d{9}"
    r"|[6-9]\d{4}[ .-]\d{5}"
    r"|[6-9]\d{2}[ .-]\d{3}[ .-]\d{4}"
    r"|[6-9]\d{3}[ .-]\d{3}[ .-]\d{3}"
    # General 10-digit formatted (XXX) XXX-XXXX or XXX-XXX-XXXX / dots / spaces
    r"|(?:\(\d{3}\)[ .-]?\d{3}[ .-]\d{4}|\d{3}[ .-]\d{3}[ .-]\d{4})"
    r")(?![A-Za-z0-9])"
)

_AADHAAR_RE = re.compile(
    r"(?<![A-Za-z0-9.,₹$€£+_-])"
    r"(?:\d{4}([ -])\d{4}\1\d{4}|\d{12})"
    r"(?![A-Za-z0-9.-])"
)

_PAN_RE = re.compile(r"(?<![A-Za-z0-9-])[A-Z]{5}\d{4}[A-Z](?![A-Za-z0-9-])")
_PAN_CONTEXT_RE = re.compile(
    r"(?i)(\bpan(?:\s+(?:no\.?|number|card|id|is)){0,3}\s*[:#-]?\s*)"
    r"([A-Za-z]{5}\d{4}[A-Za-z])(?![A-Za-z0-9-])"
)


def _replace_intl_phone(match: re.Match[str]) -> str:
    candidate = match.group(0)
    digits = sum(1 for ch in candidate if ch.isdigit())
    # E.164 international phone numbers carry 8-15 digits including country code.
    if 8 <= digits <= 15:
        return REDACTED_PHONE
    return candidate


def _replace_local_phone(match: re.Match[str]) -> str:
    candidate = match.group(0)
    digits = sum(1 for ch in candidate if ch.isdigit())
    if 10 <= digits <= 12:
        return REDACTED_PHONE
    return candidate


def _redact_non_url_segment(segment: str) -> str:
    segment = _INTL_PHONE_RE.sub(_replace_intl_phone, segment)
    segment = _LOCAL_PHONE_RE.sub(_replace_local_phone, segment)
    segment = _AADHAAR_RE.sub(REDACTED_AADHAAR, segment)
    segment = _PAN_RE.sub(REDACTED_PAN, segment)
    segment = _PAN_CONTEXT_RE.sub(lambda m: f"{m.group(1)}{REDACTED_PAN}", segment)
    return segment


def redact_text(text: str) -> str:
    """Redact emails, phone numbers, personal profile links, Aadhaar, and PAN numbers."""
    if not text:
        return text

    redacted = _EMAIL_RE.sub(REDACTED_EMAIL, text)
    redacted = _OBFUSCATED_EMAIL_RE.sub(REDACTED_EMAIL, redacted)
    redacted = _TEL_LINK_RE.sub(REDACTED_PHONE, redacted)
    redacted = _WHATSAPP_URL_RE.sub(REDACTED_PHONE, redacted)
    redacted = _PROFILE_URL_RE.sub(REDACTED_PROFILE, redacted)

    # Protect remaining non-profile URLs (e.g. company careers links with numeric job IDs)
    # from digit-based phone, Aadhaar, and PAN matching.
    parts = _URL_SPLIT_RE.split(redacted)
    for idx in range(0, len(parts), 2):
        parts[idx] = _redact_non_url_segment(parts[idx])
    return "".join(parts)
