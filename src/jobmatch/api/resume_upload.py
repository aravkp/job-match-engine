"""Read a resume upload into memory without Starlette spooling it to a temporary file.

Starlette keeps an uploaded file in memory only up to `MultiPartParser.spool_max_size` (1 MB) and then writes it to
a temporary file on disk. A resume must never be stored, so the body is read here with a hard size cap and the
spool size is raised above that cap: a file that fits is always held in memory, and a larger body is refused before
it is read in full.
"""

from __future__ import annotations

from collections.abc import AsyncGenerator, AsyncIterator

from fastapi import Request
from starlette.datastructures import FormData, UploadFile
from starlette.formparsers import FormParser, MultiPartException, MultiPartParser

from jobmatch.config import ProfileConfig
from jobmatch.profile.resume_parse import ResumeError

FORM_OVERHEAD_BYTES = 64 * 1024  # multipart boundaries, headers and the other small form fields


async def _capped(stream: AsyncIterator[bytes], limit: int) -> AsyncGenerator[bytes, None]:
    seen = 0
    async for chunk in stream:
        seen += len(chunk)
        if seen > limit:
            raise ResumeError("resume_too_large", f"The upload is larger than {limit // 1_000_000} MB.")
        yield chunk


async def read_resume_form(request: Request, config: ProfileConfig) -> tuple[bytes | None, str | None, FormData]:
    """Return (pdf_bytes, pasted_text, form). Exactly one of the first two is set. The caller closes the form."""
    limit = config.resume_max_bytes + FORM_OVERHEAD_BYTES
    declared = request.headers.get("content-length", "")
    if declared.isdigit() and int(declared) > limit:
        raise ResumeError("resume_too_large", f"The file is larger than {config.resume_max_bytes // 1_000_000} MB.")
    content_type = request.headers.get("content-type", "")
    stream = _capped(request.stream(), limit)
    text_part_limit = config.resume_max_chars * 4 + 1024  # UTF-8 is at most 4 bytes a character
    try:
        if content_type.startswith("multipart/form-data"):
            parser = MultiPartParser(request.headers, stream, max_files=1, max_fields=20, max_part_size=text_part_limit)
            parser.spool_max_size = limit + 1  # never roll a resume over to disk
            form = await parser.parse()
        elif content_type.startswith("application/x-www-form-urlencoded"):
            form = await FormParser(request.headers, stream, max_fields=20, max_part_size=text_part_limit).parse()
        else:
            raise ResumeError("resume_bad_request", "Send the resume as a form upload with `file` or `text`.")
    except MultiPartException:
        raise ResumeError("resume_bad_request", "The upload could not be read as a form.") from None

    file = form.get("file")
    text = form.get("text")
    if isinstance(file, UploadFile):
        data = await file.read()
        if data:
            return data, None, form
    if isinstance(text, str) and text.strip():
        return None, text, form
    await form.close()
    raise ResumeError("resume_empty", "Upload a PDF or paste the resume text.")
