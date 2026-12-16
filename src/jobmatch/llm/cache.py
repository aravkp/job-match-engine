"""Postgres-backed LLM response cache keyed on (model, prompt_version, schema, content_hash)."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime
from typing import TypeVar

from pydantic import BaseModel, ValidationError

from jobmatch.db.sql import get_query
from jobmatch.llm.base import DbTarget, LLMPurpose, run_in_tx

SchemaT = TypeVar("SchemaT", bound=BaseModel)

CACHEABLE_PURPOSES: frozenset[str] = frozenset({"extract", "judge", "rerank_eval", "probe"})


def is_cacheable(purpose: LLMPurpose, *, contains_user_text: bool) -> bool:
    """Return True only when a call contains no user text and uses a cacheable purpose."""
    return (not contains_user_text) and (purpose in CACHEABLE_PURPOSES)


def compute_content_hash(content: str | bytes) -> bytes:
    """Return the SHA-256 digest of prompt or posting content."""
    raw = content.encode("utf-8") if isinstance(content, str) else content
    return hashlib.sha256(raw).digest()


def _normalize_content_hash(content_hash: bytes | str) -> str:
    if isinstance(content_hash, bytes):
        if not content_hash:
            raise ValueError("content_hash bytes must not be empty")
        return content_hash.hex()
    cleaned = content_hash.strip().lower()
    if not cleaned:
        raise ValueError("content_hash string must not be empty")
    return cleaned


def compute_cache_key(
    *,
    model: str,
    prompt_version: str,
    schema: type[BaseModel],
    content_hash: bytes | str,
) -> bytes:
    """Compute a deterministic 32-byte SHA-256 cache key for llm_cache.key."""
    cleaned_model = model.strip()
    cleaned_version = prompt_version.strip()
    if not cleaned_model:
        raise ValueError("model must not be empty")
    if not cleaned_version:
        raise ValueError("prompt_version must not be empty")

    canonical_schema = json.dumps(schema.model_json_schema(), sort_keys=True, separators=(",", ":"))
    normalized_hash = _normalize_content_hash(content_hash)
    envelope = json.dumps(
        [cleaned_model, cleaned_version, canonical_schema, normalized_hash],
        separators=(",", ":"),
    )
    return hashlib.sha256(envelope.encode("utf-8")).digest()


class LlmCache:
    """Postgres cache storing validated JSON responses for non-user-text calls."""

    def __init__(self, db: DbTarget) -> None:
        self._db = db

    def get(
        self,
        schema: type[SchemaT],
        *,
        model: str,
        prompt_version: str,
        purpose: LLMPurpose,
        content_hash: bytes | str,
        contains_user_text: bool = False,
    ) -> SchemaT | None:
        """Look up and Pydantic-validate a cached response; always None when user text is present."""
        if not is_cacheable(purpose, contains_user_text=contains_user_text):
            return None

        key = compute_cache_key(
            model=model,
            prompt_version=prompt_version,
            schema=schema,
            content_hash=content_hash,
        )
        row = run_in_tx(
            self._db,
            lambda conn: conn.execute(get_query("get_llm_cache", "llm.sql"), {"key": key}).fetchone(),
        )
        if row is None:
            return None

        raw_payload = row[0]
        try:
            if isinstance(raw_payload, str):
                return schema.model_validate_json(raw_payload)
            return schema.model_validate(raw_payload)
        except ValidationError:
            return None

    def put(
        self,
        value: BaseModel,
        *,
        model: str,
        prompt_version: str,
        purpose: LLMPurpose,
        content_hash: bytes | str,
        contains_user_text: bool = False,
        now: datetime | None = None,
    ) -> bool:
        """Store a validated response in llm_cache; refuses and returns False when user text is present."""
        if not is_cacheable(purpose, contains_user_text=contains_user_text):
            return False

        key = compute_cache_key(
            model=model,
            prompt_version=prompt_version,
            schema=type(value),
            content_hash=content_hash,
        )
        payload = json.dumps(value.model_dump(mode="json"), separators=(",", ":"))
        run_in_tx(
            self._db,
            lambda conn: conn.execute(
                get_query("put_llm_cache", "llm.sql"),
                {
                    "key": key,
                    "purpose": purpose,
                    "model": model,
                    "response": payload,
                    "now": now,
                },
            ).fetchone(),
        )
        return True
