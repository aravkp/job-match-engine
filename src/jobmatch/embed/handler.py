"""Postgres embed job handler and embedding_models persistence."""

from __future__ import annotations

import hashlib
import json
import math
import threading
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray
from psycopg import Connection
from psycopg.rows import TupleRow
from pydantic import BaseModel, ConfigDict, Field

from jobmatch.config import EmbeddingConfig
from jobmatch.db.sql import get_query
from jobmatch.embed.onnx_encoder import OnnxEncoder, TextEncoder
from jobmatch.embed.templates import format_document_text

if TYPE_CHECKING:
    from jobmatch.queue.jobs import ClaimedJob

EmbedHandler = Callable[[Connection[TupleRow], "ClaimedJob"], None]


class EmbedPostingResult(BaseModel):
    """Outcome of running embedding persistence for one posting."""

    model_config = ConfigDict(extra="forbid")

    posting_id: int = Field(gt=0)
    model_id: int = Field(gt=0)
    updated: bool


def format_halfvec_literal(vector: Sequence[float] | NDArray[np.float32]) -> str:
    """Format a 1-D finite float vector as a pgvector halfvec literal."""
    if isinstance(vector, np.ndarray) and vector.ndim != 1:
        raise ValueError(f"Expected 1-D vector for halfvec literal, got shape {vector.shape}")
    values = [float(x) for x in vector]
    if not values:
        raise ValueError("Embedding vector must not be empty")
    if not all(math.isfinite(x) for x in values):
        raise ValueError("Embedding vector contains non-finite values")
    return json.dumps(values, allow_nan=False, separators=(",", ":"))


def compute_embedding_content_hash(
    posting_content_hash: bytes,
    *,
    doc_text: str,
) -> bytes:
    """Compute a 32-byte SHA-256 staleness hash covering posting content and formatted doc text."""
    hasher = hashlib.sha256()
    hasher.update(b"embedding-doc-v1\x00")
    hasher.update(len(posting_content_hash).to_bytes(4, "big"))
    hasher.update(posting_content_hash)
    encoded_doc = doc_text.encode("utf-8")
    hasher.update(len(encoded_doc).to_bytes(4, "big"))
    hasher.update(encoded_doc)
    return hasher.digest()


def ensure_embedding_model(conn: Connection[TupleRow], config: EmbeddingConfig) -> int:
    """Ensure the configured embedding_models row exists and matches config identity."""
    expected = (
        config.name,
        config.dims,
        config.files.model.sha256,
        config.doc_template,
    )
    row = conn.execute(get_query("get_embedding_model", "embed.sql"), {"id": config.model_id}).fetchone()
    if row is None:
        conn.execute(
            get_query("ensure_embedding_model", "embed.sql"),
            {
                "id": config.model_id,
                "name": config.name,
                "dims": config.dims,
                "file_sha256": config.files.model.sha256,
                "doc_template": config.doc_template,
            },
        )
        row = conn.execute(get_query("get_embedding_model", "embed.sql"), {"id": config.model_id}).fetchone()
        if row is None:
            raise RuntimeError(f"Failed to register embedding_models row for id={config.model_id}")

    actual = (str(row[1]), int(row[2]), str(row[3]), str(row[4]))
    if actual != expected:
        raise ValueError(
            f"embedding_models row id={config.model_id} does not match configured model: "
            f"expected {expected!r}, found {actual!r}. Use a new model_id when changing model, hash, or template."
        )
    return int(row[0])


def embed_posting(
    conn: Connection[TupleRow],
    *,
    posting_id: int,
    encoder: TextEncoder,
) -> EmbedPostingResult:
    """Compute and upsert the halfvec embedding row for one posting, no-oping if already current."""
    if posting_id <= 0:
        raise ValueError("posting_id must be > 0")

    config = encoder.config
    model_id = ensure_embedding_model(conn, config)

    posting_row = conn.execute(
        get_query("get_posting_for_embedding", "embed.sql"),
        {"posting_id": posting_id},
    ).fetchone()
    if posting_row is None:
        raise KeyError(f"Posting {posting_id} not found")

    _, title, company, raw_skills, description, raw_content_hash = posting_row
    posting_content_hash = bytes(raw_content_hash)

    skills = [str(s) for s in raw_skills] if raw_skills is not None else []
    doc_text = format_document_text(
        title=str(title),
        company=str(company),
        skills=skills,
        description=str(description),
        max_description_tokens=config.doc_max_description_tokens,
    )
    embedding_hash = compute_embedding_content_hash(posting_content_hash, doc_text=doc_text)

    existing = conn.execute(
        get_query("get_posting_embedding_hash", "embed.sql"),
        {"posting_id": posting_id, "model_id": model_id},
    ).fetchone()
    if existing is not None and bytes(existing[0]) == embedding_hash:
        return EmbedPostingResult(posting_id=posting_id, model_id=model_id, updated=False)

    vectors = encoder.encode_documents([doc_text], batch_size=1)
    if vectors.shape != (1, config.dims):
        raise ValueError(f"Expected vector shape (1, {config.dims}), got {vectors.shape}")

    vec_literal = format_halfvec_literal(vectors[0])
    upserted = conn.execute(
        get_query("upsert_posting_embedding", "embed.sql"),
        {
            "posting_id": posting_id,
            "model_id": model_id,
            "content_hash": embedding_hash,
            "embedding": vec_literal,
        },
    ).fetchone()
    return EmbedPostingResult(
        posting_id=posting_id,
        model_id=model_id,
        updated=upserted is not None,
    )


def _extract_posting_id(payload: dict[str, object]) -> int:
    raw = payload.get("posting_id")
    if isinstance(raw, bool) or not isinstance(raw, int) or raw <= 0:
        raise ValueError(f"Embed job payload requires positive integer 'posting_id', got {raw!r}")
    return raw


def make_embed_handler(encoder: TextEncoder | Callable[[], TextEncoder] | None = None) -> EmbedHandler:
    """Create a queue worker handler for `embed` jobs, lazily loading OnnxEncoder if omitted."""
    lock = threading.Lock()
    cached_encoder: TextEncoder | None = None

    def _get_encoder() -> TextEncoder:
        nonlocal cached_encoder
        if encoder is not None and not callable(encoder):
            return encoder
        with lock:
            if cached_encoder is None:
                cached_encoder = encoder() if callable(encoder) else OnnxEncoder()
            return cached_encoder

    def _handle(conn: Connection[TupleRow], job: ClaimedJob) -> None:
        posting_id = _extract_posting_id(job.payload)
        embed_posting(conn, posting_id=posting_id, encoder=_get_encoder())

    return _handle
