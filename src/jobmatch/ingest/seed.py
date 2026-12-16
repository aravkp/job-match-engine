"""Deterministic synthetic posting seeder (`jobmatch dev seed`) for local dev and UI previews."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Literal

import numpy as np
from numpy.typing import NDArray
from psycopg import Connection
from psycopg.rows import TupleRow
from psycopg_pool import ConnectionPool
from pydantic import BaseModel, ConfigDict, Field

from jobmatch.config import EmbeddingConfig, FxConfig, load_fx, load_limits
from jobmatch.db.sql import get_query
from jobmatch.embed.templates import format_query_text
from jobmatch.extraction.merge import extract_and_persist_posting

if TYPE_CHECKING:
    from jobmatch.embed.onnx_encoder import TextEncoder
from jobmatch.ingest.adapters.base import BoardConfig
from jobmatch.ingest.dedup import DedupRunSummary, dedup_all
from jobmatch.ingest.maintenance import refresh_lexeme_df
from jobmatch.ingest.normalize import normalize_posting
from jobmatch.ingest.runs import ensure_source
from jobmatch.logging import log_event
from jobmatch.models.posting import NormalizedPosting, RawPosting, RemoteType

SEED_SOURCE_KIND = "synthetic"
SEED_SOURCE_BOARD_SLUG = "dev-seed"
SEED_SOURCE_NAME = "SYNTHETIC dev seed (made-up data)"

_DEFAULT_SEED_COUNT = 500
_DEFAULT_BATCH_SIZE = 32
_SEED_BASE_TIME = datetime(2026, 12, 16, 0, 0, 0, tzinfo=UTC)
_TOKEN_SPLIT_RE = re.compile(r"[^\W_]+(?:[+#][^\W_+#]*)*")

_COMPANIES: tuple[str, ...] = (
    "Examplecorp",
    "Acme Labs",
    "Northwind Systems",
    "Synthworks",
    "Kestrel Cloud",
    "Vindhya Data",
    "Banyan Compute",
    "Monsoon AI",
    "Deccan Payments",
    "Indus Robotics",
)

_TITLE_TEMPLATES: tuple[str, ...] = (
    "Software Engineering Intern",
    "Backend Engineer Intern",
    "Junior Backend Engineer",
    "Entry-Level Software Engineer",
    "Associate Product Manager",
    "Backend Engineer",
    "Mid-Level Backend Engineer",
    "Full Stack Engineer",
    "Data Engineer",
    "Platform Engineer",
    "Frontend Engineer",
    "DevOps Engineer",
    "Senior Backend Engineer",
    "Senior Systems Engineer",
    "Senior ML Engineer",
    "Staff Retrieval Engineer",
    "Principal Infrastructure Engineer",
    "Engineering Manager, Search",
    "Technical Product Manager",
)

_SKILL_TRACKS: tuple[tuple[str, str], ...] = (
    (
        "Python, PyTorch, PostgreSQL, ONNX Runtime, FastAPI, and SQL",
        "Build hybrid search and ranking services with Python, PyTorch, FastAPI, ONNX Runtime, and PostgreSQL.",
    ),
    (
        "C++, Linux, gRPC, CMake, and PostgreSQL",
        "Develop low-latency C++17 networking and storage components on Linux with gRPC and CMake.",
    ),
    (
        "C#, SQL, Docker, Kubernetes, and PostgreSQL",
        "Design distributed C# microservices backed by PostgreSQL and deployed on Docker and Kubernetes.",
    ),
    (
        ".NET 8, Azure, PostgreSQL, and CI/CD",
        "Maintain high-throughput .NET 8 web APIs on Azure with automated CI/CD pipelines and PostgreSQL.",
    ),
    (
        "Go, Rust, Kubernetes, Terraform, Docker, and PostgreSQL",
        "Operate multi-region Go and Rust infrastructure services using Kubernetes, Terraform, and Docker.",
    ),
    (
        "TypeScript, React, HTML, CSS, and GraphQL",
        "Craft accessible TypeScript and React web applications backed by GraphQL APIs.",
    ),
    (
        "Python, SQL, Spark, Kafka, and AWS",
        "Run reliable streaming and batch ETL pipelines with Python, Spark, Kafka, SQL, and AWS.",
    ),
)

_LOCATIONS: tuple[tuple[str | None, RemoteType | None], ...] = (
    ("Bengaluru, India", "onsite"),
    ("Hyderabad, India", "hybrid"),
    ("Pune, India", "onsite"),
    ("Mumbai, India", "hybrid"),
    ("Chennai, India", "onsite"),
    ("Gurugram, India", "hybrid"),
    ("Remote - India", "remote"),
    ("Remote (US only)", "remote"),
    ("Remote - US", "remote"),
    ("Remote - Worldwide", "remote"),
    (None, None),
)

_PAY_OPTIONS: tuple[str | None, ...] = (
    None,
    None,
    "INR 700000 - 1100000 (1 YEAR)",
    "INR 1400000 - 2200000 (1 YEAR)",
    "INR 2800000 - 4200000 (1 YEAR)",
    "INR 4500000 - 6500000 (1 YEAR)",
    "USD 120000 - 160000 (1 YEAR)",
)


class DevSeedResult(BaseModel):
    """Outcome summary of `seed_dev_database`."""

    model_config = ConfigDict(extra="forbid")

    skipped: bool
    existing_postings: int = Field(ge=0)
    inserted: int = Field(ge=0)
    changed: int = Field(ge=0)
    extracted: int = Field(ge=0)
    embedded: int = Field(ge=0)
    encoder_mode: Literal["onnx", "fake", "none"]
    lexeme_df_count: int = Field(ge=0)
    dedup_summary: DedupRunSummary | None = None


class DeterministicFakeEncoder:
    """Deterministic unit-length bag-of-tokens fake encoder matching TextEncoder."""

    def __init__(self, config: EmbeddingConfig | None = None) -> None:
        self._config = load_limits().embedding if config is None else config

    @property
    def config(self) -> EmbeddingConfig:
        """Return the embedding model configuration used by this fake encoder."""
        return self._config

    def _encode_one(self, text: str) -> NDArray[np.float32]:
        dims = self._config.dims
        acc = np.zeros(dims, dtype=np.float64)
        tokens = _TOKEN_SPLIT_RE.findall(text.casefold())
        if not tokens:
            tokens = [text.casefold() or "empty"]
        for token in tokens:
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            for idx in range(0, len(digest), 4):
                slot = int.from_bytes(digest[idx : idx + 2], "big") % dims
                sign = 1.0 if digest[idx + 2] & 1 == 0 else -1.0
                weight = 0.5 + (digest[idx + 3] / 255.0)
                acc[slot] += sign * weight
        norm = float(np.linalg.norm(acc))
        if norm <= 1e-12:
            acc[0] = 1.0
            norm = 1.0
        return np.asarray(acc / norm, dtype=np.float32)

    def encode_documents(self, texts: Sequence[str], *, batch_size: int = _DEFAULT_BATCH_SIZE) -> NDArray[np.float32]:
        """Encode posting texts deterministically without the query prefix."""
        del batch_size
        if not texts:
            return np.empty((0, self._config.dims), dtype=np.float32)
        return np.vstack([self._encode_one(text) for text in texts]).astype(np.float32)

    def encode_queries(self, queries: Sequence[str], *, batch_size: int = _DEFAULT_BATCH_SIZE) -> NDArray[np.float32]:
        """Encode query texts with the configured query-only prefix."""
        del batch_size
        if not queries:
            return np.empty((0, self._config.dims), dtype=np.float32)
        prefixed = [format_query_text(q, query_prefix=self._config.query_prefix) for q in queries]
        return np.vstack([self._encode_one(text) for text in prefixed]).astype(np.float32)

    def encode_document(self, text: str) -> NDArray[np.float32]:
        """Encode a single document string into a 1-D float32 vector."""
        return np.asarray(self.encode_documents([text], batch_size=1)[0], dtype=np.float32)

    def encode_query(self, query: str) -> NDArray[np.float32]:
        """Encode a single query string into a 1-D float32 vector."""
        return np.asarray(self.encode_queries([query], batch_size=1)[0], dtype=np.float32)


def select_seed_encoder(embedding_config: EmbeddingConfig) -> tuple[TextEncoder, Literal["onnx", "fake"]]:
    """Use the pinned ONNX model when files exist locally, else fall back to DeterministicFakeEncoder."""
    from jobmatch.embed.fetch import ModelFilesMissingError, verify_model_files
    from jobmatch.embed.onnx_encoder import OnnxEncoder

    try:
        verify_model_files(embedding_config)
    except ModelFilesMissingError:
        return DeterministicFakeEncoder(embedding_config), "fake"
    return OnnxEncoder(embedding_config), "onnx"


def generate_synthetic_postings(n: int = _DEFAULT_SEED_COUNT) -> list[RawPosting]:
    """Generate `n` deterministic made-up postings with varied companies, skills, locations, and salaries."""
    if n <= 0:
        raise ValueError("n must be > 0")

    postings: list[RawPosting] = []
    for idx in range(n):
        company = _COMPANIES[idx % len(_COMPANIES)]
        title = _TITLE_TEMPLATES[(idx * 3 + idx // len(_COMPANIES)) % len(_TITLE_TEMPLATES)]
        skill_list, skill_summary = _SKILL_TRACKS[idx % len(_SKILL_TRACKS)]
        location, remote_type = _LOCATIONS[(idx * 5 + idx // 11) % len(_LOCATIONS)]
        pay = _PAY_OPTIONS[(idx * 7 + idx // 13) % len(_PAY_OPTIONS)]

        # Include periodic same-company multi-city duplicate pairs for dedup realism.
        if idx >= 20 and idx % 25 == 0:
            base = postings[idx - 10]
            company = base.company
            title = base.title
            location = "Hyderabad, India" if base.location != "Hyderabad, India" else "Pune, India"
            remote_type = base.remote_type
            pay = base.pay
            description = base.description
        else:
            description = (
                f"SYNTHETIC made-up posting #{idx + 1} for {company}. "
                f"{skill_summary} "
                f"Skills: {skill_list}. "
                f"Work with cross-functional engineering teams on reliable production systems."
            )

        ext_id = f"dev-seed-{idx + 1:05d}"
        posted_at = _SEED_BASE_TIME - timedelta(hours=(idx * 3) % (24 * 30))
        postings.append(
            RawPosting(
                external_id=ext_id,
                url=f"https://example.invalid/jobs/{ext_id}",
                apply_url=f"https://example.invalid/jobs/{ext_id}/apply",
                title=title,
                company=company,
                location=location,
                description=description,
                pay=pay,
                posted_at=posted_at,
                source_kind="greenhouse",
                remote_type=remote_type,
            )
        )
    return postings


def _upsert_seed_posting(
    conn: Connection[TupleRow],
    *,
    source_id: int,
    posting: NormalizedPosting,
) -> tuple[int, bool, bool]:
    row = conn.execute(
        get_query("upsert_posting"),
        {
            "source_id": source_id,
            "external_id": posting.external_id,
            "url": posting.url,
            "apply_url": posting.apply_url,
            "title": posting.title,
            "company": posting.company,
            "company_norm": posting.company_norm,
            "location_raw": posting.location_raw,
            "description": posting.description,
            "posted_at": posting.posted_at,
            "content_hash": posting.content_hash,
        },
    ).fetchone()
    if row is None:
        raise RuntimeError(f"upsert_posting returned no row for external_id={posting.external_id}")
    return int(row[0]), bool(row[1]), bool(row[2])


def _embed_seed_batch(
    conn: Connection[TupleRow],
    *,
    items: Sequence[tuple[int, NormalizedPosting, list[str]]],
    encoder: TextEncoder,
) -> int:
    from jobmatch.embed.handler import (
        compute_embedding_content_hash,
        ensure_embedding_model,
        format_halfvec_literal,
    )
    from jobmatch.embed.templates import format_document_text

    config = encoder.config
    model_id = ensure_embedding_model(conn, config)

    pending: list[tuple[int, bytes, str]] = []
    existing_sql = get_query("get_posting_embedding_hash", "embed.sql")
    for posting_id, posting, skills in items:
        doc_text = format_document_text(
            title=posting.title,
            company=posting.company,
            skills=skills,
            description=posting.description,
            max_description_tokens=config.doc_max_description_tokens,
        )
        emb_hash = compute_embedding_content_hash(posting.content_hash, doc_text=doc_text)
        existing = conn.execute(
            existing_sql,
            {"posting_id": posting_id, "model_id": model_id},
        ).fetchone()
        if existing is not None and bytes(existing[0]) == emb_hash:
            continue
        pending.append((posting_id, emb_hash, doc_text))

    if not pending:
        return 0

    vectors = encoder.encode_documents([doc for _, _, doc in pending], batch_size=_DEFAULT_BATCH_SIZE)
    if vectors.shape != (len(pending), config.dims):
        raise ValueError(f"Expected vector shape ({len(pending)}, {config.dims}), got {vectors.shape}")

    upsert_sql = get_query("upsert_posting_embedding", "embed.sql")
    embedded = 0
    for idx, (posting_id, emb_hash, _) in enumerate(pending):
        res = conn.execute(
            upsert_sql,
            {
                "posting_id": posting_id,
                "model_id": model_id,
                "content_hash": emb_hash,
                "embedding": format_halfvec_literal(vectors[idx]),
            },
        ).fetchone()
        if res is not None:
            embedded += 1
    return embedded


def seed_dev_database(
    pool: ConnectionPool[Connection[TupleRow]],
    *,
    n: int = _DEFAULT_SEED_COUNT,
    if_empty: bool = False,
    encoder: TextEncoder | None = None,
    fx: FxConfig | None = None,
) -> DevSeedResult:
    """Populate the database with made-up postings, rules extractions, embeddings, dedup, and lexeme_df."""
    if n <= 0:
        raise ValueError("n must be > 0")

    with pool.connection() as conn:
        count_row = conn.execute(get_query("count_all_postings", "maintenance.sql")).fetchone()
        existing_count = int(count_row[0]) if count_row is not None else 0
        if if_empty and existing_count > 0:
            log_event("dev.seed.skipped", existing_postings=existing_count)
            return DevSeedResult(
                skipped=True,
                existing_postings=existing_count,
                inserted=0,
                changed=0,
                extracted=0,
                embedded=0,
                encoder_mode="none",
                lexeme_df_count=0,
                dedup_summary=None,
            )

    limits = load_limits()
    active_fx = load_fx() if fx is None else fx
    if encoder is not None:
        from jobmatch.embed.onnx_encoder import OnnxEncoder

        active_encoder = encoder
        encoder_mode: Literal["onnx", "fake"] = "onnx" if isinstance(encoder, OnnxEncoder) else "fake"
    else:
        active_encoder, encoder_mode = select_seed_encoder(limits.embedding)

    raw_postings = generate_synthetic_postings(n)
    source_board = BoardConfig(
        kind=SEED_SOURCE_KIND,
        slug=SEED_SOURCE_BOARD_SLUG,
        name=SEED_SOURCE_NAME,
        enabled=False,
    )

    inserted = 0
    changed = 0
    extracted = 0
    embedded = 0

    with pool.connection() as conn, conn.transaction():
        source_id = ensure_source(conn, source_board)
        embed_items: list[tuple[int, NormalizedPosting, list[str]]] = []

        for raw in raw_postings:
            normalized = normalize_posting(raw)
            posting_id, is_new, is_changed = _upsert_seed_posting(
                conn,
                source_id=source_id,
                posting=normalized,
            )
            if is_new:
                inserted += 1
            elif is_changed:
                changed += 1

            merged = extract_and_persist_posting(
                conn,
                posting_id=posting_id,
                posting=normalized,
                fx=active_fx,
                llm_fields_enabled=limits.extraction.llm_fields_enabled,
            )
            extracted += 1
            embed_items.append((posting_id, normalized, list(merged.fields.skills)))

        embedded = _embed_seed_batch(conn, items=embed_items, encoder=active_encoder)
        dedup_summary = dedup_all(conn, dedup_config=limits.dedup, model_id=limits.embedding.model_id)
        lexeme_df_count = refresh_lexeme_df(conn)

    log_event(
        "dev.seed.completed",
        inserted=inserted,
        changed=changed,
        extracted=extracted,
        embedded=embedded,
        encoder_mode=encoder_mode,
        lexeme_df_count=lexeme_df_count,
    )
    return DevSeedResult(
        skipped=False,
        existing_postings=existing_count,
        inserted=inserted,
        changed=changed,
        extracted=extracted,
        embedded=embedded,
        encoder_mode=encoder_mode,
        lexeme_df_count=lexeme_df_count,
        dedup_summary=dedup_summary,
    )
