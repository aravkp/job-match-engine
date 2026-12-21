"""Load real postings (when present) plus made-up postings up to N into a throwaway database.

Made-up postings use realistic (~3,500-char) job descriptions and clustered random unit vectors
to save time at 10k-100k scale; the returned summary and benchmark results state this explicitly.
Refuses to write into a database that already holds non-synthetic postings.

    uv run python -m bench.load_synthetic --database-url postgresql://... --n 10000
"""

from __future__ import annotations

import argparse
import hashlib
import math
import os
import re
import sys
import time
import uuid
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Literal

import numpy as np
import psycopg
from alembic import command as alembic_command
from alembic.config import Config as AlembicConfig
from numpy.typing import NDArray
from psycopg import Connection, sql
from psycopg.rows import TupleRow
from psycopg_pool import ConnectionPool
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy.engine import make_url

from eval.snapshot import (
    DEFAULT_SNAPSHOT_MANIFEST_PATH,
    DEFAULT_SNAPSHOT_PARQUET_PATH,
    load_snapshot,
)
from jobmatch.config import PROJECT_ROOT, load_config, load_limits
from jobmatch.db.pool import create_pool
from jobmatch.embed.handler import ensure_embedding_model
from jobmatch.embed.onnx_encoder import TextEncoder
from jobmatch.ingest.adapters.base import BoardConfig
from jobmatch.ingest.maintenance import refresh_lexeme_df
from jobmatch.ingest.runs import ensure_source
from jobmatch.ingest.seed import select_seed_encoder
from jobmatch.models.extraction import Seniority, VisaSponsorship
from jobmatch.models.posting import RemoteType

DEFAULT_TARGET_COUNT = 100_000
DEFAULT_SEED = 42
DEFAULT_NUM_CLUSTERS = 36
DEFAULT_CLUSTER_SIGMA = 0.45
DEFAULT_COPY_BATCH_SIZE = 2_000

SYNTHETIC_BENCH_KIND = "synthetic"
SYNTHETIC_BENCH_BOARD_SLUG = "bench-scale"
SYNTHETIC_BENCH_DISPLAY_NAME = "SYNTHETIC scale benchmark (made-up data)"

_SAFE_DB_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_BASE_TIME = datetime(2026, 12, 16, 0, 0, 0, tzinfo=UTC)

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
    "Saffron Telemetry",
    "Nilgiri Software",
)

_TITLES_AND_META: tuple[tuple[str, str, Seniority, int], ...] = (
    ("Software Engineering Intern", "backend", "intern", 0),
    ("Junior Backend Engineer", "backend", "entry", 1),
    ("Entry-Level Software Engineer", "backend", "entry", 0),
    ("Backend Engineer", "backend", "mid", 2),
    ("Senior Backend Engineer", "backend", "senior", 5),
    ("Full Stack Engineer", "fullstack", "mid", 2),
    ("Frontend Engineer", "frontend", "mid", 2),
    ("Senior Frontend Engineer", "frontend", "senior", 5),
    ("Data Engineer", "data", "mid", 2),
    ("Senior Data Engineer", "data", "senior", 5),
    ("Machine Learning Engineer", "ml", "mid", 2),
    ("Senior ML Engineer", "ml", "senior", 5),
    ("DevOps Engineer", "infra", "mid", 3),
    ("Site Reliability Engineer", "infra", "senior", 4),
    ("Android Developer", "mobile", "mid", 2),
    ("iOS Engineer", "mobile", "mid", 2),
    ("Data Analyst", "data", "entry", 1),
    ("Security Engineer", "security", "senior", 4),
    ("QA Automation Engineer", "qa", "mid", 2),
    ("Staff Distributed Systems Engineer", "backend", "staff_plus", 8),
)

_SKILL_TRACKS: tuple[tuple[list[str], str], ...] = (
    (
        ["python", "postgresql", "fastapi", "docker", "sql"],
        "Build and operate low-latency APIs and retrieval services in Python, FastAPI, PostgreSQL, and Docker.",
    ),
    (
        ["python", "pytorch", "onnx", "postgresql", "sql"],
        "Train, evaluate, and deploy ranking and embedding pipelines with Python, PyTorch, ONNX Runtime, and SQL.",
    ),
    (
        ["python", "spark", "airflow", "sql", "kafka"],
        "Design fault-tolerant batch and streaming ETL pipelines using Python, Spark, Airflow, Kafka, and SQL.",
    ),
    (
        ["typescript", "react", "node", "graphql", "postgresql"],
        "Deliver accessible web interfaces and Node.js backend endpoints in TypeScript, React, and GraphQL.",
    ),
    (
        ["kubernetes", "terraform", "aws", "docker", "linux"],
        (
            "Manage multi-region cloud infrastructure, observability, and deployment automation "
            "with Kubernetes and Terraform."
        ),
    ),
    (
        ["go", "grpc", "postgresql", "redis", "kubernetes"],
        "Architect concurrent microservices in Go and gRPC with clean failure isolation and observability.",
    ),
    (
        ["java", "spring boot", "kafka", "postgresql", "docker"],
        "Develop high-throughput financial and payment services using Java, Spring Boot, Kafka, and PostgreSQL.",
    ),
    (
        ["c++", "linux", "cmake", "grpc", "postgresql"],
        "Optimize low-latency storage engines and network protocols in C++20 on Linux with gRPC and CMake.",
    ),
    (
        ["c#", ".net", "azure", "sql", "docker"],
        (
            "Build reliable enterprise services and distributed APIs in C# and .NET on Azure "
            "with SQL Server and PostgreSQL."
        ),
    ),
    (
        ["rust", "linux", "embedded", "c++", "docker"],
        "Implement memory-safe systems software, telemetry agents, and high-efficiency daemons in Rust on Linux.",
    ),
    (
        ["kotlin", "android", "graphql", "sqlite", "rest"],
        "Ship responsive mobile applications in Kotlin with offline caching, automated UI tests, and GraphQL.",
    ),
    (
        ["swift", "ios", "rest", "sqlite", "ci/cd"],
        "Craft fast native iOS experiences in Swift with strict performance budgets and automated CI/CD checks.",
    ),
)

_LOCATIONS: tuple[tuple[str | None, RemoteType | None, list[str] | None, list[str] | None, list[str] | None], ...] = (
    ("Bengaluru, India", "onsite", ["IN"], ["Bengaluru"], ["IN"]),
    ("Hyderabad, India", "hybrid", ["IN"], ["Hyderabad"], ["IN"]),
    ("Pune, India", "onsite", ["IN"], ["Pune"], ["IN"]),
    ("Mumbai, India", "hybrid", ["IN"], ["Mumbai"], ["IN"]),
    ("Chennai, India", "onsite", ["IN"], ["Chennai"], ["IN"]),
    ("Gurugram, India", "hybrid", ["IN"], ["Gurugram"], ["IN"]),
    ("Remote - India", "remote", ["IN"], [], ["IN"]),
    ("Remote - Worldwide", "remote", None, None, ["*"]),
    ("Remote (US only)", "remote", ["US"], [], ["US"]),
    (None, None, None, None, None),
)

_SALARIES: tuple[tuple[int | None, int | None], ...] = (
    (None, None),
    (700_000, 1_100_000),
    (1_400_000, 2_200_000),
    (2_800_000, 4_200_000),
    (4_500_000, 6_500_000),
)

# Realistic ~3,500-character body blocks matching docs/DEPLOY.md ("average 3,570 characters")
# so Postgres TOAST, stored tsvector `fts`, and GIN index measurements reflect realistic posting sizes.
_BODY_SECTIONS: tuple[str, ...] = (
    (
        "About the team and mission: Our engineering organization builds core search, data ingestion, and "
        "reliability tooling that serves thousands of developers and businesses every day. We value small "
        "autonomous squads, clear technical writing, measurable quality metrics, and honest post-mortems "
        "when production incidents occur. You will collaborate directly with product engineers, data "
        "scientists, and infrastructure maintainers to take projects from initial design documents through "
        "staged rollouts, query plan reviews, load testing, and long-term operational ownership."
    ),
    (
        "What you will do in the first ninety days: Ship production changes in your first two weeks with "
        "paired code reviews and automated integration tests against real database instances. Audit slow "
        "queries with EXPLAIN ANALYZE, refine monitoring dashboards, reduce tail latency across API paths, "
        "and participate in a rotating daytime on-call schedule backed by documented runbooks. Over the "
        "following quarters, you will lead architecture reviews for new storage schemas, mentor junior "
        "engineers, and partner with stakeholders to balance product velocity with strict correctness."
    ),
    (
        "How we work and engineering standards: Every change goes through automated linting, strict static "
        "type checking, reproducible database migrations, and deterministic evaluation checks before merge. "
        "We prefer simple, inspectable SQL queries and well-typed data boundaries over hidden magic, and "
        "we measure latency at p50 and p95 on realistic datasets rather than trusting synthetic microbenchmarks "
        "alone. Documentation stays alongside code so new hires can spin up an isolated environment locally "
        "within minutes and debug failures without guessing undocumented tribal knowledge."
    ),
    (
        "Qualifications and practical experience: Comfortable debugging across process boundaries, reading "
        "flamegraphs or query plans, and writing thorough unit and integration tests for edge cases and "
        "partial failures. Experience with relational indexing strategies, schema migrations, idempotent "
        "background workers, HTTP retries with exponential backoff, and graceful degradation under quota "
        "or dependency timeouts is highly valued. Strong written communication matters because most design "
        "decisions are reviewed asynchronously across distributed engineering locations."
    ),
    (
        "Compensation, growth, and workplace practices: Competitive base salary calibrated to role scope "
        "and local market benchmarks, annual engineering learning budget, flexible working hours with core "
        "overlap windows, comprehensive health insurance coverage for employees and dependents, and clear "
        "progression tracks for both individual contributors and engineering managers. We welcome applicants "
        "from varied educational backgrounds and evaluate candidates on practical problem solving, code "
        "clarity, systems thinking, and collaborative communication during structured interviews."
    ),
)


class UnsafeTargetDatabaseError(RuntimeError):
    """Raised when attempting to load synthetic benchmark rows into a database containing real postings."""


@dataclass(frozen=True)
class RealPostingRecord:
    """Active canonical non-synthetic posting read from an existing DB or verified snapshot."""

    source_kind: str
    board_token: str
    source_display_name: str
    external_id: str
    url: str
    apply_url: str | None
    title: str
    company: str
    company_norm: str
    location_raw: str | None
    description: str
    posted_at: datetime | None
    first_seen_at: datetime
    last_seen_at: datetime
    content_hash: bytes
    title_norm: str | None
    role_family: str | None
    seniority: Seniority | None
    min_years: int | None
    remote_type: RemoteType | None
    countries: list[str] | None
    cities: list[str] | None
    eligible_countries: list[str] | None
    salary_min_inr: int | None
    salary_max_inr: int | None
    visa_sponsorship: VisaSponsorship | None
    skills: list[str]
    embedding: list[float] | None
    embedding_content_hash: bytes | None


class LoadSummary(BaseModel):
    """Outcome summary recorded by `bench/load_synthetic.py`."""

    model_config = ConfigDict(extra="forbid")

    target_postings: int = Field(gt=0)
    total_postings: int = Field(ge=0)
    real_postings: int = Field(ge=0)
    synthetic_postings: int = Field(ge=0)
    real_source: Literal["none", "database", "snapshot"]
    real_vectors: int = Field(ge=0)
    synthetic_vectors: int = Field(ge=0)
    vector_method: Literal[
        "real_embeddings",
        "clustered_random_unit_vectors",
        "mixed_real_and_clustered_random_unit",
    ]
    cluster_count: int | None = None
    cluster_sigma: float | None = None
    cluster_basis: Literal["encoder_track_seeds", "random_normal"] | None = None
    seed: int
    avg_description_chars: float = Field(ge=0.0)
    load_seconds: float = Field(ge=0.0)
    embedding_model_id: int = Field(gt=0)
    embedding_dims: int = Field(gt=0)


def generate_cluster_centers(
    *,
    num_clusters: int = DEFAULT_NUM_CLUSTERS,
    dims: int = 384,
    seed: int = DEFAULT_SEED,
) -> NDArray[np.float32]:
    """Generate `num_clusters` deterministic L2-normalized cluster centers in `R^dims`."""
    if num_clusters <= 0:
        raise ValueError("num_clusters must be > 0")
    if dims <= 0:
        raise ValueError("dims must be > 0")
    rng = np.random.default_rng(seed)
    centers = rng.standard_normal((num_clusters, dims), dtype=np.float64)
    norms = np.linalg.norm(centers, axis=1, keepdims=True)
    norms = np.where(norms <= 1e-12, 1.0, norms)
    return (centers / norms).astype(np.float32)


def build_cluster_centers(
    *,
    num_clusters: int = DEFAULT_NUM_CLUSTERS,
    dims: int = 384,
    seed: int = DEFAULT_SEED,
    encoder: TextEncoder | None = None,
) -> tuple[NDArray[np.float32], Literal["encoder_track_seeds", "random_normal"]]:
    """Build cluster centers from track summaries (when an encoder is given) or random normal vectors."""
    if encoder is None:
        return generate_cluster_centers(num_clusters=num_clusters, dims=dims, seed=seed), "random_normal"

    track_texts = [f"{summary} Skills: {', '.join(skills)}" for skills, summary in _SKILL_TRACKS]
    base_vecs = encoder.encode_documents(track_texts, batch_size=len(track_texts)).astype(np.float64)
    rng = np.random.default_rng(seed)
    centers = np.empty((num_clusters, dims), dtype=np.float64)
    for idx in range(num_clusters):
        base = base_vecs[idx % len(track_texts)].copy()
        if idx >= len(track_texts):
            base += (0.20 / math.sqrt(dims)) * rng.standard_normal(dims)
        norm = float(np.linalg.norm(base))
        centers[idx] = base / (norm if norm > 1e-12 else 1.0)
    return centers.astype(np.float32), "encoder_track_seeds"


def generate_clustered_unit_vectors(
    count: int,
    *,
    centers: NDArray[np.float32],
    cluster_ids: NDArray[np.int64],
    sigma: float = DEFAULT_CLUSTER_SIGMA,
    seed: int = DEFAULT_SEED,
) -> NDArray[np.float32]:
    """Generate `count` unit vectors clustered around `centers[cluster_ids]` with Gaussian noise."""
    if count < 0:
        raise ValueError("count must be >= 0")
    if sigma < 0.0:
        raise ValueError("sigma must be >= 0")
    if count == 0:
        return np.empty((0, centers.shape[1]), dtype=np.float32)
    if len(cluster_ids) != count:
        raise ValueError(f"Expected {count} cluster_ids, got {len(cluster_ids)}")

    rng = np.random.default_rng(seed)
    dims = centers.shape[1]
    base = centers[cluster_ids].astype(np.float64, copy=True)
    if sigma > 0.0:
        # Scale component std by 1/sqrt(dims) so expected ||noise|| ~= sigma regardless of dims.
        base += (sigma / math.sqrt(dims)) * rng.standard_normal(base.shape)
    norms = np.linalg.norm(base, axis=1, keepdims=True)
    zero_mask = norms[:, 0] <= 1e-12
    if np.any(zero_mask):
        base[zero_mask, 0] = 1.0
        norms = np.linalg.norm(base, axis=1, keepdims=True)
    return (base / norms).astype(np.float32)


def _format_pg_text_array(values: Sequence[str] | None) -> list[str] | None:
    if values is None:
        return None
    return [str(v) for v in values]


def _format_halfvec_copy_literal(vector: Sequence[float] | NDArray[np.float32]) -> str:
    arr = np.asarray(vector, dtype=np.float32)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError("Embedding vector must be non-empty 1-D")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Embedding vector contains non-finite values")
    return "[" + ",".join(f"{float(v):.6f}" for v in arr) + "]"


def _build_synthetic_description(idx: int, *, company: str, title: str, skills: Sequence[str], summary: str) -> str:
    skill_line = ", ".join(skills)
    s0 = _BODY_SECTIONS[idx % len(_BODY_SECTIONS)]
    s1 = _BODY_SECTIONS[(idx + 1) % len(_BODY_SECTIONS)]
    s2 = _BODY_SECTIONS[(idx + 2) % len(_BODY_SECTIONS)]
    s3 = _BODY_SECTIONS[(idx + 3) % len(_BODY_SECTIONS)]
    s4 = _BODY_SECTIONS[(idx + 4) % len(_BODY_SECTIONS)]
    return (
        f"SYNTHETIC made-up benchmark posting #{idx + 1} for {company}. Role: {title}. "
        f"{summary} Key skills: {skill_line}.\n\n"
        f"{s0}\n\n{s1}\n\n{s2}\n\n{s3}\n\n{s4}"
    )


def count_real_postings_in_db(conn: Connection[TupleRow]) -> int:
    """Return the count of non-synthetic rows in `postings` on `conn`."""
    row = conn.execute(
        """
        SELECT count(*)
        FROM postings p
        JOIN sources s ON s.id = p.source_id
        WHERE s.kind <> 'synthetic'
        """
    ).fetchone()
    return int(row[0]) if row is not None else 0


def read_real_postings_from_db(
    conn: Connection[TupleRow],
    *,
    limit: int,
    model_id: int,
) -> list[RealPostingRecord]:
    """Read up to `limit` active canonical non-synthetic postings (and their embeddings) from `conn`."""
    if limit <= 0:
        return []
    rows = conn.execute(
        """
        SELECT
            s.kind,
            s.board_token,
            s.display_name,
            p.external_id,
            p.url,
            p.apply_url,
            p.title,
            p.company,
            p.company_norm,
            p.location_raw,
            p.description,
            p.posted_at,
            p.first_seen_at,
            p.last_seen_at,
            p.content_hash,
            p.title_norm,
            p.role_family,
            p.seniority,
            p.min_years,
            p.remote_type,
            p.countries,
            p.cities,
            p.eligible_countries,
            p.salary_min_inr,
            p.salary_max_inr,
            p.visa_sponsorship,
            p.skills,
            e.embedding::real[],
            e.content_hash
        FROM postings p
        JOIN sources s ON s.id = p.source_id
        LEFT JOIN posting_embeddings e
               ON e.posting_id = p.id AND e.model_id = %(model_id)s
        WHERE s.kind <> 'synthetic'
          AND p.status = 'active'
          AND p.canonical_id IS NULL
        ORDER BY p.id ASC
        LIMIT %(limit)s
        """,
        {"model_id": model_id, "limit": limit},
    ).fetchall()

    out: list[RealPostingRecord] = []
    for row in rows:
        out.append(
            RealPostingRecord(
                source_kind=str(row[0]),
                board_token=str(row[1]),
                source_display_name=str(row[2]),
                external_id=str(row[3]),
                url=str(row[4]),
                apply_url=str(row[5]) if row[5] is not None else None,
                title=str(row[6]),
                company=str(row[7]),
                company_norm=str(row[8]),
                location_raw=str(row[9]) if row[9] is not None else None,
                description=str(row[10]),
                posted_at=row[11],
                first_seen_at=row[12],
                last_seen_at=row[13],
                content_hash=bytes(row[14]),
                title_norm=str(row[15]) if row[15] is not None else None,
                role_family=str(row[16]) if row[16] is not None else None,
                seniority=row[17],
                min_years=int(row[18]) if row[18] is not None else None,
                remote_type=row[19],
                countries=[str(x) for x in row[20]] if row[20] is not None else None,
                cities=[str(x) for x in row[21]] if row[21] is not None else None,
                eligible_countries=[str(x) for x in row[22]] if row[22] is not None else None,
                salary_min_inr=int(row[23]) if row[23] is not None else None,
                salary_max_inr=int(row[24]) if row[24] is not None else None,
                visa_sponsorship=row[25],
                skills=[str(x) for x in row[26]] if row[26] is not None else [],
                embedding=[float(x) for x in row[27]] if row[27] is not None else None,
                embedding_content_hash=bytes(row[28]) if row[28] is not None else None,
            )
        )
    return out


def read_real_postings_from_snapshot(
    *,
    parquet_path: Path = DEFAULT_SNAPSHOT_PARQUET_PATH,
    manifest_path: Path = DEFAULT_SNAPSHOT_MANIFEST_PATH,
    limit: int,
    model_id: int,
) -> list[RealPostingRecord]:
    """Read up to `limit` real postings from a verified non-synthetic corpus snapshot if present."""
    if limit <= 0 or not parquet_path.is_file() or not manifest_path.is_file():
        return []
    snapshot = load_snapshot(parquet_path=parquet_path, manifest_path=manifest_path)
    if snapshot.manifest.is_synthetic:
        return []
    out: list[RealPostingRecord] = []
    for p in snapshot.postings:
        if p.source_kind == SYNTHETIC_BENCH_KIND:
            continue
        emb = p.embedding if p.model_id == model_id else None
        emb_hash = p.embedding_content_hash if p.model_id == model_id else None
        out.append(
            RealPostingRecord(
                source_kind=p.source_kind,
                board_token=p.board_token,
                source_display_name=p.source_display_name,
                external_id=p.external_id,
                url=p.url,
                apply_url=p.apply_url,
                title=p.title,
                company=p.company,
                company_norm=p.company_norm,
                location_raw=p.location_raw,
                description=p.description,
                posted_at=p.posted_at,
                first_seen_at=p.first_seen_at,
                last_seen_at=p.last_seen_at,
                content_hash=p.content_hash,
                title_norm=p.title_norm,
                role_family=p.role_family,
                seniority=p.seniority,
                min_years=p.min_years,
                remote_type=p.remote_type,
                countries=p.countries,
                cities=p.cities,
                eligible_countries=p.eligible_countries,
                salary_min_inr=p.salary_min_inr,
                salary_max_inr=p.salary_max_inr,
                visa_sponsorship=p.visa_sponsorship,
                skills=list(p.skills),
                embedding=emb,
                embedding_content_hash=emb_hash,
            )
        )
        if len(out) >= limit:
            break
    return out


def discover_real_postings(
    *,
    limit: int,
    model_id: int,
    source_database_url: str | None = None,
    snapshot_parquet: Path = DEFAULT_SNAPSHOT_PARQUET_PATH,
    snapshot_manifest: Path = DEFAULT_SNAPSHOT_MANIFEST_PATH,
) -> tuple[list[RealPostingRecord], Literal["none", "database", "snapshot"]]:
    """Load real postings from `source_database_url` first if present, else from a non-synthetic snapshot."""
    if limit <= 0:
        return [], "none"
    if source_database_url and source_database_url.strip():
        try:
            with psycopg.connect(source_database_url.strip()) as src_conn:
                if count_real_postings_in_db(src_conn) > 0:
                    real = read_real_postings_from_db(src_conn, limit=limit, model_id=model_id)
                    if real:
                        return real, "database"
        except psycopg.Error:
            pass
    snap = read_real_postings_from_snapshot(
        parquet_path=snapshot_parquet,
        manifest_path=snapshot_manifest,
        limit=limit,
        model_id=model_id,
    )
    if snap:
        return snap, "snapshot"
    return [], "none"


def _copy_batch(
    conn: Connection[TupleRow],
    *,
    posting_rows: Sequence[tuple[object, ...]],
    vector_rows: Sequence[tuple[int, str, int, bytes, NDArray[np.float32] | Sequence[float]]],
) -> None:
    if not posting_rows:
        return
    prev_row = conn.execute("SELECT COALESCE(max(id), 0) FROM postings").fetchone()
    prev_max_id = int(prev_row[0]) if prev_row is not None else 0

    with (
        conn.cursor() as cur,
        cur.copy(
            """
            COPY postings (
                source_id, external_id, url, apply_url, title, company, company_norm,
                location_raw, description, posted_at, first_seen_at, last_seen_at,
                content_hash, status, missing_runs, canonical_id, title_norm,
                role_family, seniority, min_years, remote_type, countries, cities,
                eligible_countries, salary_min_inr, salary_max_inr, visa_sponsorship, skills
            ) FROM STDIN
            """
        ) as copy,
    ):
        for row in posting_rows:
            copy.write_row(row)

    id_rows = conn.execute(
        """
        SELECT source_id, external_id, id
        FROM postings
        WHERE id > %(prev_max_id)s
        """,
        {"prev_max_id": prev_max_id},
    ).fetchall()
    id_map = {(int(r[0]), str(r[1])): int(r[2]) for r in id_rows}
    if len(id_map) != len(posting_rows):
        raise RuntimeError(f"Expected {len(posting_rows)} inserted posting IDs after COPY, found {len(id_map)}")

    with (
        conn.cursor() as cur,
        cur.copy("COPY posting_embeddings (posting_id, model_id, content_hash, embedding) FROM STDIN") as copy,
    ):
        for source_id, external_id, row_model_id, emb_hash, vec in vector_rows:
            posting_id = id_map[(source_id, external_id)]
            copy.write_row((posting_id, row_model_id, emb_hash, _format_halfvec_copy_literal(vec)))


def load_synthetic_corpus(
    conn: Connection[TupleRow],
    *,
    target_n: int = DEFAULT_TARGET_COUNT,
    real_postings: Sequence[RealPostingRecord] = (),
    real_source: Literal["none", "database", "snapshot"] = "none",
    encoder: TextEncoder | None = None,
    seed: int = DEFAULT_SEED,
    num_clusters: int = DEFAULT_NUM_CLUSTERS,
    cluster_sigma: float = DEFAULT_CLUSTER_SIGMA,
    batch_size: int = DEFAULT_COPY_BATCH_SIZE,
) -> LoadSummary:
    """Populate a throwaway database with real postings (if any) plus made-up postings up to `target_n`."""
    if target_n <= 0:
        raise ValueError("target_n must be > 0")
    if batch_size <= 0:
        raise ValueError("batch_size must be > 0")

    existing_real = count_real_postings_in_db(conn)
    if existing_real > 0:
        raise UnsafeTargetDatabaseError(
            f"Target database already contains {existing_real} non-synthetic postings. "
            "Benchmarks must run against a throwaway database."
        )

    t0 = time.perf_counter()
    limits = load_limits()
    emb_cfg = limits.embedding
    ensure_embedding_model(conn, emb_cfg)

    selected_real = list(real_postings[:target_n])
    synthetic_needed = max(0, target_n - len(selected_real))

    source_id_cache: dict[tuple[str, str, str], int] = {}

    def _get_source_id(kind: str, token: str, display_name: str) -> int:
        key = (kind, token, display_name)
        cached = source_id_cache.get(key)
        if cached is not None:
            return cached
        sid = ensure_source(
            conn,
            BoardConfig(kind=kind, slug=token, name=display_name, enabled=False),
        )
        source_id_cache[key] = sid
        return sid

    centers, cluster_basis = build_cluster_centers(
        num_clusters=num_clusters,
        dims=emb_cfg.dims,
        seed=seed,
        encoder=encoder,
    )
    real_vectors_count = 0
    synthetic_vectors_count = 0
    desc_chars_total = 0

    posting_batch: list[tuple[object, ...]] = []
    vector_batch: list[tuple[int, str, int, bytes, NDArray[np.float32] | Sequence[float]]] = []

    def _flush() -> None:
        if posting_batch:
            _copy_batch(
                conn,
                posting_rows=posting_batch,
                vector_rows=vector_batch,
            )
            posting_batch.clear()
            vector_batch.clear()

    # 1. Load real postings first (if present).
    for idx, rp in enumerate(selected_real):
        sid = _get_source_id(rp.source_kind, rp.board_token, rp.source_display_name)
        desc_chars_total += len(rp.description)

        vec: NDArray[np.float32] | Sequence[float]
        if rp.embedding is not None and len(rp.embedding) == emb_cfg.dims:
            vec = rp.embedding
            real_vectors_count += 1
        elif encoder is not None:
            doc_summary = f"{rp.title} | {rp.company} | {' '.join(rp.skills)} | {rp.description[:1500]}"
            vec = encoder.encode_document(doc_summary)
            real_vectors_count += 1
        else:
            cluster_id = np.array([idx % num_clusters], dtype=np.int64)
            vec = generate_clustered_unit_vectors(
                1, centers=centers, cluster_ids=cluster_id, sigma=cluster_sigma, seed=seed + 10_000 + idx
            )[0]
            synthetic_vectors_count += 1

        posting_batch.append(
            (
                sid,
                rp.external_id,
                rp.url,
                rp.apply_url,
                rp.title,
                rp.company,
                rp.company_norm,
                rp.location_raw,
                rp.description,
                rp.posted_at,
                rp.first_seen_at,
                rp.last_seen_at,
                rp.content_hash,
                "active",
                0,
                None,
                rp.title_norm,
                rp.role_family,
                rp.seniority,
                rp.min_years,
                rp.remote_type,
                _format_pg_text_array(rp.countries),
                _format_pg_text_array(rp.cities),
                _format_pg_text_array(rp.eligible_countries),
                rp.salary_min_inr,
                rp.salary_max_inr,
                rp.visa_sponsorship,
                list(rp.skills),
            )
        )
        vector_batch.append(
            (
                sid,
                rp.external_id,
                emb_cfg.model_id,
                rp.embedding_content_hash or rp.content_hash,
                vec,
            )
        )
        if len(posting_batch) >= batch_size:
            _flush()

    _flush()

    # 2. Fill remaining postings up to `target_n` with made-up postings & clustered random unit vectors.
    if synthetic_needed > 0:
        syn_sid = _get_source_id(SYNTHETIC_BENCH_KIND, SYNTHETIC_BENCH_BOARD_SLUG, SYNTHETIC_BENCH_DISPLAY_NAME)
        run_tag = uuid.uuid4().hex[:8]
        for start in range(0, synthetic_needed, batch_size):
            end = min(synthetic_needed, start + batch_size)
            chunk_len = end - start
            cluster_ids = np.array([(i % num_clusters) for i in range(start, end)], dtype=np.int64)
            chunk_vecs = generate_clustered_unit_vectors(
                chunk_len,
                centers=centers,
                cluster_ids=cluster_ids,
                sigma=cluster_sigma,
                seed=seed + 1 + (start // batch_size),
            )
            for offset, idx in enumerate(range(start, end)):
                company = _COMPANIES[idx % len(_COMPANIES)]
                company_norm = company.lower()
                title, role_family, seniority, min_years = _TITLES_AND_META[
                    (idx * 3 + idx // len(_COMPANIES)) % len(_TITLES_AND_META)
                ]
                skills, summary = _SKILL_TRACKS[idx % len(_SKILL_TRACKS)]
                location_raw, remote_type, countries, cities, eligible = _LOCATIONS[
                    (idx * 5 + idx // 11) % len(_LOCATIONS)
                ]
                sal_min, sal_max = _SALARIES[(idx * 7 + idx // 13) % len(_SALARIES)]
                description = _build_synthetic_description(
                    idx, company=company, title=title, skills=skills, summary=summary
                )
                desc_chars_total += len(description)

                ext_id = f"bench-{run_tag}-{idx + 1:06d}"
                posted_at = _BASE_TIME - timedelta(hours=(idx * 3) % (24 * 60))
                content_hash = hashlib.sha256(f"bench-synthetic-{seed}-{idx}".encode()).digest()

                posting_batch.append(
                    (
                        syn_sid,
                        ext_id,
                        f"https://example.invalid/jobs/{ext_id}",
                        f"https://example.invalid/jobs/{ext_id}/apply",
                        title,
                        company,
                        company_norm,
                        location_raw,
                        description,
                        posted_at,
                        _BASE_TIME,
                        _BASE_TIME,
                        content_hash,
                        "active",
                        0,
                        None,
                        title.lower(),
                        role_family,
                        seniority,
                        min_years,
                        remote_type,
                        _format_pg_text_array(countries),
                        _format_pg_text_array(cities),
                        _format_pg_text_array(eligible),
                        sal_min,
                        sal_max,
                        None,
                        list(skills),
                    )
                )
                vector_batch.append((syn_sid, ext_id, emb_cfg.model_id, content_hash, chunk_vecs[offset]))
                synthetic_vectors_count += 1
            _flush()

    refresh_lexeme_df(conn)
    conn.commit()
    with conn.transaction():
        conn.execute("ANALYZE postings")
        conn.execute("ANALYZE posting_embeddings")
        conn.execute("ANALYZE lexeme_df")

    total_loaded = len(selected_real) + synthetic_needed
    if real_vectors_count > 0 and synthetic_vectors_count > 0:
        vector_method: Literal[
            "real_embeddings",
            "clustered_random_unit_vectors",
            "mixed_real_and_clustered_random_unit",
        ] = "mixed_real_and_clustered_random_unit"
    elif real_vectors_count > 0:
        vector_method = "real_embeddings"
    else:
        vector_method = "clustered_random_unit_vectors"

    return LoadSummary(
        target_postings=target_n,
        total_postings=total_loaded,
        real_postings=len(selected_real),
        synthetic_postings=synthetic_needed,
        real_source=real_source if selected_real else "none",
        real_vectors=real_vectors_count,
        synthetic_vectors=synthetic_vectors_count,
        vector_method=vector_method,
        cluster_count=num_clusters if synthetic_vectors_count > 0 else None,
        cluster_sigma=cluster_sigma if synthetic_vectors_count > 0 else None,
        cluster_basis=cluster_basis if synthetic_vectors_count > 0 else None,
        seed=seed,
        avg_description_chars=round(desc_chars_total / total_loaded, 1) if total_loaded > 0 else 0.0,
        load_seconds=round(time.perf_counter() - t0, 2),
        embedding_model_id=emb_cfg.model_id,
        embedding_dims=emb_cfg.dims,
    )


def _replace_database_name(database_url: str, db_name: str) -> str:
    if not _SAFE_DB_NAME_RE.match(db_name):
        raise ValueError(f"Unsafe database identifier: {db_name!r}")
    return make_url(database_url).set(database=db_name).render_as_string(hide_password=False)


def _run_alembic_upgrade(target_url: str) -> None:
    cfg = AlembicConfig()
    cfg.set_main_option("script_location", str(PROJECT_ROOT / "src" / "jobmatch" / "db" / "migrations"))
    cfg.set_main_option("prepend_sys_path", str(PROJECT_ROOT))
    cfg.set_main_option("path_separator", "os")
    cfg.attributes["database_url"] = target_url
    alembic_command.upgrade(cfg, "head")


@dataclass(frozen=True)
class BenchDatabase:
    """Handle to an isolated temporary Postgres database created for a benchmark run."""

    database_url: str
    database_name: str
    pool: ConnectionPool[Connection[TupleRow]]


@contextmanager
def temporary_bench_database(server_database_url: str) -> Iterator[BenchDatabase]:
    """Create a fresh temporary database (`jm_bench_*`), run migrations, and drop it on exit."""
    db_name = f"jm_bench_{os.getpid()}_{uuid.uuid4().hex[:8]}"
    if not _SAFE_DB_NAME_RE.match(db_name):
        raise ValueError(f"Unsafe database identifier: {db_name!r}")

    with psycopg.connect(server_database_url, autocommit=True) as admin_conn:
        admin_conn.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(db_name)))

    temp_url = _replace_database_name(server_database_url, db_name)
    pool: ConnectionPool[Connection[TupleRow]] | None = None
    try:
        _run_alembic_upgrade(temp_url)
        pool = create_pool(temp_url, min_size=1, max_size=4, timeout=10.0)
        yield BenchDatabase(database_url=temp_url, database_name=db_name, pool=pool)
    finally:
        if pool is not None:
            pool.close(timeout=2.0)
        with psycopg.connect(server_database_url, autocommit=True) as admin_conn:
            admin_conn.execute(
                "SELECT pg_terminate_backend(pid) FROM pg_stat_activity WHERE datname = %s AND pid <> pg_backend_pid()",
                (db_name,),
            )
            admin_conn.execute(sql.SQL("DROP DATABASE IF EXISTS {}").format(sql.Identifier(db_name)))


def resolve_database_url(cli_value: str | None) -> str:
    """Resolve Postgres connection URL from CLI option, env, or `.env` settings."""
    if cli_value and cli_value.strip():
        return cli_value.strip()
    env_url = os.environ.get("DATABASE_URL", "").strip()
    if env_url:
        return env_url
    cfg_url = (load_config().settings.database_url or "").strip()
    return cfg_url


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--database-url", default="")
    parser.add_argument("--source-database-url", default="")
    parser.add_argument("--snapshot-parquet", type=Path, default=DEFAULT_SNAPSHOT_PARQUET_PATH)
    parser.add_argument("--snapshot-manifest", type=Path, default=DEFAULT_SNAPSHOT_MANIFEST_PATH)
    parser.add_argument("--n", type=int, default=DEFAULT_TARGET_COUNT)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--clusters", type=int, default=DEFAULT_NUM_CLUSTERS)
    parser.add_argument("--sigma", type=float, default=DEFAULT_CLUSTER_SIGMA)
    parser.add_argument("--no-real", action="store_true", help="Ignore real postings and load 100% made-up data.")
    args = parser.parse_args(argv)

    db_url = resolve_database_url(args.database_url)
    if not db_url:
        print("DATABASE_URL must be set or passed via --database-url", file=sys.stderr)
        return 2

    emb_cfg = load_limits().embedding
    active_encoder = select_seed_encoder(emb_cfg)[0]
    if args.no_real:
        real_postings: list[RealPostingRecord] = []
        real_source: Literal["none", "database", "snapshot"] = "none"
    else:
        real_postings, real_source = discover_real_postings(
            limit=args.n,
            model_id=emb_cfg.model_id,
            source_database_url=args.source_database_url or None,
            snapshot_parquet=args.snapshot_parquet,
            snapshot_manifest=args.snapshot_manifest,
        )

    try:
        with psycopg.connect(db_url) as conn:
            summary = load_synthetic_corpus(
                conn,
                target_n=args.n,
                real_postings=real_postings,
                real_source=real_source,
                encoder=active_encoder,
                seed=args.seed,
                num_clusters=args.clusters,
                cluster_sigma=args.sigma,
            )
    except (UnsafeTargetDatabaseError, ValueError, psycopg.Error) as exc:
        print(f"Cannot load synthetic corpus: {exc}", file=sys.stderr)
        return 1

    print(summary.model_dump_json(indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
