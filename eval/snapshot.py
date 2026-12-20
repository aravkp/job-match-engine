"""Corpus snapshot export, integrity verification, and isolated temporary database loading."""

from __future__ import annotations

import hashlib
import json
import os
import re
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import psycopg
import pyarrow as pa
import pyarrow.parquet as pq
from alembic import command as alembic_command
from alembic.config import Config as AlembicConfig
from psycopg import Connection, sql
from psycopg.rows import TupleRow
from psycopg_pool import ConnectionPool
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy.engine import make_url

from jobmatch.config import PROJECT_ROOT, load_limits
from jobmatch.db.pool import create_pool
from jobmatch.db.sql import get_query
from jobmatch.embed.handler import format_halfvec_literal
from jobmatch.ingest.maintenance import refresh_lexeme_df
from jobmatch.models.extraction import Seniority, VisaSponsorship
from jobmatch.models.posting import RemoteType

DEFAULT_SNAPSHOT_PARQUET_PATH = PROJECT_ROOT / "eval" / "private" / "corpus.parquet"
DEFAULT_SNAPSHOT_MANIFEST_PATH = PROJECT_ROOT / "eval" / "snapshot_manifest.json"
_SAFE_DB_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_READ_CHUNK_BYTES = 1024 * 1024

SNAPSHOT_PARQUET_SCHEMA = pa.schema(
    [
        pa.field("posting_id", pa.int64(), nullable=False),
        pa.field("source_kind", pa.string(), nullable=False),
        pa.field("board_token", pa.string(), nullable=False),
        pa.field("source_display_name", pa.string(), nullable=False),
        pa.field("external_id", pa.string(), nullable=False),
        pa.field("url", pa.string(), nullable=False),
        pa.field("apply_url", pa.string(), nullable=True),
        pa.field("title", pa.string(), nullable=False),
        pa.field("company", pa.string(), nullable=False),
        pa.field("company_norm", pa.string(), nullable=False),
        pa.field("location_raw", pa.string(), nullable=True),
        pa.field("description", pa.string(), nullable=False),
        pa.field("posted_at", pa.timestamp("us", tz="UTC"), nullable=True),
        pa.field("first_seen_at", pa.timestamp("us", tz="UTC"), nullable=False),
        pa.field("last_seen_at", pa.timestamp("us", tz="UTC"), nullable=False),
        pa.field("content_hash", pa.binary(), nullable=False),
        pa.field("title_norm", pa.string(), nullable=True),
        pa.field("role_family", pa.string(), nullable=True),
        pa.field("seniority", pa.string(), nullable=True),
        pa.field("min_years", pa.int32(), nullable=True),
        pa.field("remote_type", pa.string(), nullable=True),
        pa.field("countries", pa.list_(pa.string()), nullable=True),
        pa.field("cities", pa.list_(pa.string()), nullable=True),
        pa.field("eligible_countries", pa.list_(pa.string()), nullable=True),
        pa.field("salary_min_inr", pa.int64(), nullable=True),
        pa.field("salary_max_inr", pa.int64(), nullable=True),
        pa.field("visa_sponsorship", pa.string(), nullable=True),
        pa.field("skills", pa.list_(pa.string()), nullable=False),
        pa.field("model_id", pa.int32(), nullable=True),
        pa.field("embedding_content_hash", pa.binary(), nullable=True),
        pa.field("embedding", pa.list_(pa.float32()), nullable=True),
    ]
)


class SnapshotIntegrityError(ValueError):
    """Raised when a snapshot Parquet file fails SHA-256 or manifest verification."""


class EmbeddingModelInfo(BaseModel):
    """Pinned embedding model metadata stored inside snapshot manifests."""

    model_config = ConfigDict(extra="forbid")

    id: int = Field(gt=0)
    name: str = Field(min_length=1)
    dims: int = Field(gt=0)
    file_sha256: str = Field(min_length=1)
    doc_template: str = Field(min_length=1)


class SnapshotManifest(BaseModel):
    """Public metadata manifest for a private Parquet corpus snapshot (contains no posting text)."""

    model_config = ConfigDict(extra="forbid")

    schema_version: int = 1
    created_at: datetime
    git_commit: str = Field(min_length=1)
    parquet_file: str = Field(min_length=1)
    parquet_sha256: str = Field(min_length=64, max_length=64)
    posting_count: int = Field(ge=0)
    embedded_count: int = Field(ge=0)
    is_synthetic: bool = False
    synthetic_fake_encoder: bool = False
    model_ids: list[int] = Field(default_factory=list)
    embedding_models: list[EmbeddingModelInfo] = Field(default_factory=list)
    posting_ids: list[int] = Field(default_factory=list)
    content_hashes: list[str] = Field(default_factory=list)


class SnapshotPosting(BaseModel):
    """Single active canonical posting restored from a verified corpus snapshot."""

    model_config = ConfigDict(extra="forbid")

    posting_id: int = Field(gt=0)
    source_kind: str
    board_token: str
    source_display_name: str
    external_id: str
    url: str
    apply_url: str | None = None
    title: str
    company: str
    company_norm: str
    location_raw: str | None = None
    description: str
    posted_at: datetime | None = None
    first_seen_at: datetime
    last_seen_at: datetime
    content_hash: bytes
    title_norm: str | None = None
    role_family: str | None = None
    seniority: Seniority | None = None
    min_years: int | None = None
    remote_type: RemoteType | None = None
    countries: list[str] | None = None
    cities: list[str] | None = None
    eligible_countries: list[str] | None = None
    salary_min_inr: int | None = None
    salary_max_inr: int | None = None
    visa_sponsorship: VisaSponsorship | None = None
    skills: list[str] = Field(default_factory=list)
    model_id: int | None = None
    embedding_content_hash: bytes | None = None
    embedding: list[float] | None = None


class LoadedSnapshot(BaseModel):
    """Verified corpus snapshot loaded from Parquet + manifest."""

    model_config = ConfigDict(extra="forbid")

    manifest: SnapshotManifest
    postings: list[SnapshotPosting]


@dataclass(frozen=True)
class EvalDatabase:
    """Handle to an isolated temporary Postgres database loaded from a snapshot."""

    database_url: str
    database_name: str
    pool: ConnectionPool[Connection[TupleRow]]


def compute_file_sha256(path: Path) -> str:
    """Compute the lowercase hexadecimal SHA-256 digest of a file."""
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(_READ_CHUNK_BYTES):
            hasher.update(chunk)
    return hasher.hexdigest()


def current_git_commit(repo_root: Path = PROJECT_ROOT) -> str:
    """Return the current git HEAD commit hash, or 'unknown' outside a git checkout."""
    git_dir = repo_root / ".git"
    head_file = git_dir / "HEAD"
    if not head_file.is_file():
        return "unknown"
    head_text = head_file.read_text(encoding="utf-8").strip()
    if not head_text:
        return "unknown"
    if not head_text.startswith("ref:"):
        return head_text
    ref_name = head_text[4:].strip()
    ref_file = git_dir / ref_name
    if ref_file.is_file():
        commit = ref_file.read_text(encoding="utf-8").strip()
        if commit:
            return commit
    packed_refs = git_dir / "packed-refs"
    if packed_refs.is_file():
        for line in packed_refs.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith("#") or stripped.startswith("^"):
                continue
            parts = stripped.split(" ", 1)
            if len(parts) == 2 and parts[1] == ref_name:
                return parts[0]
    return "unknown"


def _relative_display_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return path.name


def _ensure_utc_dt(value: datetime | None) -> datetime | None:
    if value is None:
        return None
    if value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value.astimezone(UTC)


def write_snapshot_files(
    postings: list[SnapshotPosting],
    *,
    embedding_models: list[EmbeddingModelInfo],
    parquet_path: Path = DEFAULT_SNAPSHOT_PARQUET_PATH,
    manifest_path: Path = DEFAULT_SNAPSHOT_MANIFEST_PATH,
    created_at: datetime | None = None,
    git_commit: str | None = None,
    is_synthetic: bool = False,
    synthetic_fake_encoder: bool = False,
) -> SnapshotManifest:
    """Write a snapshot Parquet file and its public SHA-256 manifest."""
    resolved_created_at = _ensure_utc_dt(created_at) or datetime.now(UTC)
    resolved_commit = git_commit if git_commit is not None else current_git_commit()
    ordered_postings = sorted(postings, key=lambda p: p.posting_id)

    model_ids = sorted({p.model_id for p in ordered_postings if p.model_id is not None})
    embedded_count = sum(1 for p in ordered_postings if p.embedding is not None)

    columns: dict[str, list[Any]] = {field.name: [] for field in SNAPSHOT_PARQUET_SCHEMA}
    for item in ordered_postings:
        columns["posting_id"].append(item.posting_id)
        columns["source_kind"].append(item.source_kind)
        columns["board_token"].append(item.board_token)
        columns["source_display_name"].append(item.source_display_name)
        columns["external_id"].append(item.external_id)
        columns["url"].append(item.url)
        columns["apply_url"].append(item.apply_url)
        columns["title"].append(item.title)
        columns["company"].append(item.company)
        columns["company_norm"].append(item.company_norm)
        columns["location_raw"].append(item.location_raw)
        columns["description"].append(item.description)
        columns["posted_at"].append(_ensure_utc_dt(item.posted_at))
        columns["first_seen_at"].append(_ensure_utc_dt(item.first_seen_at))
        columns["last_seen_at"].append(_ensure_utc_dt(item.last_seen_at))
        columns["content_hash"].append(item.content_hash)
        columns["title_norm"].append(item.title_norm)
        columns["role_family"].append(item.role_family)
        columns["seniority"].append(item.seniority)
        columns["min_years"].append(item.min_years)
        columns["remote_type"].append(item.remote_type)
        columns["countries"].append(item.countries)
        columns["cities"].append(item.cities)
        columns["eligible_countries"].append(item.eligible_countries)
        columns["salary_min_inr"].append(item.salary_min_inr)
        columns["salary_max_inr"].append(item.salary_max_inr)
        columns["visa_sponsorship"].append(item.visa_sponsorship)
        columns["skills"].append(list(item.skills))
        columns["model_id"].append(item.model_id)
        columns["embedding_content_hash"].append(item.embedding_content_hash)
        columns["embedding"].append(item.embedding)

    schema_metadata: dict[bytes, bytes] = {
        b"jobmatch_snapshot_version": b"1",
        b"jobmatch_created_at": resolved_created_at.isoformat().encode("utf-8"),
        b"jobmatch_git_commit": resolved_commit.encode("utf-8"),
        b"jobmatch_model_ids": json.dumps(model_ids).encode("utf-8"),
        b"jobmatch_embedding_models": json.dumps([m.model_dump(mode="json") for m in embedding_models]).encode("utf-8"),
        b"jobmatch_is_synthetic": b"true" if is_synthetic else b"false",
        b"jobmatch_synthetic_fake_encoder": b"true" if synthetic_fake_encoder else b"false",
    }
    schema_with_meta = SNAPSHOT_PARQUET_SCHEMA.with_metadata(schema_metadata)
    table = pa.Table.from_pydict(columns, schema=schema_with_meta)

    parquet_path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, parquet_path, compression="zstd")
    parquet_sha256 = compute_file_sha256(parquet_path)

    manifest = SnapshotManifest(
        created_at=resolved_created_at,
        git_commit=resolved_commit,
        parquet_file=_relative_display_path(parquet_path),
        parquet_sha256=parquet_sha256,
        posting_count=len(ordered_postings),
        embedded_count=embedded_count,
        is_synthetic=is_synthetic,
        synthetic_fake_encoder=synthetic_fake_encoder,
        model_ids=model_ids,
        embedding_models=sorted(embedding_models, key=lambda m: m.id),
        posting_ids=[p.posting_id for p in ordered_postings],
        content_hashes=[p.content_hash.hex() for p in ordered_postings],
    )
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest.model_dump(mode="json"), indent=2) + "\n", encoding="utf-8")
    return manifest


def export_snapshot(
    conn: Connection[TupleRow],
    *,
    parquet_path: Path = DEFAULT_SNAPSHOT_PARQUET_PATH,
    manifest_path: Path = DEFAULT_SNAPSHOT_MANIFEST_PATH,
    model_id: int | None = None,
    created_at: datetime | None = None,
    git_commit: str | None = None,
    synthetic_fake_encoder: bool = False,
) -> SnapshotManifest:
    """Export all active canonical postings and their embeddings from `conn` to Parquet + manifest."""
    target_model_id = load_limits().embedding.model_id if model_id is None else model_id
    rows = conn.execute(
        get_query("export_snapshot_postings", "eval.sql"),
        {"model_id": target_model_id},
    ).fetchall()

    postings: list[SnapshotPosting] = []
    seen_model_ids: set[int] = set()
    is_synthetic = False

    for row in rows:
        source_kind = str(row[1])
        if source_kind == "synthetic":
            is_synthetic = True
        row_model_id = int(row[28]) if row[28] is not None else None
        if row_model_id is not None:
            seen_model_ids.add(row_model_id)
        emb_hash_raw = row[29]
        emb_raw = row[30]
        postings.append(
            SnapshotPosting(
                posting_id=int(row[0]),
                source_kind=source_kind,
                board_token=str(row[2]),
                source_display_name=str(row[3]),
                external_id=str(row[4]),
                url=str(row[5]),
                apply_url=str(row[6]) if row[6] is not None else None,
                title=str(row[7]),
                company=str(row[8]),
                company_norm=str(row[9]),
                location_raw=str(row[10]) if row[10] is not None else None,
                description=str(row[11]),
                posted_at=_ensure_utc_dt(row[12]),
                first_seen_at=_ensure_utc_dt(row[13]) or datetime.now(UTC),
                last_seen_at=_ensure_utc_dt(row[14]) or datetime.now(UTC),
                content_hash=bytes(row[15]),
                title_norm=str(row[16]) if row[16] is not None else None,
                role_family=str(row[17]) if row[17] is not None else None,
                seniority=row[18],
                min_years=int(row[19]) if row[19] is not None else None,
                remote_type=row[20],
                countries=[str(x) for x in row[21]] if row[21] is not None else None,
                cities=[str(x) for x in row[22]] if row[22] is not None else None,
                eligible_countries=[str(x) for x in row[23]] if row[23] is not None else None,
                salary_min_inr=int(row[24]) if row[24] is not None else None,
                salary_max_inr=int(row[25]) if row[25] is not None else None,
                visa_sponsorship=row[26],
                skills=[str(x) for x in row[27]] if row[27] is not None else [],
                model_id=row_model_id,
                embedding_content_hash=bytes(emb_hash_raw) if emb_hash_raw is not None else None,
                embedding=[float(x) for x in emb_raw] if emb_raw is not None else None,
            )
        )

    embedding_models: list[EmbeddingModelInfo] = []
    if seen_model_ids:
        model_rows = conn.execute(
            get_query("list_snapshot_embedding_models", "eval.sql"),
            {"model_ids": sorted(seen_model_ids)},
        ).fetchall()
        for mrow in model_rows:
            embedding_models.append(
                EmbeddingModelInfo(
                    id=int(mrow[0]),
                    name=str(mrow[1]),
                    dims=int(mrow[2]),
                    file_sha256=str(mrow[3]),
                    doc_template=str(mrow[4]),
                )
            )

    return write_snapshot_files(
        postings,
        embedding_models=embedding_models,
        parquet_path=parquet_path,
        manifest_path=manifest_path,
        created_at=created_at,
        git_commit=git_commit,
        is_synthetic=is_synthetic,
        synthetic_fake_encoder=synthetic_fake_encoder,
    )


def load_snapshot(
    *,
    parquet_path: Path = DEFAULT_SNAPSHOT_PARQUET_PATH,
    manifest_path: Path = DEFAULT_SNAPSHOT_MANIFEST_PATH,
) -> LoadedSnapshot:
    """Load a Parquet snapshot only after verifying its SHA-256 and contents against the manifest."""
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Snapshot manifest not found: {manifest_path}")
    if not parquet_path.is_file():
        raise FileNotFoundError(f"Snapshot Parquet file not found: {parquet_path}")

    manifest_raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest = SnapshotManifest.model_validate(manifest_raw)

    actual_sha256 = compute_file_sha256(parquet_path)
    if actual_sha256 != manifest.parquet_sha256:
        raise SnapshotIntegrityError(
            f"Snapshot SHA-256 mismatch for {parquet_path}: "
            f"manifest expects {manifest.parquet_sha256}, actual is {actual_sha256}"
        )

    table = pq.read_table(parquet_path)
    if table.num_rows != manifest.posting_count:
        raise SnapshotIntegrityError(
            f"Snapshot row count mismatch: manifest expects {manifest.posting_count}, Parquet has {table.num_rows}"
        )

    rows = table.to_pylist()
    postings: list[SnapshotPosting] = []
    for raw_row in rows:
        postings.append(
            SnapshotPosting(
                posting_id=int(raw_row["posting_id"]),
                source_kind=str(raw_row["source_kind"]),
                board_token=str(raw_row["board_token"]),
                source_display_name=str(raw_row["source_display_name"]),
                external_id=str(raw_row["external_id"]),
                url=str(raw_row["url"]),
                apply_url=raw_row["apply_url"],
                title=str(raw_row["title"]),
                company=str(raw_row["company"]),
                company_norm=str(raw_row["company_norm"]),
                location_raw=raw_row["location_raw"],
                description=str(raw_row["description"]),
                posted_at=_ensure_utc_dt(raw_row["posted_at"]),
                first_seen_at=_ensure_utc_dt(raw_row["first_seen_at"]) or datetime.now(UTC),
                last_seen_at=_ensure_utc_dt(raw_row["last_seen_at"]) or datetime.now(UTC),
                content_hash=bytes(raw_row["content_hash"]),
                title_norm=raw_row["title_norm"],
                role_family=raw_row["role_family"],
                seniority=raw_row["seniority"],
                min_years=raw_row["min_years"],
                remote_type=raw_row["remote_type"],
                countries=raw_row["countries"],
                cities=raw_row["cities"],
                eligible_countries=raw_row["eligible_countries"],
                salary_min_inr=raw_row["salary_min_inr"],
                salary_max_inr=raw_row["salary_max_inr"],
                visa_sponsorship=raw_row["visa_sponsorship"],
                skills=list(raw_row["skills"] or []),
                model_id=raw_row["model_id"],
                embedding_content_hash=(
                    bytes(raw_row["embedding_content_hash"]) if raw_row["embedding_content_hash"] is not None else None
                ),
                embedding=list(raw_row["embedding"]) if raw_row["embedding"] is not None else None,
            )
        )

    postings.sort(key=lambda p: p.posting_id)
    actual_ids = [p.posting_id for p in postings]
    actual_hashes = [p.content_hash.hex() for p in postings]
    if actual_ids != manifest.posting_ids or actual_hashes != manifest.content_hashes:
        raise SnapshotIntegrityError("Snapshot posting ids or content hashes do not match the manifest")

    return LoadedSnapshot(manifest=manifest, postings=postings)


def load_snapshot_into_db(conn: Connection[TupleRow], snapshot: LoadedSnapshot) -> None:
    """Populate a clean database with all postings, models, embeddings, and lexeme_df from `snapshot`."""
    for model in snapshot.manifest.embedding_models:
        conn.execute(
            get_query("insert_snapshot_embedding_model", "eval.sql"),
            {
                "id": model.id,
                "name": model.name,
                "dims": model.dims,
                "file_sha256": model.file_sha256,
                "doc_template": model.doc_template,
            },
        )

    source_id_by_key: dict[tuple[str, str, str], int] = {}
    insert_source_sql = get_query("insert_snapshot_source", "eval.sql")
    insert_posting_sql = get_query("insert_snapshot_posting", "eval.sql")
    insert_embedding_sql = get_query("insert_snapshot_posting_embedding", "eval.sql")

    for posting in snapshot.postings:
        src_key = (posting.source_kind, posting.board_token, posting.source_display_name)
        source_id = source_id_by_key.get(src_key)
        if source_id is None:
            src_row = conn.execute(
                insert_source_sql,
                {
                    "kind": posting.source_kind,
                    "board_token": posting.board_token,
                    "display_name": posting.source_display_name,
                },
            ).fetchone()
            if src_row is None:
                raise RuntimeError(f"Failed to insert snapshot source {src_key!r}")
            source_id = int(src_row[0])
            source_id_by_key[src_key] = source_id

        conn.execute(
            insert_posting_sql,
            {
                "id": posting.posting_id,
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
                "first_seen_at": posting.first_seen_at,
                "last_seen_at": posting.last_seen_at,
                "content_hash": posting.content_hash,
                "title_norm": posting.title_norm,
                "role_family": posting.role_family,
                "seniority": posting.seniority,
                "min_years": posting.min_years,
                "remote_type": posting.remote_type,
                "countries": posting.countries,
                "cities": posting.cities,
                "eligible_countries": posting.eligible_countries,
                "salary_min_inr": posting.salary_min_inr,
                "salary_max_inr": posting.salary_max_inr,
                "visa_sponsorship": posting.visa_sponsorship,
                "skills": posting.skills,
            },
        )

        if posting.embedding is not None and posting.model_id is not None:
            conn.execute(
                insert_embedding_sql,
                {
                    "posting_id": posting.posting_id,
                    "model_id": posting.model_id,
                    "content_hash": posting.embedding_content_hash or posting.content_hash,
                    "embedding": format_halfvec_literal(posting.embedding),
                },
            )

    conn.execute(get_query("sync_postings_id_seq", "eval.sql"))
    refresh_lexeme_df(conn)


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


@contextmanager
def temporary_eval_database(server_database_url: str, snapshot: LoadedSnapshot) -> Iterator[EvalDatabase]:
    """Create a fresh temporary database, load `snapshot` into it, and drop it on exit."""
    db_name = f"jm_eval_{os.getpid()}_{uuid.uuid4().hex[:8]}"
    if not _SAFE_DB_NAME_RE.match(db_name):
        raise ValueError(f"Unsafe database identifier: {db_name!r}")

    with psycopg.connect(server_database_url, autocommit=True) as admin_conn:
        admin_conn.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(db_name)))

    temp_url = _replace_database_name(server_database_url, db_name)
    pool: ConnectionPool[Connection[TupleRow]] | None = None
    try:
        _run_alembic_upgrade(temp_url)
        pool = create_pool(temp_url, min_size=1, max_size=4, timeout=5.0)
        with pool.connection() as conn, conn.transaction():
            load_snapshot_into_db(conn, snapshot)
        yield EvalDatabase(database_url=temp_url, database_name=db_name, pool=pool)
    finally:
        if pool is not None:
            pool.close(timeout=2.0)
        with psycopg.connect(server_database_url, autocommit=True) as admin_conn:
            admin_conn.execute(
                "SELECT pg_terminate_backend(pid) FROM pg_stat_activity WHERE datname = %s AND pid <> pg_backend_pid()",
                (db_name,),
            )
            admin_conn.execute(sql.SQL("DROP DATABASE IF EXISTS {}").format(sql.Identifier(db_name)))
