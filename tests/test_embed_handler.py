"""Tests for the Postgres embed job handler, embedding_models sync, and idempotency."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from datetime import UTC, datetime

import numpy as np
import pytest
from numpy.typing import NDArray
from psycopg import Connection
from psycopg.rows import TupleRow
from psycopg_pool import ConnectionPool

from jobmatch.config import EmbeddingConfig, load_limits
from jobmatch.db import get_query, set_hnsw_search_params
from jobmatch.embed.fetch import ModelFilesMissingError, verify_model_files
from jobmatch.embed.handler import compute_embedding_content_hash, embed_posting, make_embed_handler
from jobmatch.embed.onnx_encoder import OnnxEncoder
from jobmatch.embed.templates import format_document_text
from jobmatch.ingest.adapters.base import BoardConfig
from jobmatch.ingest.normalize import normalize_posting
from jobmatch.ingest.runs import ensure_source
from jobmatch.ingest.upsert import upsert_posting
from jobmatch.models.posting import RawPosting
from jobmatch.queue import ClaimedJob, enqueue_job, get_job
from jobmatch.worker import HandlerRegistry, Worker, create_default_handler_registry


class SpyFakeEncoder:
    """Deterministic unit-length 384-d fake encoder that counts encode_documents calls."""

    def __init__(self, config: EmbeddingConfig | None = None) -> None:
        self._config = load_limits().embedding if config is None else config
        self.encoded_documents: list[str] = []

    @property
    def config(self) -> EmbeddingConfig:
        return self._config

    def _hash_vec(self, text: str) -> NDArray[np.float32]:
        digest = hashlib.sha256(text.encode("utf-8")).digest()
        vals = np.zeros(self._config.dims, dtype=np.float32)
        for idx, b in enumerate(digest):
            vals[idx] = float(b) / 255.0 + 0.1
        norm = float(np.linalg.norm(vals))
        return np.asarray(vals / norm, dtype=np.float32)

    def encode_documents(self, texts: Sequence[str], *, batch_size: int = 32) -> NDArray[np.float32]:
        del batch_size
        self.encoded_documents.extend(texts)
        if not texts:
            return np.empty((0, self._config.dims), dtype=np.float32)
        return np.vstack([self._hash_vec(t) for t in texts]).astype(np.float32)

    def encode_queries(self, queries: Sequence[str], *, batch_size: int = 32) -> NDArray[np.float32]:
        del batch_size
        if not queries:
            return np.empty((0, self._config.dims), dtype=np.float32)
        return np.vstack([self._hash_vec(self._config.query_prefix + q) for q in queries]).astype(np.float32)

    def encode_document(self, text: str) -> NDArray[np.float32]:
        return np.asarray(self.encode_documents([text], batch_size=1)[0], dtype=np.float32)

    def encode_query(self, query: str) -> NDArray[np.float32]:
        return np.asarray(self.encode_queries([query], batch_size=1)[0], dtype=np.float32)


def _insert_sample_posting(
    conn: Connection[TupleRow],
    *,
    external_id: str = "job-embed-1",
    description: str = "SYNTHETIC backend Python and PostgreSQL role.",
) -> tuple[int, bytes]:
    source_id = ensure_source(conn, BoardConfig(kind="greenhouse", slug="examplecorp", name="Examplecorp"))
    raw = RawPosting(
        external_id=external_id,
        url=f"https://example.com/jobs/{external_id}",
        title="Senior Backend Engineer",
        company="Examplecorp",
        location="Bengaluru, India",
        description=description,
        posted_at=datetime(2026, 12, 16, 1, 0, tzinfo=UTC),
        source_kind="greenhouse",
    )
    normalized = normalize_posting(raw)
    result = upsert_posting(conn, source_id, normalized)
    return result.posting_id, normalized.content_hash


def test_embed_handler_writes_halfvec_and_is_idempotent(db_conn: Connection[TupleRow]) -> None:
    posting_id, content_hash = _insert_sample_posting(db_conn)
    db_conn.execute("UPDATE postings SET skills = %s WHERE id = %s", (["python", "postgres"], posting_id))

    encoder = SpyFakeEncoder()
    handler = make_embed_handler(encoder)
    job = ClaimedJob(id=1, kind="embed", payload={"posting_id": posting_id}, attempts=1)

    handler(db_conn, job)
    assert len(encoder.encoded_documents) == 1
    assert encoder.encoded_documents[0] == (
        "Senior Backend Engineer | Examplecorp | python, postgres | SYNTHETIC backend Python and PostgreSQL role."
    )

    model_rows = db_conn.execute("SELECT id, name, dims, file_sha256, doc_template FROM embedding_models").fetchall()
    assert model_rows == [
        (
            encoder.config.model_id,
            encoder.config.name,
            encoder.config.dims,
            encoder.config.files.model.sha256,
            encoder.config.doc_template,
        )
    ]

    emb_rows = db_conn.execute(
        """
        SELECT posting_id, model_id, content_hash, vector_dims(embedding), embedding::text, xmax::text
        FROM posting_embeddings
        """
    ).fetchall()
    expected_doc_hash = compute_embedding_content_hash(
        content_hash,
        doc_text=(
            "Senior Backend Engineer | Examplecorp | python, postgres | SYNTHETIC backend Python and PostgreSQL role."
        ),
    )
    assert len(emb_rows) == 1
    assert emb_rows[0][0] == posting_id
    assert emb_rows[0][1] == encoder.config.model_id
    assert bytes(emb_rows[0][2]) == expected_doc_hash
    assert emb_rows[0][3] == 384

    # Running the embed handler a second time changes nothing and skips re-encoding.
    handler(db_conn, job)
    assert len(encoder.encoded_documents) == 1
    emb_rows_after = db_conn.execute(
        """
        SELECT posting_id, model_id, content_hash, vector_dims(embedding), embedding::text, xmax::text
        FROM posting_embeddings
        """
    ).fetchall()
    assert emb_rows_after == emb_rows

    # Verify vector_search from key_queries.sql reads the written halfvec row via partial HNSW index.
    qvec_literal = "[" + ",".join(f"{float(x):.6f}" for x in encoder.encode_query("Python Postgres")) + "]"
    set_hnsw_search_params(db_conn, ef_search=100, iterative_scan="strict_order")
    search_rows = db_conn.execute(
        get_query("vector_search"),
        {"qvec": qvec_literal, "remote_types": None, "include_unknown": False, "n": 5},
    ).fetchall()
    assert [row[0] for row in search_rows] == [posting_id]


def test_embed_handler_updates_row_when_posting_content_changes(db_conn: Connection[TupleRow]) -> None:
    posting_id, first_hash = _insert_sample_posting(
        db_conn,
        external_id="job-embed-update",
        description="SYNTHETIC initial Go microservices role.",
    )
    encoder = SpyFakeEncoder()
    first_res = embed_posting(db_conn, posting_id=posting_id, encoder=encoder)
    assert first_res.updated is True
    first_vec_row = db_conn.execute(
        "SELECT content_hash, embedding::text FROM posting_embeddings WHERE posting_id = %s",
        (posting_id,),
    ).fetchone()
    first_expected_hash = compute_embedding_content_hash(
        first_hash,
        doc_text="Senior Backend Engineer | Examplecorp | SYNTHETIC initial Go microservices role.",
    )
    assert first_vec_row is not None
    assert bytes(first_vec_row[0]) == first_expected_hash

    updated_id, second_hash = _insert_sample_posting(
        db_conn,
        external_id="job-embed-update",
        description="SYNTHETIC updated Rust storage engine role.",
    )
    assert updated_id == posting_id
    assert second_hash != first_hash

    second_res = embed_posting(db_conn, posting_id=posting_id, encoder=encoder)
    assert second_res.updated is True
    second_vec_row = db_conn.execute(
        "SELECT content_hash, embedding::text FROM posting_embeddings WHERE posting_id = %s",
        (posting_id,),
    ).fetchone()
    second_expected_hash = compute_embedding_content_hash(
        second_hash,
        doc_text="Senior Backend Engineer | Examplecorp | SYNTHETIC updated Rust storage engine role.",
    )
    assert second_vec_row is not None
    assert bytes(second_vec_row[0]) == second_expected_hash
    assert second_vec_row[1] != first_vec_row[1]
    assert len(encoder.encoded_documents) == 2


def test_embed_handler_rejects_mismatched_embedding_model_row(db_conn: Connection[TupleRow]) -> None:
    posting_id, _ = _insert_sample_posting(db_conn, external_id="job-embed-mismatch")
    cfg = load_limits().embedding
    db_conn.execute(
        """
        INSERT INTO embedding_models (id, name, dims, file_sha256, doc_template)
        VALUES (%s, %s, %s, %s, %s)
        """,
        (cfg.model_id, cfg.name, cfg.dims, cfg.files.model.sha256, "old-template"),
    )

    encoder = SpyFakeEncoder(cfg)
    with pytest.raises(ValueError, match="does not match configured model"):
        embed_posting(db_conn, posting_id=posting_id, encoder=encoder)


def test_worker_runs_embed_jobs_twice_idempotently(db_pool: ConnectionPool[Connection[TupleRow]]) -> None:
    with db_pool.connection() as conn, conn.transaction():
        posting_id, content_hash = _insert_sample_posting(conn, external_id="job-worker-embed")
        # Clear enqueued extract job so Worker processes the embed jobs cleanly.
        conn.execute("DELETE FROM jobs WHERE kind = 'extract'")

    encoder = SpyFakeEncoder()
    registry = HandlerRegistry()
    registry.register("embed", make_embed_handler(encoder))
    worker = Worker(db_pool, registry=registry, worker_id="embed-worker")
    assert worker.run_once() == 1

    with db_pool.connection() as conn, conn.transaction():
        second_job = enqueue_job(
            conn,
            kind="embed",
            dedupe_key=f"manual-reembed:{posting_id}",
            payload={"posting_id": posting_id, "content_hash": content_hash.hex()},
        )
        assert second_job is not None

    assert worker.run_once() == 1
    assert len(encoder.encoded_documents) == 1

    with db_pool.connection() as conn:
        job_row = get_job(conn, second_job)
        assert job_row is not None and job_row.status == "done"
        count_row = conn.execute("SELECT count(*) FROM posting_embeddings").fetchone()
        assert count_row == (1,)


@pytest.mark.real_model
def test_default_worker_registry_embeds_with_real_onnx_model(
    db_pool: ConnectionPool[Connection[TupleRow]],
) -> None:
    limits = load_limits()
    try:
        verify_model_files(limits.embedding)
    except ModelFilesMissingError:
        pytest.skip("Pinned ONNX model files missing; run 'jobmatch models fetch'.")

    with db_pool.connection() as conn, conn.transaction():
        posting_id, _ = _insert_sample_posting(conn, external_id="job-real-onnx-worker")
        conn.execute("DELETE FROM jobs WHERE kind = 'extract'")

    registry = create_default_handler_registry()
    worker = Worker(db_pool, registry=registry, kinds=["embed"], worker_id="real-embed-worker")
    assert worker.run_once() == 1

    with db_pool.connection() as conn:
        row = conn.execute(
            "SELECT model_id, vector_dims(embedding), embedding::text FROM posting_embeddings WHERE posting_id = %s",
            (posting_id,),
        ).fetchone()
        assert row is not None
        assert row[0] == limits.embedding.model_id
        assert row[1] == 384

        encoder = OnnxEncoder()
        qvec = encoder.encode_query("Python PostgreSQL backend engineer")
        qvec_literal = "[" + ",".join(f"{float(x):.6f}" for x in qvec) + "]"
        set_hnsw_search_params(conn, ef_search=100, iterative_scan="strict_order")
        hits = conn.execute(
            get_query("vector_search"),
            {"qvec": qvec_literal, "remote_types": None, "include_unknown": False, "n": 5},
        ).fetchall()
        assert len(hits) == 1
        assert hits[0][0] == posting_id
        assert hits[0][1] > 0.5


def test_default_worker_runs_extract_before_embed_with_both_jobs_queued(
    db_pool: ConnectionPool[Connection[TupleRow]],
) -> None:
    with db_pool.connection() as conn, conn.transaction():
        posting_id, content_hash = _insert_sample_posting(
            conn,
            external_id="job-worker-extract-then-embed",
            description="SYNTHETIC role.",
        )

    execution_order: list[str] = []

    def _extract_skills(conn: Connection[TupleRow], job: ClaimedJob) -> None:
        execution_order.append("extract")
        pid = job.payload["posting_id"]
        conn.execute("UPDATE postings SET skills = %s WHERE id = %s", (["python", "postgres"], pid))

    encoder = SpyFakeEncoder()

    def _embed_and_record(conn: Connection[TupleRow], job: ClaimedJob) -> None:
        execution_order.append("embed")
        make_embed_handler(encoder)(conn, job)

    registry = create_default_handler_registry()
    registry.register("extract", _extract_skills, replace=True)
    registry.register("embed", _embed_and_record, replace=True)

    # Default Worker (no kinds override) with both extract and embed queued (nothing deleted).
    worker = Worker(db_pool, registry=registry, worker_id="default-order-worker")
    assert worker.kinds == ("extract", "embed", "dedup")
    assert worker.run_once() == 2
    assert execution_order == ["extract", "embed"]

    expected_doc = "Senior Backend Engineer | Examplecorp | python, postgres | SYNTHETIC role."
    assert encoder.encoded_documents == [expected_doc]

    with db_pool.connection() as conn:
        jobs = conn.execute("SELECT kind, status FROM jobs ORDER BY kind").fetchall()
        assert jobs == [("embed", "done"), ("extract", "done")]
        row = conn.execute(
            "SELECT content_hash, embedding::text FROM posting_embeddings WHERE posting_id = %s",
            (posting_id,),
        ).fetchone()
        assert row is not None
        assert bytes(row[0]) == compute_embedding_content_hash(content_hash, doc_text=expected_doc)


def test_embed_refreshes_when_skills_change_with_same_content_hash_and_is_idempotent_after(
    db_conn: Connection[TupleRow],
) -> None:
    posting_id, content_hash = _insert_sample_posting(
        db_conn,
        external_id="job-skills-staleness",
        description="SYNTHETIC backend systems role.",
    )
    encoder = SpyFakeEncoder()

    # 1. Embed before skills are extracted.
    first_res = embed_posting(db_conn, posting_id=posting_id, encoder=encoder)
    assert first_res.updated is True
    assert encoder.encoded_documents == ["Senior Backend Engineer | Examplecorp | SYNTHETIC backend systems role."]
    first_row = db_conn.execute(
        "SELECT content_hash, embedding::text, xmax::text FROM posting_embeddings WHERE posting_id = %s",
        (posting_id,),
    ).fetchone()
    assert first_row is not None

    # 2. Populate skills without changing postings.content_hash.
    db_conn.execute("UPDATE postings SET skills = %s WHERE id = %s", (["python", "postgres"], posting_id))
    stored_posting_hash = db_conn.execute(
        "SELECT content_hash FROM postings WHERE id = %s",
        (posting_id,),
    ).fetchone()
    assert stored_posting_hash is not None and bytes(stored_posting_hash[0]) == content_hash

    # 3. Re-embed -> staleness detects skill change and updates vector.
    second_res = embed_posting(db_conn, posting_id=posting_id, encoder=encoder)
    assert second_res.updated is True
    expected_doc_with_skills = (
        "Senior Backend Engineer | Examplecorp | python, postgres | SYNTHETIC backend systems role."
    )
    assert encoder.encoded_documents[-1] == expected_doc_with_skills
    assert len(encoder.encoded_documents) == 2

    second_row = db_conn.execute(
        "SELECT content_hash, embedding::text, xmax::text FROM posting_embeddings WHERE posting_id = %s",
        (posting_id,),
    ).fetchone()
    assert second_row is not None
    assert bytes(second_row[0]) == compute_embedding_content_hash(content_hash, doc_text=expected_doc_with_skills)
    assert second_row[1] != first_row[1]

    # 4. Run once more with unchanged skills and content_hash -> no change and encoder not called.
    third_res = embed_posting(db_conn, posting_id=posting_id, encoder=encoder)
    assert third_res.updated is False
    assert len(encoder.encoded_documents) == 2
    third_row = db_conn.execute(
        "SELECT content_hash, embedding::text, xmax::text FROM posting_embeddings WHERE posting_id = %s",
        (posting_id,),
    ).fetchone()
    assert third_row == second_row


@pytest.mark.real_model
def test_default_worker_extract_before_embed_uses_real_onnx_with_skills(
    db_pool: ConnectionPool[Connection[TupleRow]],
) -> None:
    limits = load_limits()
    try:
        verify_model_files(limits.embedding)
    except ModelFilesMissingError:
        pytest.skip("Pinned ONNX model files missing; run 'jobmatch models fetch'.")

    with db_pool.connection() as conn, conn.transaction():
        posting_id, _ = _insert_sample_posting(
            conn,
            external_id="job-real-extract-embed",
            description="SYNTHETIC role.",
        )

    def _extract_skills(conn: Connection[TupleRow], job: ClaimedJob) -> None:
        conn.execute(
            "UPDATE postings SET skills = %s WHERE id = %s",
            (["python", "postgres"], job.payload["posting_id"]),
        )

    registry = create_default_handler_registry()
    registry.register("extract", _extract_skills, replace=True)

    worker = Worker(db_pool, registry=registry, worker_id="real-extract-embed-worker")
    assert worker.run_once() == 2

    encoder = OnnxEncoder()
    expected_vec = encoder.encode_document(
        format_document_text(
            title="Senior Backend Engineer",
            company="Examplecorp",
            skills=["python", "postgres"],
            description="SYNTHETIC role.",
        )
    )
    qvec_literal = "[" + ",".join(f"{float(x):.6f}" for x in expected_vec) + "]"

    with db_pool.connection() as conn:
        set_hnsw_search_params(conn, ef_search=100, iterative_scan="strict_order")
        hits = conn.execute(
            get_query("vector_search"),
            {"qvec": qvec_literal, "remote_types": None, "include_unknown": False, "n": 5},
        ).fetchall()
        assert len(hits) == 1
        assert hits[0][0] == posting_id
        # Stored halfvec matches the template-with-skills vector (not the ~0.918 without-skills vector).
        assert hits[0][1] > 0.999
