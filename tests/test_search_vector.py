"""Postgres tests for vector search: iterative_scan=strict_order, exact mode EXPLAIN, and canonical filtering."""

from __future__ import annotations

import hashlib

import numpy as np
from psycopg import Connection
from psycopg.rows import TupleRow

from jobmatch.embed.handler import format_halfvec_literal
from jobmatch.models.search import Filters
from jobmatch.search.vector import explain_vector_search, vector_search


def _unit_vecs(n: int, dims: int = 384, seed: int = 42) -> list[list[float]]:
    rng = np.random.default_rng(seed)
    mat = rng.normal(size=(n, dims)).astype(np.float32)
    mat /= np.linalg.norm(mat, axis=1, keepdims=True)
    return [[float(x) for x in row] for row in mat]


def _setup_model_and_source(conn: Connection[TupleRow], board_token: str) -> int:
    conn.execute(
        """
        INSERT INTO embedding_models (id, name, dims, file_sha256, doc_template)
        VALUES (1, 'synthetic-encoder', 384, 'deadbeef', 'title | company | skills | first ~400 tokens of description')
        ON CONFLICT (id) DO NOTHING
        """
    )
    row = conn.execute(
        "INSERT INTO sources (kind, board_token, display_name) VALUES (%s, %s, %s) RETURNING id",
        ("synthetic", board_token, "SYNTHETIC vector test"),
    ).fetchone()
    assert row is not None
    return int(row[0])


def _insert_vector_posting(
    conn: Connection[TupleRow],
    *,
    source_id: int,
    external_id: str,
    vec: list[float],
    status: str = "active",
    canonical_id: int | None = None,
    remote_type: str | None = None,
) -> int:
    digest = hashlib.sha256(external_id.encode("utf-8")).digest()
    row = conn.execute(
        """
        INSERT INTO postings (
            source_id, external_id, url, title, company, company_norm,
            description, content_hash, status, canonical_id, remote_type
        )
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
        RETURNING id
        """,
        (
            source_id,
            external_id,
            f"https://example.invalid/{external_id}",
            f"Engineer {external_id}",
            "Examplecorp",
            "examplecorp",
            "SYNTHETIC vector posting.",
            digest,
            status,
            canonical_id,
            remote_type,
        ),
    ).fetchone()
    assert row is not None
    posting_id = int(row[0])
    conn.execute(
        """
        INSERT INTO posting_embeddings (posting_id, model_id, content_hash, embedding)
        VALUES (%s, 1, %s, %s::halfvec)
        """,
        (posting_id, digest, format_halfvec_literal(vec)),
    )
    return posting_id


def test_filtered_hnsw_with_25_percent_match_returns_k_results(db_conn: Connection[TupleRow]) -> None:
    """With 25% of postings matching a filter and forced HNSW scan, iterative_scan returns all k results."""
    source_id = _setup_model_and_source(db_conn, "vec-25pct")
    vecs = _unit_vecs(200)
    matching_ids: set[int] = set()
    for idx in range(200):
        remote_type = "hybrid" if idx % 4 == 0 else "onsite"
        pid = _insert_vector_posting(
            db_conn,
            source_id=source_id,
            external_id=f"vec-{idx:03d}",
            vec=vecs[idx],
            remote_type=remote_type,
        )
        if remote_type == "hybrid":
            matching_ids.add(pid)

    assert len(matching_ids) == 50  # 25% of 200
    qvec = vecs[0]
    filters = Filters(remote_types=["hybrid"], include_unknown_remote_type=False)

    # Force the planner to use the HNSW index scan with ef_search=40 < k=50 to verify iterative_scan=strict_order.
    db_conn.execute("SET LOCAL enable_seqscan = off")
    db_conn.execute("SET LOCAL enable_sort = off")
    plan = explain_vector_search(db_conn, qvec, filters=filters, limit=50, ef_search=40, exact=False)
    assert any("posting_embeddings_m1_hnsw" in line for line in plan), "\n".join(plan)

    result = vector_search(db_conn, qvec, filters=filters, limit=50, ef_search=40, exact=False)
    assert len(result.hits) == 50
    assert {hit.posting_id for hit in result.hits} == matching_ids


def test_exact_mode_explain_never_uses_hnsw_index(db_conn: Connection[TupleRow]) -> None:
    """Exact mode must never use posting_embeddings_m1_hnsw even when seqscan/sort are discouraged."""
    source_id = _setup_model_and_source(db_conn, "vec-exact")
    vecs = _unit_vecs(60)
    for idx in range(60):
        _insert_vector_posting(
            db_conn,
            source_id=source_id,
            external_id=f"exact-{idx:03d}",
            vec=vecs[idx],
            remote_type="remote",
        )

    qvec = vecs[0]
    db_conn.execute("SET LOCAL enable_seqscan = off")
    db_conn.execute("SET LOCAL enable_sort = off")
    plan = explain_vector_search(db_conn, qvec, limit=10, exact=True)
    plan_text = "\n".join(plan)
    assert "posting_embeddings_m1_hnsw" not in plan_text
    assert "hnsw" not in plan_text.lower()


def test_only_active_canonical_postings_are_returned_and_distance_filter_runs_after_cte(
    db_conn: Connection[TupleRow],
) -> None:
    source_id = _setup_model_and_source(db_conn, "vec-canon")
    qvec = _unit_vecs(1)[0]
    close_vec = qvec
    far_vec = [-x for x in qvec]

    active_close_id = _insert_vector_posting(
        db_conn,
        source_id=source_id,
        external_id="active-close",
        vec=close_vec,
    )
    active_far_id = _insert_vector_posting(
        db_conn,
        source_id=source_id,
        external_id="active-far",
        vec=far_vec,
    )
    _insert_vector_posting(
        db_conn,
        source_id=source_id,
        external_id="duplicate-close",
        vec=close_vec,
        canonical_id=active_close_id,
    )
    _insert_vector_posting(
        db_conn,
        source_id=source_id,
        external_id="expired-close",
        vec=close_vec,
        status="expired",
    )

    unfiltered = vector_search(db_conn, qvec, limit=10, exact=True)
    assert [hit.posting_id for hit in unfiltered.hits] == [active_close_id, active_far_id]

    thresholded = vector_search(db_conn, qvec, limit=10, exact=True, max_distance=0.2)
    assert [hit.posting_id for hit in thresholded.hits] == [active_close_id]
