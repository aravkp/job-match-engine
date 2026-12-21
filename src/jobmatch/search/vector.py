"""pgvector halfvec retrieval supporting HNSW (with iterative_scan) and exact modes."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray
from psycopg import Connection, sql
from psycopg.rows import TupleRow
from pydantic import BaseModel, ConfigDict, Field

from jobmatch.config import EmbeddingConfig, load_limits
from jobmatch.db.pool import set_hnsw_search_params
from jobmatch.embed.handler import format_halfvec_literal
from jobmatch.models.search import Filters, RetrieverHit
from jobmatch.search.filters import build_posting_filter_sql


class VectorSearchResult(BaseModel):
    """Ranked hits and execution mode metadata from vector retrieval."""

    model_config = ConfigDict(extra="forbid")

    hits: list[RetrieverHit] = Field(default_factory=list)
    exact: bool
    model_id: int = Field(gt=0)


def build_vector_search_sql(
    *,
    model_id: int,
    dims: int,
    filters: Filters | None = None,
    exact: bool = False,
    has_max_distance: bool = False,
    exclude_posting_ids: Sequence[int] | None = None,
) -> tuple[sql.Composed, dict[str, object]]:
    """Build the vector search SQL with a MATERIALIZED top-k CTE and inlined model_id literal."""
    if model_id <= 0:
        raise ValueError("model_id must be > 0")
    if dims <= 0:
        raise ValueError("dims must be > 0")

    dims_sql = sql.SQL(str(dims))
    model_id_lit = sql.Literal(model_id)
    filter_clauses, filter_params = build_posting_filter_sql(filters)

    where_parts: list[sql.Composable] = [
        sql.SQL("e.model_id = {model_id}").format(model_id=model_id_lit),
        sql.SQL("p.status = 'active'"),
        sql.SQL("p.canonical_id IS NULL"),
        *filter_clauses,
    ]
    if exclude_posting_ids:
        where_parts.append(sql.SQL("NOT (p.id = ANY(%(exclude_posting_ids)s::bigint[]))"))
        filter_params["exclude_posting_ids"] = [int(pid) for pid in exclude_posting_ids]
    where_sql = sql.SQL(" AND ").join(where_parts)

    distance_expr = sql.SQL("e.embedding::halfvec({dims}) <=> %(qvec)s::halfvec({dims})").format(dims=dims_sql)
    # Breaking operator-class matching guarantees exact scan (no HNSW index) and deterministic id tie-breaks.
    order_sql = sql.SQL("({dist}) + 0.0 ASC, p.id ASC").format(dist=distance_expr) if exact else distance_expr

    outer_where = sql.SQL("WHERE distance <= %(max_distance)s") if has_max_distance else sql.SQL("")

    query_sql = sql.SQL(
        """
        WITH top_k AS MATERIALIZED (
            SELECT
                p.id AS posting_id,
                ({dist}) AS distance
            FROM posting_embeddings e
            JOIN postings p ON p.id = e.posting_id
            WHERE {where_clause}
            ORDER BY {order_clause}
            LIMIT %(n)s
        )
        SELECT posting_id, (1.0 - distance) AS score
        FROM top_k
        {outer_where}
        ORDER BY distance ASC, posting_id ASC
        """
    ).format(
        dist=distance_expr,
        where_clause=where_sql,
        order_clause=order_sql,
        outer_where=outer_where,
    )
    return query_sql, filter_params


def _prepare_vector_params(
    query_vector: Sequence[float] | NDArray[np.float32],
    *,
    filters: Filters | None,
    limit: int | None,
    ef_search: int | None,
    embedding_config: EmbeddingConfig | None,
    exact: bool,
    max_distance: float | None,
    exclude_posting_ids: Sequence[int] | None = None,
) -> tuple[EmbeddingConfig, int, int, sql.Composed, dict[str, object]]:
    limits = load_limits()
    emb_cfg = limits.embedding if embedding_config is None else embedding_config
    effective_limit = limits.retrieval.candidates_per_retriever if limit is None else limit
    effective_ef = limits.retrieval.ef_search if ef_search is None else ef_search

    if effective_limit <= 0:
        raise ValueError("limit must be > 0")
    if effective_ef <= 0:
        raise ValueError("ef_search must be > 0")
    if len(query_vector) != emb_cfg.dims:
        raise ValueError(f"Expected query_vector with {emb_cfg.dims} dims, got {len(query_vector)}")
    if max_distance is not None and (not math.isfinite(max_distance) or max_distance < 0.0):
        raise ValueError("max_distance must be a finite number >= 0")

    qvec_literal = format_halfvec_literal(query_vector)
    query_sql, filter_params = build_vector_search_sql(
        model_id=emb_cfg.model_id,
        dims=emb_cfg.dims,
        filters=filters,
        exact=exact,
        has_max_distance=max_distance is not None,
        exclude_posting_ids=exclude_posting_ids,
    )
    params: dict[str, object] = {
        **filter_params,
        "qvec": qvec_literal,
        "n": effective_limit,
    }
    if max_distance is not None:
        params["max_distance"] = max_distance
    return emb_cfg, effective_limit, effective_ef, query_sql, params


def vector_search(
    conn: Connection[TupleRow],
    query_vector: Sequence[float] | NDArray[np.float32],
    *,
    filters: Filters | None = None,
    limit: int | None = None,
    ef_search: int | None = None,
    embedding_config: EmbeddingConfig | None = None,
    exact: bool = False,
    max_distance: float | None = None,
    exclude_posting_ids: Sequence[int] | None = None,
) -> VectorSearchResult:
    """Run vector similarity retrieval in HNSW mode (with strict_order iterative scan) or exact mode."""
    emb_cfg, _, effective_ef, query_sql, params = _prepare_vector_params(
        query_vector,
        filters=filters,
        limit=limit,
        ef_search=ef_search,
        embedding_config=embedding_config,
        exact=exact,
        max_distance=max_distance,
        exclude_posting_ids=exclude_posting_ids,
    )

    with conn.transaction():
        if not exact:
            set_hnsw_search_params(conn, ef_search=effective_ef, iterative_scan="strict_order")
        rows = conn.execute(query_sql, params).fetchall()

    hits = [RetrieverHit(posting_id=int(row[0]), score=float(row[1]), rank=idx + 1) for idx, row in enumerate(rows)]
    return VectorSearchResult(hits=hits, exact=exact, model_id=emb_cfg.model_id)


def explain_vector_search(
    conn: Connection[TupleRow],
    query_vector: Sequence[float] | NDArray[np.float32],
    *,
    filters: Filters | None = None,
    limit: int | None = None,
    ef_search: int | None = None,
    embedding_config: EmbeddingConfig | None = None,
    exact: bool = False,
    max_distance: float | None = None,
) -> list[str]:
    """Return the PostgreSQL EXPLAIN plan lines for the vector search query."""
    _, _, effective_ef, query_sql, params = _prepare_vector_params(
        query_vector,
        filters=filters,
        limit=limit,
        ef_search=ef_search,
        embedding_config=embedding_config,
        exact=exact,
        max_distance=max_distance,
    )

    with conn.transaction():
        if not exact:
            set_hnsw_search_params(conn, ef_search=effective_ef, iterative_scan="strict_order")
        rows = conn.execute(sql.SQL("EXPLAIN ") + query_sql, params).fetchall()

    return [str(row[0]) for row in rows]
