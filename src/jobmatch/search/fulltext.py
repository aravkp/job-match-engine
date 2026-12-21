"""Postgres full-text retrieval with norm_tech(), OR-joined terms, and lexeme_df pruning."""

from __future__ import annotations

from collections.abc import Sequence

from psycopg import Connection, sql
from psycopg.rows import TupleRow
from pydantic import BaseModel, ConfigDict, Field

from jobmatch.config import load_limits
from jobmatch.db.sql import get_query
from jobmatch.models.search import Filters, RetrieverHit
from jobmatch.search.filters import build_posting_filter_sql


class FulltextSearchResult(BaseModel):
    """Ranked hits and term-pruning metadata from Postgres full-text search."""

    model_config = ConfigDict(extra="forbid")

    hits: list[RetrieverHit] = Field(default_factory=list)
    query_lexemes: list[str] = Field(default_factory=list)
    kept_lexemes: list[str] = Field(default_factory=list)
    dropped_lexemes: list[str] = Field(default_factory=list)


def build_fulltext_search_sql(
    filters: Filters | None = None,
    *,
    exclude_posting_ids: Sequence[int] | None = None,
) -> tuple[sql.Composed, dict[str, object]]:
    """Build the OR-joined Postgres full-text query with active canonical + filter predicates."""
    filter_clauses, filter_params = build_posting_filter_sql(filters)
    where_parts: list[sql.Composable] = [
        sql.SQL("p.status = 'active'"),
        sql.SQL("p.canonical_id IS NULL"),
        sql.SQL("p.fts @@ tq.q"),
        *filter_clauses,
    ]
    if exclude_posting_ids:
        where_parts.append(sql.SQL("NOT (p.id = ANY(%(exclude_posting_ids)s::bigint[]))"))
        filter_params["exclude_posting_ids"] = [int(pid) for pid in exclude_posting_ids]
    where_sql = sql.SQL(" AND ").join(where_parts)
    query_sql = sql.SQL(
        """
        WITH tq AS MATERIALIZED (
            SELECT string_agg(quote_literal(l), ' | ')::tsquery AS q
            FROM unnest(%(lexemes)s::text[]) AS l
        )
        SELECT p.id, ts_rank_cd(p.fts, tq.q) AS score
        FROM postings p, tq
        WHERE {where_clause}
        ORDER BY score DESC, p.id ASC
        LIMIT %(n)s
        """
    ).format(where_clause=where_sql)
    return query_sql, filter_params


def _dedup_preserve_order(items: list[str]) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            ordered.append(item)
    return ordered


def _select_lexemes_by_df(
    lexemes: list[str],
    *,
    df_by_lexeme: dict[str, int],
    total_docs: int,
    max_df_ratio: float,
) -> tuple[list[str], list[str]]:
    """Drop high-DF lexemes above max_df_ratio, never dropping singletons or all matching terms."""
    if not df_by_lexeme:
        return list(lexemes), []

    matching = [lexeme for lexeme in lexemes if df_by_lexeme.get(lexeme, 0) > 0]
    if not matching:
        return list(lexemes), []

    kept_matching: list[str] = []
    for lexeme in matching:
        ndoc = df_by_lexeme[lexeme]
        if ndoc <= 1 or (ndoc / total_docs) <= max_df_ratio:
            kept_matching.append(lexeme)

    if not kept_matching:
        # Never drop every matching term: keep the rarest matching lexeme(s).
        min_ndoc = min(df_by_lexeme[lexeme] for lexeme in matching)
        kept_matching = [lexeme for lexeme in matching if df_by_lexeme[lexeme] == min_ndoc]

    kept_set = set(kept_matching)
    kept = [lexeme for lexeme in lexemes if lexeme in kept_set]
    dropped = [lexeme for lexeme in lexemes if lexeme not in kept_set]
    return kept, dropped


def fulltext_search(
    conn: Connection[TupleRow],
    query: str,
    *,
    filters: Filters | None = None,
    limit: int | None = None,
    max_df_ratio: float | None = None,
    exclude_posting_ids: Sequence[int] | None = None,
) -> FulltextSearchResult:
    """Run Postgres full-text search using OR-joined norm_tech() lexemes and lexeme_df pruning."""
    retrieval_cfg = load_limits().retrieval
    effective_limit = retrieval_cfg.candidates_per_retriever if limit is None else limit
    effective_max_df = retrieval_cfg.fts_max_df_ratio if max_df_ratio is None else max_df_ratio
    if effective_limit <= 0:
        raise ValueError("limit must be > 0")
    if not (0.0 < effective_max_df <= 1.0):
        raise ValueError("max_df_ratio must be in (0, 1]")

    cleaned = query.strip()
    if not cleaned:
        return FulltextSearchResult()

    lexeme_rows = conn.execute(
        get_query("extract_query_lexemes", "search.sql"),
        {"query": cleaned},
    ).fetchall()
    query_lexemes = _dedup_preserve_order([str(row[0]) for row in lexeme_rows if row[0]])
    if not query_lexemes:
        return FulltextSearchResult()

    total_row = conn.execute(get_query("count_active_canonical_postings", "search.sql")).fetchone()
    total_docs = int(total_row[0]) if total_row is not None else 0
    if total_docs == 0:
        return FulltextSearchResult(query_lexemes=query_lexemes)

    df_rows = conn.execute(
        get_query("get_lexeme_dfs", "search.sql"),
        {"lexemes": query_lexemes},
    ).fetchall()
    df_by_lexeme = {str(row[0]): int(row[1]) for row in df_rows}

    kept_lexemes, dropped_lexemes = _select_lexemes_by_df(
        query_lexemes,
        df_by_lexeme=df_by_lexeme,
        total_docs=total_docs,
        max_df_ratio=effective_max_df,
    )

    search_sql, filter_params = build_fulltext_search_sql(filters, exclude_posting_ids=exclude_posting_ids)
    params: dict[str, object] = {
        **filter_params,
        "lexemes": kept_lexemes,
        "n": effective_limit,
    }
    rows = conn.execute(search_sql, params).fetchall()
    hits = [RetrieverHit(posting_id=int(row[0]), score=float(row[1]), rank=idx + 1) for idx, row in enumerate(rows)]
    return FulltextSearchResult(
        hits=hits,
        query_lexemes=query_lexemes,
        kept_lexemes=kept_lexemes,
        dropped_lexemes=dropped_lexemes,
    )
