"""Shared SQL filter builder for full-text and vector retrieval."""

from __future__ import annotations

from psycopg import sql

from jobmatch.models.search import FilterField, Filters


def _append_filter(
    clauses: list[sql.Composable],
    *,
    is_active: bool,
    explicit_include_unknown: bool | None,
    allow_unknown: bool,
    match_sql: sql.Composable,
    unknown_sql: sql.Composable,
    known_sql: sql.Composable,
) -> None:
    if is_active:
        if allow_unknown:
            clauses.append(sql.SQL("({match} OR {unknown})").format(match=match_sql, unknown=unknown_sql))
        else:
            clauses.append(match_sql)
    elif explicit_include_unknown is False:
        clauses.append(known_sql)


def build_posting_filter_sql(filters: Filters | None) -> tuple[list[sql.Composable], dict[str, object]]:
    """Build parameterized SQL WHERE fragments and bind params for posting filters.

    All filters operate on `postings p` and handle NULL/empty columns explicitly.
    """
    if filters is None:
        return [], {}

    clauses: list[sql.Composable] = []
    params: dict[str, object] = {}

    def allow(field: FilterField) -> bool:
        return filters.allows_unknown(field)

    if filters.remote_types:
        params["filter_remote_types"] = list(filters.remote_types)
    _append_filter(
        clauses,
        is_active=bool(filters.remote_types),
        explicit_include_unknown=filters.include_unknown_remote_type,
        allow_unknown=allow("remote_type"),
        match_sql=sql.SQL("p.remote_type = ANY(%(filter_remote_types)s::text[])"),
        unknown_sql=sql.SQL("p.remote_type IS NULL"),
        known_sql=sql.SQL("p.remote_type IS NOT NULL"),
    )

    if filters.countries:
        params["filter_countries"] = list(filters.countries)
    _append_filter(
        clauses,
        is_active=bool(filters.countries),
        explicit_include_unknown=filters.include_unknown_countries,
        allow_unknown=allow("countries"),
        match_sql=sql.SQL("p.countries && %(filter_countries)s::text[]"),
        unknown_sql=sql.SQL("(p.countries IS NULL OR cardinality(p.countries) = 0)"),
        known_sql=sql.SQL("(p.countries IS NOT NULL AND cardinality(p.countries) > 0)"),
    )

    if filters.cities:
        params["filter_cities_lower"] = [city.casefold() for city in filters.cities]
    _append_filter(
        clauses,
        is_active=bool(filters.cities),
        explicit_include_unknown=filters.include_unknown_cities,
        allow_unknown=allow("cities"),
        match_sql=sql.SQL(
            "EXISTS (SELECT 1 FROM unnest(p.cities) AS c WHERE lower(c) = ANY(%(filter_cities_lower)s::text[]))"
        ),
        unknown_sql=sql.SQL("(p.cities IS NULL OR cardinality(p.cities) = 0)"),
        known_sql=sql.SQL("(p.cities IS NOT NULL AND cardinality(p.cities) > 0)"),
    )

    if filters.seniority:
        params["filter_seniority"] = list(filters.seniority)
    _append_filter(
        clauses,
        is_active=bool(filters.seniority),
        explicit_include_unknown=filters.include_unknown_seniority,
        allow_unknown=allow("seniority"),
        match_sql=sql.SQL("p.seniority = ANY(%(filter_seniority)s::text[])"),
        unknown_sql=sql.SQL("p.seniority IS NULL"),
        known_sql=sql.SQL("p.seniority IS NOT NULL"),
    )

    if filters.min_salary_inr is not None:
        params["filter_min_salary_inr"] = filters.min_salary_inr
    _append_filter(
        clauses,
        is_active=filters.min_salary_inr is not None,
        explicit_include_unknown=filters.include_unknown_salary,
        allow_unknown=allow("salary"),
        match_sql=sql.SQL("COALESCE(p.salary_max_inr, p.salary_min_inr) >= %(filter_min_salary_inr)s"),
        unknown_sql=sql.SQL("(p.salary_min_inr IS NULL AND p.salary_max_inr IS NULL)"),
        known_sql=sql.SQL("(p.salary_min_inr IS NOT NULL OR p.salary_max_inr IS NOT NULL)"),
    )

    if filters.apply_from is not None:
        params["filter_apply_from"] = [filters.apply_from, "*"]
    _append_filter(
        clauses,
        is_active=filters.apply_from is not None,
        explicit_include_unknown=filters.include_unknown_apply_from,
        allow_unknown=allow("apply_from"),
        match_sql=sql.SQL("p.eligible_countries && %(filter_apply_from)s::text[]"),
        unknown_sql=sql.SQL("(p.eligible_countries IS NULL OR cardinality(p.eligible_countries) = 0)"),
        known_sql=sql.SQL("(p.eligible_countries IS NOT NULL AND cardinality(p.eligible_countries) > 0)"),
    )

    return clauses, params
