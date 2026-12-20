"""End-to-end Postgres tests for search/service.py, filters, unknown handling, and debug scores."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from pathlib import Path

import pytest
from psycopg import Connection
from psycopg.rows import TupleRow

from jobmatch.config import RetrievalConfig, load_limits
from jobmatch.embed.handler import format_halfvec_literal
from jobmatch.ingest.maintenance import refresh_lexeme_df
from jobmatch.ingest.seed import DeterministicFakeEncoder
from jobmatch.models.profile import Profile, ProfileLocations
from jobmatch.models.search import Filters
from jobmatch.search.rerank import NoopReranker, RerankCandidate, RerankOutput
from jobmatch.search.service import SearchService, search


def _setup_model_and_source(conn: Connection[TupleRow], board_token: str) -> int:
    emb_cfg = load_limits().embedding
    conn.execute(
        """
        INSERT INTO embedding_models (id, name, dims, file_sha256, doc_template)
        VALUES (%s, %s, %s, %s, %s)
        ON CONFLICT (id) DO NOTHING
        """,
        (
            emb_cfg.model_id,
            emb_cfg.name,
            emb_cfg.dims,
            emb_cfg.files.model.sha256,
            emb_cfg.doc_template,
        ),
    )
    row = conn.execute(
        "INSERT INTO sources (kind, board_token, display_name) VALUES (%s, %s, %s) RETURNING id",
        ("synthetic", board_token, "SYNTHETIC search service test"),
    ).fetchone()
    assert row is not None
    return int(row[0])


def _insert_posting_with_embedding(
    conn: Connection[TupleRow],
    *,
    encoder: DeterministicFakeEncoder,
    source_id: int,
    external_id: str,
    title: str,
    description: str,
    location_raw: str | None = "Bengaluru, India",
    remote_type: str | None = "onsite",
    countries: list[str] | None = None,
    cities: list[str] | None = None,
    eligible_countries: list[str] | None = None,
    seniority: str | None = None,
    min_years: int | None = None,
    salary_min_inr: int | None = None,
    salary_max_inr: int | None = None,
    skills: list[str] | None = None,
    status: str = "active",
    canonical_id: int | None = None,
) -> int:
    digest = hashlib.sha256(f"{external_id}:{title}:{description}".encode()).digest()
    row = conn.execute(
        """
        INSERT INTO postings (
            source_id, external_id, url, apply_url, title, company, company_norm,
            location_raw, description, content_hash, status, canonical_id,
            remote_type, countries, cities, eligible_countries,
            seniority, min_years, salary_min_inr, salary_max_inr, skills
        )
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
        RETURNING id
        """,
        (
            source_id,
            external_id,
            f"https://example.invalid/jobs/{external_id}",
            f"https://example.invalid/jobs/{external_id}/apply",
            title,
            "Examplecorp",
            "examplecorp",
            location_raw,
            description,
            digest,
            status,
            canonical_id,
            remote_type,
            countries,
            cities,
            eligible_countries,
            seniority,
            min_years,
            salary_min_inr,
            salary_max_inr,
            skills or [],
        ),
    ).fetchone()
    assert row is not None
    posting_id = int(row[0])

    vec = encoder.encode_document(f"{title} | Examplecorp | {', '.join(skills or [])} | {description}")
    conn.execute(
        """
        INSERT INTO posting_embeddings (posting_id, model_id, content_hash, embedding)
        VALUES (%s, %s, %s, %s::halfvec)
        """,
        (posting_id, encoder.config.model_id, digest, format_halfvec_literal(vec)),
    )
    return posting_id


def test_profile_turned_into_query_gets_contributions_from_both_retrievers(
    db_conn: Connection[TupleRow],
) -> None:
    encoder = DeterministicFakeEncoder()
    source_id = _setup_model_and_source(db_conn, "svc-both")

    # Posting 1 matches strongly on full-text and vector (has python, pytorch, sql).
    both_id = _insert_posting_with_embedding(
        db_conn,
        encoder=encoder,
        source_id=source_id,
        external_id="both-1",
        title="Entry-Level ML Engineer",
        description="SYNTHETIC machine learning engineer using Python, PyTorch, SQL in Bengaluru.",
        remote_type="hybrid",
        countries=["IN"],
        cities=["Bengaluru"],
        seniority="entry",
        min_years=3,
        salary_min_inr=900_000,
        salary_max_inr=1_200_000,
        skills=["python", "pytorch", "sql"],
    )
    # Posting 2 shares none of the kept query lexemes, so only vector retrieval returns it.
    vector_only_id = _insert_posting_with_embedding(
        db_conn,
        encoder=encoder,
        source_id=source_id,
        external_id="vec-only-1",
        title="AI Systems Associate",
        description="SYNTHETIC neural inference pipelines and model evaluation workflows.",
        remote_type="remote",
        eligible_countries=["*"],
        seniority="entry",
        min_years=1,
        skills=["onnx"],
    )
    # Force "machine" / "engineer" high DF so vector_only posting is excluded from FTS or absent from FTS terms.
    for idx in range(10):
        _insert_posting_with_embedding(
            db_conn,
            encoder=encoder,
            source_id=source_id,
            external_id=f"pad-{idx}",
            title="Sales Operations Specialist",
            description="SYNTHETIC CRM dashboards and revenue operations.",
            remote_type="onsite",
        )
    refresh_lexeme_df(db_conn)

    profile = Profile(
        skills=["python", "pytorch", "sql"],
        years_experience=0,
        seniority=["entry"],
        locations=ProfileLocations(countries=["IN"], cities=["Bengaluru"], remote_ok=True),
        target_role="machine learning engineer",
    )

    # Plain hybrid: the reranker has its own tests (test_search_rerank.py), and CI has no model files.
    resp = search(
        db_conn, profile=profile, k=12, debug=True, encoder=encoder, exact_vector=True, reranker=NoopReranker()
    )
    assert resp.degraded == []

    by_id = {r.posting_id: r for r in resp.results}
    assert both_id in by_id
    assert vector_only_id in by_id

    # Check both retrievers contributed.
    assert any(r.stage_scores is not None and r.stage_scores.fulltext_rank is not None for r in resp.results)
    assert any(r.stage_scores is not None and r.stage_scores.vector_rank is not None for r in resp.results)
    both_scores = by_id[both_id].stage_scores
    assert both_scores is not None
    assert both_scores.fulltext_rank is not None
    assert both_scores.vector_rank is not None
    vec_only_scores = by_id[vector_only_id].stage_scores
    assert vec_only_scores is not None
    assert vec_only_scores.fulltext_rank is None
    assert vec_only_scores.vector_rank is not None

    # Check feature-derived reasons and result fields.
    both_res = by_id[both_id]
    assert both_res.source_url == "https://example.invalid/jobs/both-1"
    assert both_res.apply_url == "https://example.invalid/jobs/both-1/apply"
    assert "matches Python, PyTorch, SQL" in "; ".join(both_res.reasons)
    assert "asks for 3 years, you have 0" in "; ".join(both_res.reasons)


def test_unknown_values_included_and_flagged_by_default_and_excluded_per_filter(
    db_conn: Connection[TupleRow],
) -> None:
    encoder = DeterministicFakeEncoder()
    source_id = _setup_model_and_source(db_conn, "svc-unknowns")

    remote_known_id = _insert_posting_with_embedding(
        db_conn,
        encoder=encoder,
        source_id=source_id,
        external_id="rem-known",
        title="Python Backend Engineer",
        description="SYNTHETIC Python backend services.",
        remote_type="remote",
        countries=["IN"],
        eligible_countries=["IN"],
        seniority="entry",
        min_years=1,
        salary_min_inr=900_000,
        salary_max_inr=1_200_000,
        skills=["python"],
    )
    remote_unknown_id = _insert_posting_with_embedding(
        db_conn,
        encoder=encoder,
        source_id=source_id,
        external_id="rem-unknown",
        title="Python Platform Engineer",
        description="SYNTHETIC Python platform engineering.",
        location_raw=None,
        remote_type=None,
        countries=None,
        cities=None,
        eligible_countries=None,
        seniority=None,
        min_years=None,
        salary_min_inr=None,
        salary_max_inr=None,
        skills=["python"],
    )
    _insert_posting_with_embedding(
        db_conn,
        encoder=encoder,
        source_id=source_id,
        external_id="onsite-known",
        title="Python Onsite Engineer",
        description="SYNTHETIC Python onsite role.",
        remote_type="onsite",
        countries=["IN"],
        skills=["python"],
    )
    refresh_lexeme_df(db_conn)

    # Default: include_unknown=True includes remote_unknown_id and flags it as not stated.
    default_resp = search(
        db_conn,
        query="python",
        filters=Filters(remote_types=["remote"]),
        k=10,
        encoder=encoder,
        exact_vector=True,
    )
    default_ids = {r.posting_id for r in default_resp.results}
    assert default_ids == {remote_known_id, remote_unknown_id}

    unknown_res = next(r for r in default_resp.results if r.posting_id == remote_unknown_id)
    assert "remote_type" in unknown_res.not_stated
    assert "remote type: not stated" in "; ".join(unknown_res.reasons).lower()

    # Per-filter exclusion on remote_type drops remote_unknown_id while keeping unknown salary on remote_known_id.
    excluded_resp = search(
        db_conn,
        query="python",
        filters=Filters(remote_types=["remote"], include_unknown_remote_type=False),
        k=10,
        encoder=encoder,
        exact_vector=True,
    )
    assert [r.posting_id for r in excluded_resp.results] == [remote_known_id]

    # Global include_unknown=False also drops remote_unknown_id.
    global_excluded_resp = search(
        db_conn,
        query="python",
        filters=Filters(remote_types=["remote"], include_unknown=False),
        k=10,
        encoder=encoder,
        exact_vector=True,
    )
    assert [r.posting_id for r in global_excluded_resp.results] == [remote_known_id]

    # Every other filter (countries, cities, seniority, min_salary_inr) also includes unknown by default
    # and excludes unknown when its own flag is set to False.
    for per_filter in [
        Filters(countries=["IN"], include_unknown_countries=False),
        Filters(cities=["bengaluru"], include_unknown_cities=False),
        Filters(seniority=["entry"], include_unknown_seniority=False),
        Filters(min_salary_inr=800_000, include_unknown_salary=False),
    ]:
        # remote_known_id has countries=['IN'], seniority='entry', salary=900k-1200k, cities=None.
        res = search(
            db_conn,
            query="python",
            filters=per_filter,
            k=10,
            encoder=encoder,
            exact_vector=True,
        )
        returned = {r.posting_id for r in res.results}
        assert remote_unknown_id not in returned


def test_apply_from_in_drops_us_only_remote_and_keeps_unknown(db_conn: Connection[TupleRow]) -> None:
    encoder = DeterministicFakeEncoder()
    source_id = _setup_model_and_source(db_conn, "svc-apply-in")

    worldwide_id = _insert_posting_with_embedding(
        db_conn,
        encoder=encoder,
        source_id=source_id,
        external_id="worldwide",
        title="Backend Engineer (Remote - Worldwide)",
        description="SYNTHETIC Python distributed backend.",
        location_raw="Remote - Worldwide",
        remote_type="remote",
        eligible_countries=["*"],
        skills=["python"],
    )
    india_id = _insert_posting_with_embedding(
        db_conn,
        encoder=encoder,
        source_id=source_id,
        external_id="india",
        title="Backend Engineer (Remote - India)",
        description="SYNTHETIC Python India remote.",
        location_raw="Remote - India",
        remote_type="remote",
        countries=["IN"],
        eligible_countries=["IN"],
        skills=["python"],
    )
    unknown_id = _insert_posting_with_embedding(
        db_conn,
        encoder=encoder,
        source_id=source_id,
        external_id="unknown-elig",
        title="Backend Engineer (Remote)",
        description="SYNTHETIC Python remote unspecified country.",
        location_raw="Remote",
        remote_type="remote",
        eligible_countries=None,
        skills=["python"],
    )
    us_only_id = _insert_posting_with_embedding(
        db_conn,
        encoder=encoder,
        source_id=source_id,
        external_id="us-only",
        title="Backend Engineer (Remote - US only)",
        description="SYNTHETIC Python US only remote.",
        location_raw="Remote (US only)",
        remote_type="remote",
        countries=["US"],
        eligible_countries=["US"],
        skills=["python"],
    )
    refresh_lexeme_df(db_conn)

    resp = search(
        db_conn,
        query="python",
        filters=Filters(apply_from="IN"),
        k=10,
        encoder=encoder,
        exact_vector=True,
    )
    returned_ids = {r.posting_id for r in resp.results}
    assert returned_ids == {worldwide_id, india_id, unknown_id}
    assert us_only_id not in returned_ids

    unknown_res = next(r for r in resp.results if r.posting_id == unknown_id)
    assert "eligible_countries" in unknown_res.not_stated
    assert "eligibility: not stated" in "; ".join(unknown_res.reasons).lower()

    # Excluding unknowns for apply_from drops unknown_id too.
    strict_resp = search(
        db_conn,
        query="python",
        filters=Filters(apply_from="IN", include_unknown_apply_from=False),
        k=10,
        encoder=encoder,
        exact_vector=True,
    )
    assert {r.posting_id for r in strict_resp.results} == {worldwide_id, india_id}


def test_filters_never_shrink_result_list_below_k_when_k_match(db_conn: Connection[TupleRow]) -> None:
    """Even with a 25% filter and k > rerank_depth / candidates_per_retriever, k results are returned."""
    encoder = DeterministicFakeEncoder()
    source_id = _setup_model_and_source(db_conn, "svc-k-match")

    matching_ids: set[int] = set()
    for idx in range(100):
        is_match = idx % 4 == 0
        pid = _insert_posting_with_embedding(
            db_conn,
            encoder=encoder,
            source_id=source_id,
            external_id=f"km-{idx:03d}",
            title="Systems Engineer",
            description="SYNTHETIC systems and backend services.",
            location_raw="Bengaluru, India" if is_match else "Berlin, Germany",
            remote_type="hybrid" if is_match else "onsite",
            countries=["IN"] if is_match else ["DE"],
            cities=["Bengaluru"] if is_match else ["Berlin"],
            seniority="mid" if is_match else "senior",
            salary_min_inr=1_200_000 if is_match else 500_000,
            salary_max_inr=1_600_000 if is_match else 700_000,
            skills=["python"],
        )
        if is_match:
            matching_ids.add(pid)
    refresh_lexeme_df(db_conn)

    assert len(matching_ids) == 25
    # Test with small candidates_per_retriever=10 and rerank_depth=10 while asking for k=25.
    custom_retrieval = RetrievalConfig(
        candidates_per_retriever=10,
        rrf_k=60,
        ef_search=40,
        fts_max_df_ratio=0.2,
        rerank_depth=10,
        rerank_timeout_ms=2500,
        rerank_doc_tokens=256,
    )
    filters = Filters(
        remote_types=["hybrid"],
        countries=["IN"],
        cities=["bengaluru"],
        seniority=["mid"],
        min_salary_inr=1_000_000,
        include_unknown=False,
    )

    resp = search(
        db_conn,
        query="python systems",
        filters=filters,
        k=25,
        encoder=encoder,
        retrieval_config=custom_retrieval,
        exact_vector=False,
    )
    assert len(resp.results) == 25
    assert {r.posting_id for r in resp.results} == matching_ids


def test_per_stage_scores_only_present_when_debug_true(db_conn: Connection[TupleRow]) -> None:
    encoder = DeterministicFakeEncoder()
    source_id = _setup_model_and_source(db_conn, "svc-debug")
    _insert_posting_with_embedding(
        db_conn,
        encoder=encoder,
        source_id=source_id,
        external_id="dbg-1",
        title="Backend Python Engineer",
        description="SYNTHETIC Python and PostgreSQL service.",
        skills=["python", "postgresql"],
    )
    refresh_lexeme_df(db_conn)

    no_debug = search(
        db_conn, query="python", k=5, debug=False, encoder=encoder, exact_vector=True, reranker=NoopReranker()
    )
    assert len(no_debug.results) == 1
    assert no_debug.results[0].stage_scores is None

    with_debug = search(
        db_conn, query="python", k=5, debug=True, encoder=encoder, exact_vector=True, reranker=NoopReranker()
    )
    assert len(with_debug.results) == 1
    scores = with_debug.results[0].stage_scores
    assert scores is not None
    assert scores.fulltext_score is not None and scores.fulltext_rank == 1
    assert scores.vector_score is not None and scores.vector_rank == 1
    assert scores.rrf_score > 0.0 and scores.rrf_rank == 1
    assert scores.rerank_score is None and scores.rerank_rank is None


def test_search_falls_back_to_fulltext_when_embedding_model_missing(
    db_conn: Connection[TupleRow],
    tmp_path: Path,
) -> None:
    encoder = DeterministicFakeEncoder()
    source_id = _setup_model_and_source(db_conn, "svc-degraded")
    pid = _insert_posting_with_embedding(
        db_conn,
        encoder=encoder,
        source_id=source_id,
        external_id="deg-1",
        title="Rust Engineer",
        description="SYNTHETIC Rust systems.",
        skills=["rust"],
    )
    refresh_lexeme_df(db_conn)

    missing_dir_cfg = load_limits().embedding.model_copy(update={"local_dir": str(tmp_path / "missing-models")})
    resp = search(
        db_conn,
        query="rust",
        k=5,
        debug=True,
        embedding_config=missing_dir_cfg,
        reranker=NoopReranker(),  # only the embedder is missing here; CI has no reranker files either
    )
    assert resp.degraded == ["embedding_unavailable"]
    assert [r.posting_id for r in resp.results] == [pid]
    assert resp.results[0].stage_scores is not None
    assert resp.results[0].stage_scores.vector_score is None
    assert resp.results[0].stage_scores.fulltext_score is not None


def test_rerank_hook_reorders_head_and_records_degraded_flag(db_conn: Connection[TupleRow]) -> None:
    encoder = DeterministicFakeEncoder()
    source_id = _setup_model_and_source(db_conn, "svc-rerank")
    ids = [
        _insert_posting_with_embedding(
            db_conn,
            encoder=encoder,
            source_id=source_id,
            external_id=f"rr-{idx}",
            title=f"Python Engineer {idx}",
            description="SYNTHETIC Python backend.",
            skills=["python"],
        )
        for idx in range(4)
    ]
    refresh_lexeme_df(db_conn)

    class _MockTimeoutReranker:
        def rerank(
            self,
            query: str,
            candidates: Sequence[RerankCandidate],
            *,
            timeout_ms: int,
        ) -> tuple[list[RerankOutput], list[str]]:
            del query, timeout_ms
            reversed_head = list(reversed(candidates))
            return (
                [
                    RerankOutput(posting_id=c.posting_id, score=float(len(reversed_head) - i))
                    for i, c in enumerate(reversed_head)
                ],
                ["rerank_timeout"],
            )

    cfg = load_limits().retrieval.model_copy(update={"rerank_depth": 2})
    svc = SearchService(encoder=encoder, reranker=_MockTimeoutReranker(), retrieval_config=cfg)
    resp = svc.search(db_conn, query="python", k=4, debug=True, exact_vector=True)

    assert len(resp.results) == 4
    assert set(r.posting_id for r in resp.results) == set(ids)
    assert resp.degraded == ["rerank_timeout"]
    assert resp.results[0].stage_scores is not None
    assert resp.results[0].stage_scores.rerank_rank == 1
    assert resp.results[2].stage_scores is not None
    assert resp.results[2].stage_scores.rerank_rank is None


def test_search_requires_non_empty_query_or_profile(db_conn: Connection[TupleRow]) -> None:
    with pytest.raises(ValueError, match="non-empty"):
        search(db_conn, query="   ")
