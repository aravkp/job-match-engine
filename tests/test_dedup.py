"""Tests for two-stage posting deduplication (MinHash + embedding similarity) and CLI."""

from __future__ import annotations

import csv
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest
from psycopg import Connection
from psycopg.rows import TupleRow
from psycopg_pool import ConnectionPool
from typer.testing import CliRunner

from jobmatch.cli import app
from jobmatch.config import PROJECT_ROOT, DedupConfig
from jobmatch.db import get_query, set_hnsw_search_params
from jobmatch.embed.handler import format_halfvec_literal
from jobmatch.extraction.merge import extract_and_persist_posting
from jobmatch.ingest.adapters.base import BoardConfig
from jobmatch.ingest.dedup import (
    CANDIDATE_PAIR_CSV_FIELDS,
    CandidatePair,
    DedupPosting,
    compute_dedup_precision,
    compute_minhash,
    dedup_all,
    dedup_company,
    find_company_duplicate_pairs,
    find_minhash_candidates,
    merge_city_lists,
    plan_company_dedup,
    shingle_description,
    title_key,
    titles_match,
    write_candidate_pairs_csv,
)
from jobmatch.ingest.normalize import normalize_posting
from jobmatch.ingest.runs import ensure_source
from jobmatch.ingest.upsert import upsert_posting
from jobmatch.models.posting import RawPosting, SourceKind
from jobmatch.queue import enqueue_job, get_job
from jobmatch.worker import Worker, create_default_handler_registry

runner = CliRunner()

_BASE_DESCRIPTION = (
    "SYNTHETIC We are building distributed storage and retrieval services in Python and Postgres. "
    "You will design fault-tolerant ingestion pipelines, profile SQL query latency, write clear unit tests, "
    "collaborate with product engineers, and ship reliable backend systems for developer workflows across India."
)


def _unit_vec(primary: float = 1.0, secondary: float = 0.0, dims: int = 384) -> list[float]:
    arr = np.zeros(dims, dtype=np.float32)
    arr[0] = primary
    arr[1] = secondary
    norm = float(np.linalg.norm(arr))
    if norm > 0:
        arr = arr / norm
    return [float(x) for x in arr]


def _ensure_model_row(conn: Connection[TupleRow], *, model_id: int = 1) -> None:
    conn.execute(
        """
        INSERT INTO embedding_models (id, name, dims, file_sha256, doc_template)
        VALUES (%s, 'synthetic-dedup-model', 384, 'syntheticsha256', 'synthetic-template')
        ON CONFLICT (id) DO NOTHING
        """,
        (model_id,),
    )


_SOURCE_KINDS: dict[str, SourceKind] = {
    "greenhouse": "greenhouse",
    "ashby": "ashby",
    "lever": "lever",
    "hn": "hn",
}


def _insert_posting_with_embedding(
    conn: Connection[TupleRow],
    *,
    board: BoardConfig,
    external_id: str,
    title: str,
    company: str,
    location: str | None,
    description: str,
    first_seen_at: datetime,
    vector: list[float] | None,
    run_extract: bool = True,
    cities_override: list[str] | None = None,
    model_id: int = 1,
) -> int:
    source_id = ensure_source(conn, board)
    source_kind: SourceKind | None = _SOURCE_KINDS.get(board.kind)
    raw = RawPosting(
        external_id=external_id,
        url=f"https://example.invalid/{board.slug}/jobs/{external_id}",
        title=title,
        company=company,
        location=location,
        description=description,
        posted_at=first_seen_at,
        source_kind=source_kind,
    )
    normalized = normalize_posting(raw)
    result = upsert_posting(conn, source_id, normalized)
    conn.execute(
        "UPDATE postings SET first_seen_at = %s WHERE id = %s",
        (first_seen_at, result.posting_id),
    )
    if run_extract:
        extract_and_persist_posting(conn, posting_id=result.posting_id, posting=normalized)
    if cities_override is not None:
        conn.execute(
            "UPDATE postings SET cities = %s WHERE id = %s",
            (cities_override, result.posting_id),
        )
    if vector is not None:
        _ensure_model_row(conn, model_id=model_id)
        conn.execute(
            """
            INSERT INTO posting_embeddings (posting_id, model_id, content_hash, embedding)
            VALUES (%s, %s, %s, %s::halfvec)
            ON CONFLICT (posting_id, model_id) DO UPDATE SET
                content_hash = EXCLUDED.content_hash,
                embedding = EXCLUDED.embedding
            """,
            (result.posting_id, model_id, normalized.content_hash, format_halfvec_literal(vector)),
        )
    return result.posting_id


# ---------- Unit tests ----------


def test_shingle_description_and_minhash_determinism() -> None:
    assert shingle_description("   ---   ") == []
    assert compute_minhash("   ---   ") is None

    cpp_shingles = shingle_description("Build C++ systems", shingle_size=3)
    csharp_shingles = shingle_description("Build C# systems", shingle_size=3)
    assert cpp_shingles == [b"build c++ systems"]
    assert csharp_shingles == [b"build c# systems"]

    # Fallback when fewer tokens than shingle_size.
    assert shingle_description("Python SQL", shingle_size=3) == [b"python", b"sql"]

    # Non-Latin words are tokenized so shared ASCII tokens do not cause false 1.0 MinHash matches.
    zh_backend = compute_minhash("数据工程师 Python SQL", num_perm=128, shingle_size=3, seed=1)
    zh_frontend = compute_minhash("前端工程师 Python SQL", num_perm=128, shingle_size=3, seed=1)
    assert zh_backend is not None and zh_frontend is not None
    assert zh_backend.jaccard(zh_frontend) == 0.0

    m1 = compute_minhash(_BASE_DESCRIPTION, num_perm=128, shingle_size=3, seed=1)
    m2 = compute_minhash(_BASE_DESCRIPTION, num_perm=128, shingle_size=3, seed=1)
    assert m1 is not None and m2 is not None
    assert m1.jaccard(m2) == 1.0


def test_find_minhash_candidates_large_company_lsh_prefilter() -> None:
    cfg = DedupConfig(minhash_threshold=0.8, embedding_threshold=0.9, num_perm=128, shingle_size=3, seed=1)
    now = datetime(2026, 12, 16, 1, 0, tzinfo=UTC)
    postings: list[DedupPosting] = []
    # > 500 postings triggers the MinHashLSH prefilter branch.
    for idx in range(510):
        desc = (
            f"SYNTHETIC unique role number {idx} working on specialized compiler {idx * 7} "
            f"with protocol buffer module {idx * 13} and service team {idx * 19} in division {idx}."
        )
        postings.append(
            DedupPosting(
                id=idx + 1,
                company_norm="examplecorp",
                title=f"Engineer {idx}",
                url=f"https://example.invalid/jobs/{idx + 1}",
                description=desc,
                first_seen_at=now,
            )
        )
    # Make posting 511 near-identical to posting 1.
    postings.append(
        DedupPosting(
            id=511,
            company_norm="examplecorp",
            title="Engineer 0 Duplicate",
            url="https://example.invalid/jobs/511",
            description=postings[0].description + " Apply online.",
            first_seen_at=now,
        )
    )

    candidates = find_minhash_candidates(postings, cfg)
    pair_ids = [(a.id, b.id) for a, b, _ in candidates]
    assert (1, 511) in pair_ids


def test_merge_city_lists_and_plan_company_dedup() -> None:
    assert merge_city_lists([None, []]) is None
    assert merge_city_lists([["Bengaluru"], ["hyderabad", "Bengaluru"], ["Pune"]]) == [
        "Bengaluru",
        "hyderabad",
        "Pune",
    ]

    t1 = datetime(2026, 12, 10, 9, 0, tzinfo=UTC)
    t2 = datetime(2026, 12, 11, 9, 0, tzinfo=UTC)
    p_late_low_id = DedupPosting(
        id=1,
        company_norm="examplecorp",
        title="Backend Engineer",
        url="https://example.invalid/1",
        description=_BASE_DESCRIPTION,
        first_seen_at=t2,
        cities=["Hyderabad"],
    )
    p_early_high_id = DedupPosting(
        id=5,
        company_norm="examplecorp",
        title="Backend Engineer",
        url="https://example.invalid/5",
        description=_BASE_DESCRIPTION,
        first_seen_at=t1,
        cities=["Bengaluru"],
    )
    p_tie_lowest_id = DedupPosting(
        id=2,
        company_norm="examplecorp",
        title="Backend Engineer",
        url="https://example.invalid/2",
        description=_BASE_DESCRIPTION,
        first_seen_at=t1,
        cities=["Pune"],
    )

    pairs = [
        CandidatePair(
            posting_id_a=1,
            posting_id_b=5,
            company_norm="examplecorp",
            title_a="Backend Engineer",
            title_b="Backend Engineer",
            url_a="https://example.invalid/1",
            url_b="https://example.invalid/5",
            minhash_jaccard=0.95,
            cosine_similarity=0.98,
        ),
        CandidatePair(
            posting_id_a=2,
            posting_id_b=5,
            company_norm="examplecorp",
            title_a="Backend Engineer",
            title_b="Backend Engineer",
            url_a="https://example.invalid/2",
            url_b="https://example.invalid/5",
            minhash_jaccard=0.95,
            cosine_similarity=0.98,
        ),
    ]
    canon_ids, canon_cities = plan_company_dedup([p_late_low_id, p_early_high_id, p_tie_lowest_id], pairs)
    # Earliest first_seen_at (t1) ties between id=2 and id=5 -> lowest id=2 wins.
    assert canon_ids == {2: None, 5: 2, 1: 2}
    assert canon_cities == {
        2: ["Pune", "Bengaluru", "Hyderabad"],
        5: ["Bengaluru"],
        1: ["Hyderabad"],
    }

    # Stale merged cities on a singleton or demoted canonical are reset from own_cities.
    demoted_canon = DedupPosting(
        id=10,
        company_norm="examplecorp",
        title="Backend Engineer",
        url="https://example.invalid/10",
        description=_BASE_DESCRIPTION,
        first_seen_at=t2,
        canonical_id=None,
        cities=["Hyderabad", "Pune"],
        own_cities=["Hyderabad"],
    )
    new_canon = DedupPosting(
        id=11,
        company_norm="examplecorp",
        title="Backend Engineer",
        url="https://example.invalid/11",
        description=_BASE_DESCRIPTION,
        first_seen_at=t1,
        canonical_id=None,
        cities=["Bengaluru"],
        own_cities=["Bengaluru"],
    )
    solo_formerly_merged = DedupPosting(
        id=12,
        company_norm="examplecorp",
        title="Frontend Engineer",
        url="https://example.invalid/12",
        description=_BASE_DESCRIPTION,
        first_seen_at=t1,
        canonical_id=None,
        cities=["Chennai", "Mumbai"],
        own_cities=["Chennai"],
    )
    demote_pair = CandidatePair(
        posting_id_a=10,
        posting_id_b=11,
        company_norm="examplecorp",
        title_a="Backend Engineer",
        title_b="Backend Engineer",
        url_a="https://example.invalid/10",
        url_b="https://example.invalid/11",
        minhash_jaccard=1.0,
        cosine_similarity=1.0,
    )
    re_canon_ids, re_cities = plan_company_dedup(
        [demoted_canon, new_canon, solo_formerly_merged],
        [demote_pair],
    )
    assert re_canon_ids == {11: None, 10: 11, 12: None}
    assert re_cities == {
        11: ["Bengaluru", "Hyderabad"],
        10: ["Hyderabad"],
        12: ["Chennai"],
    }


def _titled(posting_id: int, title: str, location: str | None, own_cities: list[str] | None) -> DedupPosting:
    return DedupPosting(
        id=posting_id,
        company_norm="examplecorp",
        title=title,
        location_raw=location,
        url=f"https://example.invalid/{posting_id}",
        description=_BASE_DESCRIPTION,
        first_seen_at=datetime(2026, 12, 10, 9, 0, tzinfo=UTC),
        cities=own_cities,
    )


def test_title_key_ignores_own_place_words_only() -> None:
    blr = _titled(1, "Backend Engineer - Bengaluru", "Bengaluru, India", ["Bengaluru"])
    pune = _titled(2, "Backend Engineer (Pune)", "Pune", ["Pune"])
    plain = _titled(3, "Backend Engineer", "Hyderabad, India", ["Hyderabad"])
    senior = _titled(4, "Senior Backend Engineer", "Bengaluru, India", ["Bengaluru"])
    frontend = _titled(5, "Frontend Engineer", "Bengaluru, India", ["Bengaluru"])
    no_location = _titled(6, "Backend Engineer", None, None)
    only_place = _titled(7, "Bengaluru", "Bengaluru", ["Bengaluru"])
    # A city named in the title but not in this posting's own location is part of the title.
    other_city_in_title = _titled(8, "Backend Engineer Pune", "Bengaluru", ["Bengaluru"])

    assert title_key(blr) == ("backend", "engineer")
    assert title_key(pune) == ("backend", "engineer")
    assert titles_match(blr, pune)
    assert titles_match(blr, plain)
    assert titles_match(plain, no_location)
    assert not titles_match(blr, senior)
    assert not titles_match(blr, frontend)
    assert title_key(only_place) == ("bengaluru",)
    assert title_key(other_city_in_title) == ("backend", "engineer", "pune")
    assert not titles_match(other_city_in_title, plain)


# ---------- Postgres integration tests ----------


def test_dedup_merges_same_company_and_cities_but_not_across_companies(
    db_conn: Connection[TupleRow],
) -> None:
    t1 = datetime(2026, 12, 10, 9, 0, tzinfo=UTC)
    t2 = datetime(2026, 12, 11, 9, 0, tzinfo=UTC)

    gh_example = BoardConfig(kind="greenhouse", slug="examplecorp", name="Examplecorp")
    lever_example = BoardConfig(kind="lever", slug="examplecorp-lever", name="Examplecorp Inc.")
    gh_acme = BoardConfig(kind="greenhouse", slug="acmelabs", name="Acme Labs")

    p1 = _insert_posting_with_embedding(
        db_conn,
        board=gh_example,
        external_id="ex-blr",
        title="Backend Engineer",
        company="Examplecorp",
        location="Bengaluru, India",
        description=_BASE_DESCRIPTION + " Role based in our core platform group.",
        first_seen_at=t1,
        vector=_unit_vec(1.0, 0.0),
    )
    p2 = _insert_posting_with_embedding(
        db_conn,
        board=lever_example,
        external_id="ex-hyd",
        title="Backend Engineer",
        company="Examplecorp Inc.",
        location="Hyderabad, India",
        description=_BASE_DESCRIPTION + " Role based in our core platform team.",
        first_seen_at=t2,
        vector=_unit_vec(0.99, 0.05),  # cos sim > 0.99
    )
    p_other_co = _insert_posting_with_embedding(
        db_conn,
        board=gh_acme,
        external_id="acme-blr",
        title="Backend Engineer",
        company="Acme Labs",
        location="Bengaluru, India",
        description=_BASE_DESCRIPTION + " Role based in our core platform group.",
        first_seen_at=t1,
        vector=_unit_vec(1.0, 0.0),
    )

    summary = dedup_all(db_conn)
    assert summary.companies_processed == 2
    assert summary.verified_pairs == 1
    assert summary.canonical_rows_updated == 1
    assert summary.city_lists_updated == 1

    rows = db_conn.execute(
        "SELECT id, canonical_id, cities FROM postings WHERE id = ANY(%s) ORDER BY id",
        ([p1, p2, p_other_co],),
    ).fetchall()
    assert rows == [
        (p1, None, ["Bengaluru", "Hyderabad"]),
        (p2, p1, ["Hyderabad"]),
        (p_other_co, None, ["Bengaluru"]),
    ]

    # Search queries in db/key_queries.sql return canonical rows only.
    fts_rows = db_conn.execute(get_query("fts_search"), {"query": "distributed storage", "n": 10}).fetchall()
    fts_ids = {int(r[0]) for r in fts_rows}
    assert fts_ids == {p1, p_other_co}
    assert p2 not in fts_ids

    set_hnsw_search_params(db_conn, ef_search=100, iterative_scan="strict_order")
    vec_rows = db_conn.execute(
        get_query("vector_search"),
        {
            "qvec": format_halfvec_literal(_unit_vec(1.0, 0.0)),
            "remote_types": None,
            "include_unknown": True,
            "n": 10,
        },
    ).fetchall()
    vec_ids = {int(r[0]) for r in vec_rows}
    assert vec_ids == {p1, p_other_co}
    assert p2 not in vec_ids


def test_dedup_canonical_choice_is_deterministic_and_second_run_changes_nothing(
    db_conn: Connection[TupleRow],
) -> None:
    t_early = datetime(2026, 12, 10, 9, 0, tzinfo=UTC)
    t_late = datetime(2026, 12, 12, 9, 0, tzinfo=UTC)
    board = BoardConfig(kind="greenhouse", slug="examplecorp", name="Examplecorp")

    # Insert later-seen row first so it gets the lowest id, then earlier-seen rows tying on timestamp.
    p_late_low_id = _insert_posting_with_embedding(
        db_conn,
        board=board,
        external_id="job-late",
        title="Platform Engineer",
        company="Examplecorp",
        location="Mumbai, India",
        description=_BASE_DESCRIPTION,
        first_seen_at=t_late,
        vector=_unit_vec(1.0, 0.0),
    )
    p_early_mid_id = _insert_posting_with_embedding(
        db_conn,
        board=board,
        external_id="job-early-1",
        title="Platform Engineer",
        company="Examplecorp",
        location="Bengaluru, India",
        description=_BASE_DESCRIPTION,
        first_seen_at=t_early,
        vector=_unit_vec(1.0, 0.0),
    )
    p_early_high_id = _insert_posting_with_embedding(
        db_conn,
        board=board,
        external_id="job-early-2",
        title="Platform Engineer",
        company="Examplecorp",
        location="Hyderabad, India",
        description=_BASE_DESCRIPTION,
        first_seen_at=t_early,
        vector=_unit_vec(1.0, 0.0),
    )
    assert p_late_low_id < p_early_mid_id < p_early_high_id

    first = dedup_company(db_conn, company_norm="examplecorp")
    assert first.canonical_rows_updated == 2
    assert first.city_lists_updated == 1

    snapshot_after_first = db_conn.execute(
        "SELECT id, canonical_id, cities, xmax::text FROM postings ORDER BY id"
    ).fetchall()
    assert [(r[0], r[1], r[2]) for r in snapshot_after_first] == [
        (p_late_low_id, p_early_mid_id, ["Mumbai"]),
        (p_early_mid_id, None, ["Bengaluru", "Hyderabad", "Mumbai"]),
        (p_early_high_id, p_early_mid_id, ["Hyderabad"]),
    ]

    second = dedup_company(db_conn, company_norm="examplecorp")
    assert second.canonical_rows_updated == 0
    assert second.city_lists_updated == 0

    snapshot_after_second = db_conn.execute(
        "SELECT id, canonical_id, cities, xmax::text FROM postings ORDER BY id"
    ).fetchall()
    assert snapshot_after_second == snapshot_after_first


def test_dedup_rejects_pair_passing_minhash_but_failing_embedding_check(
    db_conn: Connection[TupleRow],
) -> None:
    t1 = datetime(2026, 12, 10, 9, 0, tzinfo=UTC)
    board = BoardConfig(kind="greenhouse", slug="examplecorp", name="Examplecorp")

    # Near-identical boilerplate description -> passes MinHash (>= 0.8), but orthogonal embeddings -> fails check.
    p1 = _insert_posting_with_embedding(
        db_conn,
        board=board,
        external_id="role-backend",
        title="Senior Backend Engineer",
        company="Examplecorp",
        location="Bengaluru, India",
        description=_BASE_DESCRIPTION + " Focus on backend APIs.",
        first_seen_at=t1,
        vector=_unit_vec(1.0, 0.0),
    )
    p2 = _insert_posting_with_embedding(
        db_conn,
        board=board,
        external_id="role-frontend",
        title="Senior Frontend Engineer",
        company="Examplecorp",
        location="Bengaluru, India",
        description=_BASE_DESCRIPTION + " Focus on frontend UI.",
        first_seen_at=t1 + timedelta(hours=1),
        vector=_unit_vec(0.0, 1.0),  # cosine similarity = 0.0 < 0.9
    )

    result = dedup_company(db_conn, company_norm="examplecorp")
    assert result.candidate_pairs_minhash == 1
    assert result.rejected_embedding == 1
    assert result.verified_pairs == 0
    assert result.canonical_rows_updated == 0

    rows = db_conn.execute(
        "SELECT id, canonical_id FROM postings WHERE id = ANY(%s) ORDER BY id",
        ([p1, p2],),
    ).fetchall()
    assert rows == [(p1, None), (p2, None)]


def test_dedup_rejects_pair_passing_minhash_and_embedding_but_with_different_titles(
    db_conn: Connection[TupleRow],
) -> None:
    t1 = datetime(2026, 12, 10, 9, 0, tzinfo=UTC)
    board = BoardConfig(kind="greenhouse", slug="examplecorp", name="Examplecorp")

    # One shared description and near-identical embeddings (cosine > 0.99): only the titles differ.
    # The pinned model gives such pairs cosine above 0.98, so the embedding check alone would merge them.
    backend = _insert_posting_with_embedding(
        db_conn,
        board=board,
        external_id="title-backend",
        title="Backend Engineer",
        company="Examplecorp",
        location="Bengaluru, India",
        description=_BASE_DESCRIPTION,
        first_seen_at=t1,
        vector=_unit_vec(1.0, 0.0),
    )
    senior = _insert_posting_with_embedding(
        db_conn,
        board=board,
        external_id="title-senior",
        title="Senior Backend Engineer",
        company="Examplecorp",
        location="Bengaluru, India",
        description=_BASE_DESCRIPTION,
        first_seen_at=t1 + timedelta(hours=1),
        vector=_unit_vec(0.99, 0.05),
    )
    # The same role with the city in its title still merges with the first posting.
    pune = _insert_posting_with_embedding(
        db_conn,
        board=board,
        external_id="title-pune",
        title="Backend Engineer - Pune",
        company="Examplecorp",
        location="Pune, India",
        description=_BASE_DESCRIPTION,
        first_seen_at=t1 + timedelta(hours=2),
        vector=_unit_vec(0.99, 0.05),
    )

    result = dedup_company(db_conn, company_norm="examplecorp")
    assert result.candidate_pairs_minhash == 3
    assert result.rejected_embedding == 0
    assert result.rejected_title == 2  # senior-backend and senior-pune
    assert result.verified_pairs == 1

    rows = db_conn.execute(
        "SELECT id, canonical_id, cities FROM postings WHERE id = ANY(%s) ORDER BY id",
        ([backend, senior, pune],),
    ).fetchall()
    assert rows == [
        (backend, None, ["Bengaluru", "Pune"]),
        (senior, None, ["Bengaluru"]),
        (pune, backend, ["Pune"]),
    ]


def test_dedup_waits_for_missing_embeddings_and_promotes_when_canonical_expires(
    db_conn: Connection[TupleRow],
) -> None:
    t1 = datetime(2026, 12, 10, 9, 0, tzinfo=UTC)
    board = BoardConfig(kind="greenhouse", slug="examplecorp", name="Examplecorp")

    p1 = _insert_posting_with_embedding(
        db_conn,
        board=board,
        external_id="dup-a",
        title="Data Engineer",
        company="Examplecorp",
        location="Bengaluru, India",
        description=_BASE_DESCRIPTION,
        first_seen_at=t1,
        vector=_unit_vec(1.0, 0.0),
    )
    p2 = _insert_posting_with_embedding(
        db_conn,
        board=board,
        external_id="dup-b",
        title="Data Engineer",
        company="Examplecorp",
        location="Pune, India",
        description=_BASE_DESCRIPTION,
        first_seen_at=t1 + timedelta(hours=2),
        vector=None,
    )

    before_embed = dedup_company(db_conn, company_norm="examplecorp")
    assert before_embed.candidate_pairs_minhash == 1
    assert before_embed.skipped_missing_embedding == 1
    assert before_embed.verified_pairs == 0
    assert before_embed.canonical_rows_updated == 0

    # Add p2's embedding and re-run -> now merges.
    db_conn.execute(
        """
        INSERT INTO posting_embeddings (posting_id, model_id, content_hash, embedding)
        SELECT id, 1, content_hash, %s::halfvec FROM postings WHERE id = %s
        """,
        (format_halfvec_literal(_unit_vec(1.0, 0.0)), p2),
    )
    after_embed = dedup_company(db_conn, company_norm="examplecorp")
    assert after_embed.verified_pairs == 1
    assert after_embed.canonical_rows_updated == 1

    # Expire p1 -> p2 must become canonical again on the next dedup run.
    db_conn.execute("UPDATE postings SET status = 'expired' WHERE id = %s", (p1,))
    after_expire = dedup_company(db_conn, company_norm="examplecorp")
    assert after_expire.canonical_rows_updated == 1
    row_p2 = db_conn.execute("SELECT canonical_id FROM postings WHERE id = %s", (p2,)).fetchone()
    assert row_p2 == (None,)


def test_dedup_drops_city_when_duplicate_expires_or_text_changes(
    db_conn: Connection[TupleRow],
) -> None:
    t1 = datetime(2026, 12, 10, 9, 0, tzinfo=UTC)
    t2 = datetime(2026, 12, 11, 9, 0, tzinfo=UTC)
    board = BoardConfig(kind="greenhouse", slug="examplecorp", name="Examplecorp")

    p1 = _insert_posting_with_embedding(
        db_conn,
        board=board,
        external_id="unmerge-1",
        title="Backend Engineer",
        company="Examplecorp",
        location="Bengaluru, India",
        description=_BASE_DESCRIPTION,
        first_seen_at=t1,
        vector=_unit_vec(1.0, 0.0),
    )
    p2 = _insert_posting_with_embedding(
        db_conn,
        board=board,
        external_id="unmerge-2",
        title="Backend Engineer",
        company="Examplecorp",
        location="Hyderabad, India",
        description=_BASE_DESCRIPTION,
        first_seen_at=t2,
        vector=_unit_vec(1.0, 0.0),
    )

    first = dedup_company(db_conn, company_norm="examplecorp")
    assert first.canonical_rows_updated == 1
    assert first.city_lists_updated == 1
    assert db_conn.execute("SELECT cities FROM postings WHERE id = %s", (p1,)).fetchone() == (
        ["Bengaluru", "Hyderabad"],
    )

    # Duplicate expires -> canonical must drop Hyderabad on the next dedup pass.
    db_conn.execute("UPDATE postings SET status = 'expired' WHERE id = %s", (p2,))
    after_expire = dedup_company(db_conn, company_norm="examplecorp")
    assert after_expire.city_lists_updated == 1
    assert db_conn.execute("SELECT canonical_id, cities FROM postings WHERE id = %s", (p1,)).fetchone() == (
        None,
        ["Bengaluru"],
    )
    assert dedup_company(db_conn, company_norm="examplecorp").city_lists_updated == 0

    # Reactivate p2 -> merges again.
    db_conn.execute("UPDATE postings SET status = 'active' WHERE id = %s", (p2,))
    re_merged = dedup_company(db_conn, company_norm="examplecorp")
    assert re_merged.canonical_rows_updated == 0  # p2 still had canonical_id = p1
    assert re_merged.city_lists_updated == 1
    assert db_conn.execute("SELECT cities FROM postings WHERE id = %s", (p1,)).fetchone() == (
        ["Bengaluru", "Hyderabad"],
    )

    # Change p2's description and embedding so it no longer matches p1 -> un-merges and drops Hyderabad.
    new_desc = (
        "SYNTHETIC Brand new mobile iOS and SwiftUI engineer role building consumer camera filters "
        "and Metal shaders in Hyderabad."
    )
    _insert_posting_with_embedding(
        db_conn,
        board=board,
        external_id="unmerge-2",
        title="iOS Engineer",
        company="Examplecorp",
        location="Hyderabad, India",
        description=new_desc,
        first_seen_at=t2,
        vector=_unit_vec(0.0, 1.0),
    )
    after_edit = dedup_company(db_conn, company_norm="examplecorp")
    assert after_edit.canonical_rows_updated == 1
    assert after_edit.city_lists_updated == 1
    assert db_conn.execute(
        "SELECT id, canonical_id, cities FROM postings WHERE id = ANY(%s) ORDER BY id",
        ([p1, p2],),
    ).fetchall() == [
        (p1, None, ["Bengaluru"]),
        (p2, None, ["Hyderabad"]),
    ]


def test_dedup_resets_cities_when_canonical_changes_and_on_repromotion(
    db_conn: Connection[TupleRow],
) -> None:
    t_early = datetime(2026, 12, 9, 9, 0, tzinfo=UTC)
    t_mid = datetime(2026, 12, 10, 9, 0, tzinfo=UTC)
    t_late = datetime(2026, 12, 11, 9, 0, tzinfo=UTC)
    board = BoardConfig(kind="greenhouse", slug="examplecorp", name="Examplecorp")

    p_mid = _insert_posting_with_embedding(
        db_conn,
        board=board,
        external_id="shift-mid",
        title="Platform Engineer",
        company="Examplecorp",
        location="Hyderabad, India",
        description=_BASE_DESCRIPTION,
        first_seen_at=t_mid,
        vector=_unit_vec(1.0, 0.0),
    )
    p_late = _insert_posting_with_embedding(
        db_conn,
        board=board,
        external_id="shift-late",
        title="Platform Engineer",
        company="Examplecorp",
        location="Pune, India",
        description=_BASE_DESCRIPTION,
        first_seen_at=t_late,
        vector=_unit_vec(1.0, 0.0),
    )

    dedup_company(db_conn, company_norm="examplecorp")
    assert db_conn.execute(
        "SELECT id, canonical_id, cities FROM postings WHERE id = ANY(%s) ORDER BY id",
        ([p_mid, p_late],),
    ).fetchall() == [
        (p_mid, None, ["Hyderabad", "Pune"]),
        (p_late, p_mid, ["Pune"]),
    ]

    # Earlier-seen posting arrives and takes over as canonical: p_mid must drop Pune and get its own city back.
    p_early = _insert_posting_with_embedding(
        db_conn,
        board=board,
        external_id="shift-early",
        title="Platform Engineer",
        company="Examplecorp",
        location="Bengaluru, India",
        description=_BASE_DESCRIPTION,
        first_seen_at=t_early,
        vector=_unit_vec(1.0, 0.0),
    )
    shift = dedup_company(db_conn, company_norm="examplecorp")
    assert shift.canonical_rows_updated == 2
    assert shift.city_lists_updated == 2
    assert db_conn.execute(
        "SELECT id, canonical_id, cities FROM postings WHERE id = ANY(%s) ORDER BY id",
        ([p_mid, p_late, p_early],),
    ).fetchall() == [
        (p_mid, p_early, ["Hyderabad"]),
        (p_late, p_early, ["Pune"]),
        (p_early, None, ["Bengaluru", "Hyderabad", "Pune"]),
    ]

    # Expire p_early and p_late -> p_mid is promoted again, keeping only its own city.
    db_conn.execute("UPDATE postings SET status = 'expired' WHERE id = ANY(%s)", ([p_early, p_late],))
    repromoted = dedup_company(db_conn, company_norm="examplecorp")
    assert repromoted.canonical_rows_updated == 1
    assert repromoted.city_lists_updated == 0
    assert db_conn.execute("SELECT canonical_id, cities FROM postings WHERE id = %s", (p_mid,)).fetchone() == (
        None,
        ["Hyderabad"],
    )


def test_worker_default_registry_handles_dedup_jobs(
    db_pool: ConnectionPool[Connection[TupleRow]],
) -> None:
    t1 = datetime(2026, 12, 10, 9, 0, tzinfo=UTC)
    board = BoardConfig(kind="greenhouse", slug="examplecorp", name="Examplecorp")
    with db_pool.connection() as conn, conn.transaction():
        p1 = _insert_posting_with_embedding(
            conn,
            board=board,
            external_id="w-1",
            title="ML Engineer",
            company="Examplecorp",
            location="Bengaluru, India",
            description=_BASE_DESCRIPTION,
            first_seen_at=t1,
            vector=_unit_vec(1.0, 0.0),
        )
        p2 = _insert_posting_with_embedding(
            conn,
            board=board,
            external_id="w-2",
            title="ML Engineer",
            company="Examplecorp",
            location="Hyderabad, India",
            description=_BASE_DESCRIPTION,
            first_seen_at=t1 + timedelta(hours=1),
            vector=_unit_vec(1.0, 0.0),
        )
        job_id = enqueue_job(
            conn,
            kind="dedup",
            dedupe_key="dedup:examplecorp",
            payload={"company_norm": "examplecorp"},
        )
        assert job_id is not None

    worker = Worker(
        db_pool,
        registry=create_default_handler_registry(),
        worker_id="dedup-worker",
        kinds=("dedup",),
    )
    assert worker.run_once() == 1

    with db_pool.connection() as conn:
        job_rec = get_job(conn, job_id)
        assert job_rec is not None and job_rec.status == "done"
        rows = conn.execute(
            "SELECT id, canonical_id, cities FROM postings WHERE id = ANY(%s) ORDER BY id",
            ([p1, p2],),
        ).fetchall()
        assert rows == [(p1, None, ["Bengaluru", "Hyderabad"]), (p2, p1, ["Hyderabad"])]

    # Also verify posting_id and empty ({}) payloads via the default dedup handler.
    with db_pool.connection() as conn, conn.transaction():
        p3 = _insert_posting_with_embedding(
            conn,
            board=board,
            external_id="w-3",
            title="ML Engineer",
            company="Examplecorp",
            location="Pune, India",
            description=_BASE_DESCRIPTION,
            first_seen_at=t1 + timedelta(hours=2),
            vector=_unit_vec(1.0, 0.0),
        )
        pid_job_id = enqueue_job(conn, kind="dedup", dedupe_key="dedup:p3", payload={"posting_id": p3})
        all_job_id = enqueue_job(conn, kind="dedup", dedupe_key="dedup:all", payload={})
        assert pid_job_id is not None and all_job_id is not None

    assert worker.run_once() == 2
    with db_pool.connection() as conn:
        p3_row = conn.execute("SELECT canonical_id FROM postings WHERE id = %s", (p3,)).fetchone()
        p1_row = conn.execute("SELECT cities FROM postings WHERE id = %s", (p1,)).fetchone()
        assert p3_row == (p1,)
        assert p1_row == (["Bengaluru", "Hyderabad", "Pune"],)

    # A posting_id job for a canonical row that has since expired still re-deduplicates its
    # company, so the surviving duplicates are promoted rather than hidden from search.
    with db_pool.connection() as conn, conn.transaction():
        conn.execute("UPDATE postings SET status = 'expired' WHERE id = %s", (p1,))
        expired_job_id = enqueue_job(conn, kind="dedup", dedupe_key="dedup:p1-expired", payload={"posting_id": p1})
        assert expired_job_id is not None

    assert worker.run_once() == 1
    with db_pool.connection() as conn:
        expired_job = get_job(conn, expired_job_id)
        assert expired_job is not None and expired_job.status == "done"
        rows = conn.execute(
            "SELECT id, canonical_id, cities FROM postings WHERE id = ANY(%s) ORDER BY id",
            ([p2, p3],),
        ).fetchall()
        assert rows == [(p2, None, ["Hyderabad", "Pune"]), (p3, p2, ["Pune"])]


# ---------- CLI tests ----------


def test_write_candidate_pairs_csv_and_cli_pairs_command(
    db_pool: ConnectionPool[Connection[TupleRow]],
    migrated_db_url: str,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    t1 = datetime(2026, 12, 10, 9, 0, tzinfo=UTC)
    board = BoardConfig(kind="greenhouse", slug="examplecorp", name="Examplecorp")
    with db_pool.connection() as conn, conn.transaction():
        p1 = _insert_posting_with_embedding(
            conn,
            board=board,
            external_id="cli-1",
            title="Backend Engineer",
            company="Examplecorp",
            location="Bengaluru, India",
            description=_BASE_DESCRIPTION,
            first_seen_at=t1,
            vector=_unit_vec(1.0, 0.0),
        )
        p2 = _insert_posting_with_embedding(
            conn,
            board=board,
            external_id="cli-2",
            title="Backend Engineer",
            company="Examplecorp",
            location="Hyderabad, India",
            description=_BASE_DESCRIPTION,
            first_seen_at=t1 + timedelta(hours=1),
            vector=_unit_vec(1.0, 0.0),
        )
        p3 = _insert_posting_with_embedding(
            conn,
            board=board,
            external_id="cli-3",
            title="Backend Engineer",
            company="Examplecorp",
            location="Pune, India",
            description=_BASE_DESCRIPTION,
            first_seen_at=t1 + timedelta(hours=2),
            vector=_unit_vec(1.0, 0.0),
        )

    out_file = tmp_path / "candidates" / "pairs.csv"
    monkeypatch.setenv("DATABASE_URL", migrated_db_url)

    res = runner.invoke(app, ["dedup", "pairs", "--sample", "2", "--out", str(out_file)])
    assert res.exit_code == 0, res.output
    assert "Wrote 2 candidate dedup pairs (out of 3 total)" in res.stdout
    assert "posting_id_a, posting_id_b, is_duplicate" in res.stdout

    with out_file.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 2
    assert tuple(rows[0].keys()) == CANDIDATE_PAIR_CSV_FIELDS
    assert all(row["is_duplicate"] == "" for row in rows)
    valid_ids = {str(p1), str(p2), str(p3)}
    assert all(row["posting_id_a"] in valid_ids and row["posting_id_b"] in valid_ids for row in rows)

    # Refuses writing inside eval/labels/.
    forbidden = PROJECT_ROOT / "eval" / "labels" / "candidate_pairs.csv"
    refused = runner.invoke(app, ["dedup", "pairs", "--sample", "50", "--out", str(forbidden)])
    assert refused.exit_code != 0
    assert "eval/labels" in refused.output
    assert not forbidden.exists()


def test_write_candidate_pairs_csv_deterministic_sampling(tmp_path: Path) -> None:
    pairs = [
        CandidatePair(
            posting_id_a=i,
            posting_id_b=i + 100,
            company_norm="examplecorp",
            title_a=f"Role {i}",
            title_b=f"Role {i}",
            url_a=f"https://example.invalid/{i}",
            url_b=f"https://example.invalid/{i + 100}",
            minhash_jaccard=0.95,
            cosine_similarity=0.97,
        )
        for i in range(1, 21)
    ]
    out_a = tmp_path / "a.csv"
    out_b = tmp_path / "b.csv"
    assert write_candidate_pairs_csv(pairs, out_path=out_a, sample=5, seed=1) == (5, 20)
    assert write_candidate_pairs_csv(pairs, out_path=out_b, sample=5, seed=1) == (5, 20)
    assert out_a.read_text(encoding="utf-8") == out_b.read_text(encoding="utf-8")


def test_cli_dedup_precision_missing_file_and_temp_labels(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    # Ensure repo eval/labels/dedup_pairs.csv is absent and invoking with no flags fails with the required message.
    assert not (PROJECT_ROOT / "eval" / "labels" / "dedup_pairs.csv").exists()
    missing_result = runner.invoke(app, ["dedup", "precision"])
    assert missing_result.exit_code != 0
    assert "the author checks 50 pairs by hand" in missing_result.output

    # Temporary labels file computes precision via --labels and via patched default path.
    labels_csv = tmp_path / "dedup_pairs.csv"
    labels_csv.write_text(
        "\n".join(
            [
                "posting_id_a,posting_id_b,is_duplicate",
                "1,2,1",
                "3,4,true",
                "5,6,yes",
                "7,8,0",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    report = compute_dedup_precision(labels_csv)
    assert report.total_pairs == 4
    assert report.true_positives == 3
    assert report.false_positives == 1
    assert report.precision == pytest.approx(0.75)

    via_flag = runner.invoke(app, ["dedup", "precision", "--labels", str(labels_csv)])
    assert via_flag.exit_code == 0, via_flag.output
    assert "precision=0.7500" in via_flag.stdout
    assert "3/4 true duplicates" in via_flag.stdout

    monkeypatch.setattr("jobmatch.cli.DEFAULT_DEDUP_LABELS_PATH", labels_csv)
    via_default = runner.invoke(app, ["dedup", "precision"])
    assert via_default.exit_code == 0, via_default.output
    assert "precision=0.7500" in via_default.stdout

    # Blank / unlabelled rows fail clearly rather than guessing.
    unlabelled = tmp_path / "unlabelled.csv"
    unlabelled.write_text("posting_id_a,posting_id_b,is_duplicate\n1,2,\n", encoding="utf-8")
    bad_result = runner.invoke(app, ["dedup", "precision", "--labels", str(unlabelled)])
    assert bad_result.exit_code != 0
    assert "is_duplicate" in bad_result.output


def test_dedup_handles_null_json_cities_in_posting_extractions(db_conn: Connection[TupleRow]) -> None:
    """Regression: JSON null `cities` in posting_extractions must not crash jsonb_array_length."""
    t1 = datetime(2026, 12, 10, 9, 0, tzinfo=UTC)
    board = BoardConfig(kind="greenhouse", slug="examplecorp", name="Examplecorp")
    p1 = _insert_posting_with_embedding(
        db_conn,
        board=board,
        external_id="null-cities-1",
        title="Remote Backend Engineer",
        company="Examplecorp",
        location="Remote - India",
        description=_BASE_DESCRIPTION,
        first_seen_at=t1,
        vector=_unit_vec(1.0, 0.0),
    )
    content_hash_row = db_conn.execute("SELECT content_hash FROM postings WHERE id = %s", (p1,)).fetchone()
    assert content_hash_row is not None
    content_hash = bytes(content_hash_row[0])

    # Overwrite rules-v1 and add an LLM extraction both with JSON null `cities`.
    db_conn.execute(
        """
        UPDATE posting_extractions
        SET fields = '{"cities": null, "skills": ["python"]}'::jsonb
        WHERE posting_id = %s
        """,
        (p1,),
    )
    db_conn.execute(
        """
        INSERT INTO posting_extractions (posting_id, content_hash, extractor, fields)
        VALUES (%s, %s, 'gemini-test/p1', '{"cities": null}'::jsonb)
        """,
        (p1, content_hash),
    )

    for use_llm in (False, True):
        postings, verified, *_ = find_company_duplicate_pairs(
            db_conn,
            company_norm="examplecorp",
            use_llm_cities=use_llm,
        )
        assert len(postings) == 1
        assert postings[0].own_cities is None
        assert verified == []

    res = dedup_company(db_conn, company_norm="examplecorp")
    assert res.postings_scanned == 1
