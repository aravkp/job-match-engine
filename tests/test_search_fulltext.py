"""Postgres tests for full-text retrieval: norm_tech(), OR-joined terms, and lexeme_df pruning."""

from __future__ import annotations

import hashlib

from psycopg import Connection
from psycopg.rows import TupleRow

from jobmatch.config import load_limits
from jobmatch.ingest.maintenance import refresh_lexeme_df
from jobmatch.models.profile import Profile, ProfileLocations
from jobmatch.models.search import Filters
from jobmatch.profile.to_query import profile_to_query
from jobmatch.search.fulltext import fulltext_search


def _insert_source(conn: Connection[TupleRow], board_slug: str = "fts-test") -> int:
    row = conn.execute(
        "INSERT INTO sources (kind, board_token, display_name) VALUES (%s, %s, %s) RETURNING id",
        ("synthetic", board_slug, "SYNTHETIC FTS test"),
    ).fetchone()
    assert row is not None
    return int(row[0])


def _insert_posting(
    conn: Connection[TupleRow],
    *,
    source_id: int,
    external_id: str,
    title: str,
    description: str,
    status: str = "active",
    canonical_id: int | None = None,
    remote_type: str | None = None,
) -> int:
    digest = hashlib.sha256(f"{external_id}:{title}:{description}".encode()).digest()
    row = conn.execute(
        """
        INSERT INTO postings (
            source_id, external_id, url, apply_url, title, company, company_norm,
            location_raw, description, content_hash, status, canonical_id, remote_type
        )
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
        RETURNING id
        """,
        (
            source_id,
            external_id,
            f"https://example.invalid/{external_id}",
            f"https://example.invalid/{external_id}/apply",
            title,
            "Examplecorp",
            "examplecorp",
            "Remote",
            description,
            digest,
            status,
            canonical_id,
            remote_type,
        ),
    ).fetchone()
    assert row is not None
    return int(row[0])


def test_cpp_csharp_dotnet_return_distinct_results(db_conn: Connection[TupleRow]) -> None:
    source_id = _insert_source(db_conn, "norm-tech-test")
    cpp_id = _insert_posting(
        db_conn,
        source_id=source_id,
        external_id="cpp-1",
        title="Systems Engineer (C++)",
        description="SYNTHETIC low-latency C++ storage and networking services.",
    )
    csharp_id = _insert_posting(
        db_conn,
        source_id=source_id,
        external_id="csharp-1",
        title="Backend Developer (C#)",
        description="SYNTHETIC C# enterprise microservices and APIs.",
    )
    dotnet_id = _insert_posting(
        db_conn,
        source_id=source_id,
        external_id="dotnet-1",
        title="Platform Engineer (.NET)",
        description="SYNTHETIC .NET 8 distributed services on Azure.",
    )

    cpp_ids = [h.posting_id for h in fulltext_search(db_conn, "C++").hits]
    csharp_ids = [h.posting_id for h in fulltext_search(db_conn, "C#").hits]
    dotnet_ids = [h.posting_id for h in fulltext_search(db_conn, ".NET").hits]

    assert cpp_ids == [cpp_id]
    assert csharp_ids == [csharp_id]
    assert dotnet_ids == [dotnet_id]
    assert len({tuple(cpp_ids), tuple(csharp_ids), tuple(dotnet_ids)}) == 3


def test_profile_style_10_word_query_returns_results(db_conn: Connection[TupleRow]) -> None:
    source_id = _insert_source(db_conn, "profile-fts")
    ml_id = _insert_posting(
        db_conn,
        source_id=source_id,
        external_id="ml-1",
        title="Junior ML Engineer",
        description="SYNTHETIC entry role working with Python, PyTorch, and SQL models.",
    )
    _insert_posting(
        db_conn,
        source_id=source_id,
        external_id="sales-1",
        title="Account Executive",
        description="SYNTHETIC enterprise sales role focused on SaaS renewals.",
    )
    refresh_lexeme_df(db_conn)

    profile = Profile(
        skills=["python", "pytorch", "sql"],
        years_experience=0,
        seniority=["entry"],
        locations=ProfileLocations(countries=["IN"], cities=["Bengaluru"], remote_ok=True),
        target_role="machine learning engineer",
    )
    query_text = profile_to_query(profile)
    assert len(query_text.split()) >= 10

    # Posting contains only a subset of the 10-word query; OR-joining still matches it.
    res = fulltext_search(db_conn, query_text)
    assert [h.posting_id for h in res.hits] == [ml_id]


def test_high_df_term_is_dropped_using_lexeme_df(db_conn: Connection[TupleRow]) -> None:
    source_id = _insert_source(db_conn, "df-drop")
    max_df = load_limits().retrieval.fts_max_df_ratio  # 0.2

    # 10 postings: every posting has "engineer" (DF = 10/10 = 1.0 > 0.2); only 1 has "rust" (DF = 1/10 = 0.1 <= 0.2).
    rust_id = _insert_posting(
        db_conn,
        source_id=source_id,
        external_id="df-0",
        title="Rust Engineer",
        description="SYNTHETIC systems programming in Rust.",
    )
    for idx in range(1, 10):
        _insert_posting(
            db_conn,
            source_id=source_id,
            external_id=f"df-{idx}",
            title="Platform Engineer",
            description="SYNTHETIC infrastructure work.",
        )
    refresh_lexeme_df(db_conn)

    res = fulltext_search(db_conn, "engineer rust", max_df_ratio=max_df)
    assert "engin" in res.dropped_lexemes
    assert res.kept_lexemes == ["rust"]
    # Because "engineer" was dropped, the 9 non-Rust postings are not returned.
    assert [h.posting_id for h in res.hits] == [rust_id]


def test_query_of_only_high_df_terms_still_returns_results(db_conn: Connection[TupleRow]) -> None:
    source_id = _insert_source(db_conn, "df-all-high")
    max_df = load_limits().retrieval.fts_max_df_ratio

    # 10 postings: all 10 contain "engineer" (DF = 1.0); 5 contain "backend" (DF = 0.5 > 0.2).
    backend_ids: list[int] = []
    for idx in range(5):
        backend_ids.append(
            _insert_posting(
                db_conn,
                source_id=source_id,
                external_id=f"high-b-{idx}",
                title="Backend Engineer",
                description="SYNTHETIC backend service.",
            )
        )
    for idx in range(5, 10):
        _insert_posting(
            db_conn,
            source_id=source_id,
            external_id=f"high-f-{idx}",
            title="Frontend Engineer",
            description="SYNTHETIC frontend service.",
        )
    refresh_lexeme_df(db_conn)

    res = fulltext_search(db_conn, "engineer backend", max_df_ratio=max_df)
    # Both terms exceed max_df_ratio, so the rarest ('backend', ndoc=5) is retained instead of dropping all terms.
    assert res.kept_lexemes == ["backend"]
    assert res.dropped_lexemes == ["engin"]
    assert set(h.posting_id for h in res.hits) == set(backend_ids)

    # An unseen term (ndoc=0) must not cause the only matching high-DF term to be dropped.
    res_with_unseen = fulltext_search(db_conn, "engineer nonexistentterm", max_df_ratio=max_df)
    assert "engin" in res_with_unseen.kept_lexemes
    assert len(res_with_unseen.hits) == 10


def test_fulltext_respects_active_canonical_and_filters(db_conn: Connection[TupleRow]) -> None:
    source_id = _insert_source(db_conn, "fts-filter")
    active_id = _insert_posting(
        db_conn,
        source_id=source_id,
        external_id="a1",
        title="Python Engineer",
        description="SYNTHETIC Python APIs.",
        remote_type="remote",
    )
    _insert_posting(
        db_conn,
        source_id=source_id,
        external_id="a2-dup",
        title="Python Engineer",
        description="SYNTHETIC Python APIs duplicate.",
        canonical_id=active_id,
        remote_type="remote",
    )
    _insert_posting(
        db_conn,
        source_id=source_id,
        external_id="a3-exp",
        title="Python Engineer",
        description="SYNTHETIC Python APIs expired.",
        status="expired",
        remote_type="remote",
    )
    _insert_posting(
        db_conn,
        source_id=source_id,
        external_id="a4-onsite",
        title="Python Engineer",
        description="SYNTHETIC Python APIs onsite.",
        remote_type="onsite",
    )

    res = fulltext_search(
        db_conn,
        "python",
        filters=Filters(remote_types=["remote"], include_unknown_remote_type=False),
    )
    assert [h.posting_id for h in res.hits] == [active_id]
