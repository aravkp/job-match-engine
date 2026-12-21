"""Unit and database tests for T29: bench/load_synthetic.py and bench/latency.py."""

from __future__ import annotations

import json
import math
import platform
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import psycopg
import pytest
from psycopg import Connection
from psycopg.rows import TupleRow
from psycopg_pool import ConnectionPool

from bench import latency, load_synthetic
from bench._common import BENCH_QUERIES
from eval.snapshot import (
    EmbeddingModelInfo,
    SnapshotPosting,
    write_snapshot_files,
)
from jobmatch.config import load_limits
from jobmatch.ingest.adapters.base import BoardConfig
from jobmatch.ingest.runs import ensure_source
from jobmatch.ingest.seed import DeterministicFakeEncoder


def test_percentile_calculations_against_hand_examples() -> None:
    assert latency.compute_percentile([10.0, 20.0, 30.0, 40.0, 50.0], 50.0) == pytest.approx(30.0)
    assert latency.compute_percentile([10.0, 20.0, 30.0, 40.0, 50.0], 95.0) == pytest.approx(48.0)
    assert latency.compute_percentile([40.0, 10.0, 50.0, 20.0, 30.0], 95.0) == pytest.approx(48.0)
    assert latency.compute_percentile([1.0, 2.0, 3.0, 4.0], 50.0) == pytest.approx(2.5)
    assert latency.compute_percentile([1.0, 2.0, 3.0, 4.0], 95.0) == pytest.approx(3.85)
    assert latency.compute_percentile([7.5], 95.0) == pytest.approx(7.5)

    summary = latency.summarize_latencies_ms([10.0, 20.0, 30.0, 40.0, 50.0])
    assert summary.count == 5
    assert summary.p50_ms == 30.0
    assert summary.p95_ms == 48.0
    assert summary.mean_ms == 30.0
    assert summary.min_ms == 10.0
    assert summary.max_ms == 50.0

    with pytest.raises(ValueError):
        latency.compute_percentile([], 50.0)
    with pytest.raises(ValueError):
        latency.compute_percentile([1.0, math.nan], 50.0)
    with pytest.raises(ValueError):
        latency.compute_percentile([1.0, 2.0], -1.0)
    with pytest.raises(ValueError):
        latency.compute_percentile([1.0, 2.0], 101.0)


def test_size_calculations_and_extrapolation_against_hand_examples() -> None:
    assert latency.bytes_to_mb(0) == 0.0
    assert latency.bytes_to_mb(1024 * 1024) == 1.0
    assert latency.bytes_to_mb(5 * 1024 * 1024) == 5.0
    with pytest.raises(ValueError):
        latency.bytes_to_mb(-1)

    raw = latency.RawStorageBytes(
        database_bytes=11_000_000,
        postings_table_bytes=8_000_000,
        fts_index_bytes=500_000,
        skills_index_bytes=200_000,
        embeddings_table_and_pkey_bytes=900_000,
        hnsw_index_bytes=1_024_000,
    )
    metrics = latency.compute_storage_metrics(raw, posting_count=1000, embedded_count=1000)
    assert metrics.bytes_per_posting == 11_000.0
    assert metrics.kb_per_posting == pytest.approx(11_000.0 / 1024.0, abs=1e-3)
    assert metrics.fts_and_skills_gin_bytes == 700_000
    assert metrics.hnsw_bytes_per_posting == 1024.0
    assert metrics.hnsw_index_mb == round(1_024_000 / (1024 * 1024), 2)
    assert metrics.database_mb == round(11_000_000 / (1024 * 1024), 2)

    ext_10k = latency.extrapolate_scale(metrics, measured_postings=10_000)
    assert [t.target_postings for t in ext_10k.targets] == [100_000, 1_000_000]
    assert ext_10k.targets[0].estimated_database_bytes == 1_100_000_000
    assert ext_10k.targets[0].estimated_hnsw_index_bytes == 102_400_000

    ext_100k = latency.extrapolate_scale(metrics, measured_postings=100_000)
    assert [t.target_postings for t in ext_100k.targets] == [1_000_000]


def test_clustered_random_unit_vectors_are_unit_length_and_clustered() -> None:
    centers = load_synthetic.generate_cluster_centers(num_clusters=4, dims=384, seed=42)
    assert centers.shape == (4, 384)
    cluster_ids = np.array([0] * 10 + [1] * 10, dtype=np.int64)
    vecs = load_synthetic.generate_clustered_unit_vectors(
        20, centers=centers, cluster_ids=cluster_ids, sigma=0.2, seed=99
    )
    assert vecs.shape == (20, 384)
    norms = np.linalg.norm(vecs, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-5)

    same_cluster_cos = float(np.dot(vecs[0], vecs[1]))
    diff_cluster_cos = float(np.dot(vecs[0], vecs[10]))
    assert same_cluster_cos > 0.85
    assert same_cluster_cos > diff_cluster_cos + 0.5

    encoder = DeterministicFakeEncoder(load_limits().embedding)
    seeded_centers, basis = load_synthetic.build_cluster_centers(num_clusters=24, dims=384, seed=42, encoder=encoder)
    assert basis == "encoder_track_seeds"
    assert seeded_centers.shape == (24, 384)
    assert np.allclose(np.linalg.norm(seeded_centers, axis=1), 1.0, atol=1e-5)


def test_load_synthetic_refuses_database_with_real_postings(
    db_pool: ConnectionPool[Connection[TupleRow]],
) -> None:
    with db_pool.connection() as conn, conn.transaction():
        sid = ensure_source(conn, BoardConfig(kind="greenhouse", slug="realco", name="RealCo", enabled=True))
        conn.execute(
            """
            INSERT INTO postings (
                source_id, external_id, url, title, company, company_norm, description, content_hash
            )
            VALUES (%s, 'real-1', 'https://example.invalid/1', 'Engineer', 'RealCo', 'realco', 'Real job.', %s)
            """,
            (sid, b"\x01" * 32),
        )

    with db_pool.connection() as conn, pytest.raises(load_synthetic.UnsafeTargetDatabaseError):
        load_synthetic.load_synthetic_corpus(conn, target_n=20)


def test_load_synthetic_mixes_real_snapshot_postings_and_made_up_up_to_n(
    db_pool: ConnectionPool[Connection[TupleRow]],
    tmp_path: Path,
) -> None:
    limits = load_limits()
    emb_cfg = limits.embedding
    now = datetime(2026, 12, 16, 0, 0, 0, tzinfo=UTC)
    vec = [1.0 / math.sqrt(emb_cfg.dims)] * emb_cfg.dims
    board_slug = "example-board"
    real_postings = [
        SnapshotPosting(
            posting_id=100 + idx,
            source_kind="greenhouse",
            board_token=board_slug,
            source_display_name="Example Board",
            external_id=f"real-{idx}",
            url=f"https://example.invalid/real/{idx}",
            title=f"Backend Engineer {idx}",
            company="Examplecorp",
            company_norm="examplecorp",
            location_raw="Bengaluru, India",
            description="Real posting text from fixture snapshot for benchmark mix test.",
            first_seen_at=now,
            last_seen_at=now,
            content_hash=bytes([idx + 1]) * 32,
            skills=["python", "sql"],
            model_id=emb_cfg.model_id,
            embedding_content_hash=bytes([idx + 10]) * 32,
            embedding=vec,
        )
        for idx in range(5)
    ]
    parquet_path = tmp_path / "corpus.parquet"
    manifest_path = tmp_path / "manifest.json"
    write_snapshot_files(
        real_postings,
        embedding_models=[
            EmbeddingModelInfo(
                id=emb_cfg.model_id,
                name=emb_cfg.name,
                dims=emb_cfg.dims,
                file_sha256=emb_cfg.files.model.sha256,
                doc_template=emb_cfg.doc_template,
            )
        ],
        parquet_path=parquet_path,
        manifest_path=manifest_path,
        is_synthetic=False,
    )

    discovered, source_kind = load_synthetic.discover_real_postings(
        limit=12,
        model_id=emb_cfg.model_id,
        snapshot_parquet=parquet_path,
        snapshot_manifest=manifest_path,
    )
    assert source_kind == "snapshot"
    assert len(discovered) == 5

    with db_pool.connection() as conn:
        summary = load_synthetic.load_synthetic_corpus(
            conn,
            target_n=12,
            real_postings=discovered,
            real_source=source_kind,
            batch_size=4,
        )
        assert summary.total_postings == 12
        assert summary.real_postings == 5
        assert summary.synthetic_postings == 7
        assert summary.real_vectors == 5
        assert summary.synthetic_vectors == 7
        assert summary.vector_method == "mixed_real_and_clustered_random_unit"
        counts = latency.collect_corpus_counts(conn, model_id=emb_cfg.model_id)
        assert counts.total_postings == 12
        assert counts.real_postings == 5
        assert counts.synthetic_postings == 7
        assert counts.embedded_postings == 12


def test_latency_end_to_end_separates_measured_and_extrapolated_fields(
    migrated_db_url: str,
    tmp_path: Path,
) -> None:
    encoder = DeterministicFakeEncoder(load_limits().embedding)
    rc = latency.main(
        [
            "--database-url",
            migrated_db_url,
            "--n",
            "150",
            "--repeats",
            "1",
            "--no-real",
            "--out-dir",
            str(tmp_path),
        ],
        encoder=encoder,
    )
    assert rc == 0

    [json_path] = list(tmp_path.glob("latency-*.json"))
    [md_path] = list(tmp_path.glob("latency-*.md"))
    raw_text = json_path.read_text(encoding="utf-8")
    payload = json.loads(raw_text)

    assert payload["benchmark"] == "scale_latency"
    assert "made-up data (SYNTHETIC)" in payload["data_origin"]
    assert payload["corpus"]["total_postings"] == 150
    assert payload["corpus"]["real_postings"] == 0
    assert payload["corpus"]["synthetic_postings"] == 150
    assert payload["corpus"]["vector_method"] == "clustered_random_unit_vectors"
    assert payload["corpus"]["cluster_basis"] == "encoder_track_seeds"
    assert "clustered random unit vectors" in payload["corpus"]["vector_description"]
    assert payload["corpus"]["query_encoder"] == "DeterministicFakeEncoder"

    # Measured and extrapolated must be separate top-level fields with no cross-contamination.
    assert set(payload.keys()) >= {"measured", "extrapolated"}
    measured = payload["measured"]
    extrapolated = payload["extrapolated"]
    assert measured["posting_count"] == 150
    assert "estimated_database_mb" not in json.dumps(measured)
    assert "target_postings" not in json.dumps(measured)
    assert "p50_ms" not in json.dumps(extrapolated)
    assert "hnsw_recall_at_100" not in json.dumps(extrapolated)

    assert measured["first_stage_unfiltered"]["count"] == len(BENCH_QUERIES)
    assert measured["first_stage_unfiltered"]["p95_ms"] >= measured["first_stage_unfiltered"]["p50_ms"] >= 0.0
    assert measured["storage"]["database_bytes"] > 0
    assert measured["storage"]["hnsw_index_bytes"] > 0
    assert 0.0 <= measured["hnsw_recall_at_100"]["unfiltered_mean"] <= 1.0
    assert 0.0 <= measured["hnsw_recall_at_100"]["filtered_quarter_mean"] <= 1.0
    assert [t["target_postings"] for t in extrapolated["targets"]] == [100_000, 1_000_000]

    md_text = md_path.read_text(encoding="utf-8")
    assert "## Measured" in md_text
    assert "## Extrapolated (not measured)" in md_text
    assert "clustered random unit vectors" in md_text

    hostname = platform.node().split(".")[0]
    if len(hostname) > 3:
        assert hostname not in raw_text
        assert hostname not in md_text

    # Confirm the temporary jm_bench_* database was dropped on exit.
    with psycopg.connect(migrated_db_url) as conn:
        leftover = conn.execute("SELECT datname FROM pg_database WHERE datname LIKE 'jm_bench_%'").fetchall()
        assert leftover == []


def test_load_synthetic_caps_real_db_postings_at_target_n_and_latency_runs_on_preloaded_db(
    db_pool: ConnectionPool[Connection[TupleRow]],
    migrated_db_url: str,
    tmp_path: Path,
) -> None:
    limits = load_limits()
    emb_cfg = limits.embedding
    unit_vec = "[" + ",".join(f"{1.0 / math.sqrt(emb_cfg.dims):.6f}" for _ in range(emb_cfg.dims)) + "]"

    with db_pool.connection() as src_conn, src_conn.transaction():
        src_conn.execute(
            """
            INSERT INTO embedding_models (id, name, dims, file_sha256, doc_template)
            VALUES (%s, %s, %s, %s, %s)
            ON CONFLICT (id) DO NOTHING
            """,
            (emb_cfg.model_id, emb_cfg.name, emb_cfg.dims, emb_cfg.files.model.sha256, emb_cfg.doc_template),
        )
        sid = ensure_source(src_conn, BoardConfig(kind="lever", slug="real-lever", name="Real Lever", enabled=True))
        for idx in range(5):
            row = src_conn.execute(
                """
                INSERT INTO postings (
                    source_id, external_id, url, title, company, company_norm,
                    description, content_hash, remote_type, skills
                )
                VALUES (%s, %s, %s, %s, 'RealCo', 'realco', 'Python SQL backend role.', %s, 'remote', %s)
                RETURNING id
                """,
                (
                    sid,
                    f"lever-{idx}",
                    f"https://example.invalid/lever/{idx}",
                    f"Python Engineer {idx}",
                    bytes([idx + 1]) * 32,
                    ["python", "sql"],
                ),
            ).fetchone()
            assert row is not None
            pid = int(row[0])
            src_conn.execute(
                """
                INSERT INTO posting_embeddings (posting_id, model_id, content_hash, embedding)
                VALUES (%s, %s, %s, %s::halfvec)
                """,
                (pid, emb_cfg.model_id, bytes([idx + 1]) * 32, unit_vec),
            )

    discovered, source_kind = load_synthetic.discover_real_postings(
        limit=3,
        model_id=emb_cfg.model_id,
        source_database_url=migrated_db_url,
    )
    assert source_kind == "database"
    assert len(discovered) == 3

    with load_synthetic.temporary_bench_database(migrated_db_url) as bench_db:
        with bench_db.pool.connection() as target_conn:
            summary = load_synthetic.load_synthetic_corpus(
                target_conn,
                target_n=3,
                real_postings=discovered,
                real_source=source_kind,
            )
            assert summary.total_postings == 3
            assert summary.real_postings == 3
            assert summary.synthetic_postings == 0
            assert summary.real_vectors == 3
            assert summary.vector_method == "real_embeddings"

        # Verify standalone latency.main without --n against the pre-loaded throwaway DB.
        rc = latency.main(
            [
                "--database-url",
                bench_db.database_url,
                "--repeats",
                "1",
                "--out-dir",
                str(tmp_path),
            ],
            encoder=DeterministicFakeEncoder(emb_cfg),
        )
        assert rc == 0
        [json_path] = list(tmp_path.glob("latency-*.json"))
        payload = json.loads(json_path.read_text(encoding="utf-8"))
        assert payload["corpus"]["real_postings"] == 3
        assert payload["corpus"]["synthetic_postings"] == 0
        assert payload["data_origin"] == "real data"
