"""Tests for eval/snapshot.py, `jobmatch eval snapshot`, and tests/fixtures/eval_smoke/."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest
from psycopg import Connection
from psycopg.rows import TupleRow
from psycopg_pool import ConnectionPool
from typer.testing import CliRunner

from eval.snapshot import (
    DEFAULT_SNAPSHOT_MANIFEST_PATH,
    DEFAULT_SNAPSHOT_PARQUET_PATH,
    SnapshotIntegrityError,
    export_snapshot,
    load_snapshot,
    temporary_eval_database,
)
from jobmatch.cli import app
from jobmatch.config import PROJECT_ROOT, load_fx, load_limits
from jobmatch.embed.handler import format_halfvec_literal
from jobmatch.ingest.seed import DeterministicFakeEncoder, seed_dev_database
from tests.fixtures.eval_smoke.generate import SMOKE_DIR, generate_smoke_corpus

runner = CliRunner()


def test_snapshot_cli_exports_parquet_and_manifest_and_detects_tampering(
    db_pool: ConnectionPool[Connection[TupleRow]],
    migrated_db_url: str,
    tmp_path: Path,
) -> None:
    assert DEFAULT_SNAPSHOT_PARQUET_PATH.is_relative_to(PROJECT_ROOT / "eval" / "private")
    assert not DEFAULT_SNAPSHOT_MANIFEST_PATH.is_relative_to(PROJECT_ROOT / "eval" / "private")

    limits = load_limits()
    seed_res = seed_dev_database(
        db_pool,
        n=20,
        encoder=DeterministicFakeEncoder(limits.embedding),
        fx=load_fx(),
    )
    assert not seed_res.skipped

    parquet_path = tmp_path / "eval" / "private" / "corpus.parquet"
    manifest_path = tmp_path / "eval" / "snapshot_manifest.json"
    result = runner.invoke(
        app,
        [
            "eval",
            "snapshot",
            "--out",
            str(parquet_path),
            "--manifest",
            str(manifest_path),
            "--database-url",
            migrated_db_url,
        ],
    )
    assert result.exit_code == 0, result.output
    assert parquet_path.is_file()
    assert manifest_path.is_file()

    loaded = load_snapshot(parquet_path=parquet_path, manifest_path=manifest_path)
    assert loaded.manifest.posting_count == 20
    assert loaded.manifest.embedded_count == 20
    assert loaded.manifest.model_ids == [limits.embedding.model_id]
    assert len(loaded.postings) == 20
    assert all(p.embedding is not None and len(p.embedding) == limits.embedding.dims for p in loaded.postings)

    manifest_text = manifest_path.read_text(encoding="utf-8")
    assert "Examplecorp" not in manifest_text
    assert "SYNTHETIC made-up posting" not in manifest_text

    # Corrupting one byte of the Parquet file must fail SHA-256 verification.
    raw = bytearray(parquet_path.read_bytes())
    raw[-1] ^= 0xFF
    parquet_path.write_bytes(bytes(raw))
    with pytest.raises(SnapshotIntegrityError, match="SHA-256 mismatch"):
        load_snapshot(parquet_path=parquet_path, manifest_path=manifest_path)


def test_snapshot_exports_only_active_canonical_postings_and_roundtrips_into_db(
    db_pool: ConnectionPool[Connection[TupleRow]],
    migrated_db_url: str,
    tmp_path: Path,
) -> None:
    emb_cfg = load_limits().embedding
    encoder = DeterministicFakeEncoder(emb_cfg)

    with db_pool.connection() as db_conn, db_conn.transaction():
        db_conn.execute(
            """
            INSERT INTO embedding_models (id, name, dims, file_sha256, doc_template)
            VALUES (%s, %s, %s, %s, %s)
            ON CONFLICT (id) DO NOTHING
            """,
            (emb_cfg.model_id, emb_cfg.name, emb_cfg.dims, emb_cfg.files.model.sha256, emb_cfg.doc_template),
        )
        src_row = db_conn.execute(
            "INSERT INTO sources (kind, board_token, display_name) "
            "VALUES ('greenhouse', 'snap-test', 'Snap Test') RETURNING id"
        ).fetchone()
        assert src_row is not None
        source_id = int(src_row[0])

        def _insert(
            ext_id: str,
            *,
            status: str = "active",
            canonical_id: int | None = None,
            with_embedding: bool = True,
        ) -> int:
            digest = hashlib.sha256(ext_id.encode()).digest()
            row = db_conn.execute(
                """
                INSERT INTO postings (
                    source_id, external_id, url, title, company, company_norm,
                    location_raw, description, content_hash, status, canonical_id,
                    title_norm, role_family, seniority, min_years, remote_type,
                    countries, cities, eligible_countries, salary_min_inr, salary_max_inr, skills
                )
                VALUES (
                    %s, %s, %s, %s, %s, %s,
                    %s, %s, %s, %s, %s,
                    %s, %s, %s, %s, %s,
                    %s, %s, %s, %s, %s, %s
                )
                RETURNING id
                """,
                (
                    source_id,
                    ext_id,
                    f"https://example.invalid/{ext_id}",
                    f"Title {ext_id}",
                    "Examplecorp",
                    "examplecorp",
                    "Bengaluru, India",
                    f"SYNTHETIC posting {ext_id} with Python and SQL.",
                    digest,
                    status,
                    canonical_id,
                    f"title {ext_id}",
                    "backend",
                    "entry",
                    1,
                    "hybrid",
                    ["IN"],
                    ["Bengaluru"],
                    ["IN"],
                    1_000_000,
                    1_500_000,
                    ["python", "sql"],
                ),
            ).fetchone()
            assert row is not None
            pid = int(row[0])
            if with_embedding:
                vec = encoder.encode_document(f"Title {ext_id}")
                db_conn.execute(
                    """
                    INSERT INTO posting_embeddings (posting_id, model_id, content_hash, embedding)
                    VALUES (%s, %s, %s, %s::halfvec)
                    """,
                    (pid, emb_cfg.model_id, digest, format_halfvec_literal(vec)),
                )
            return pid

        active_canon_1 = _insert("canon-1", status="active", canonical_id=None, with_embedding=True)
        _insert("expired-1", status="expired", canonical_id=None, with_embedding=True)
        _insert("dup-1", status="active", canonical_id=active_canon_1, with_embedding=True)
        active_canon_2 = _insert("canon-2-no-emb", status="active", canonical_id=None, with_embedding=False)

        parquet_path = tmp_path / "private" / "snap.parquet"
        manifest_path = tmp_path / "manifest.json"
        manifest = export_snapshot(db_conn, parquet_path=parquet_path, manifest_path=manifest_path)

    assert manifest.posting_ids == [active_canon_1, active_canon_2]
    assert manifest.posting_count == 2
    assert manifest.embedded_count == 1

    loaded = load_snapshot(parquet_path=parquet_path, manifest_path=manifest_path)
    assert [p.posting_id for p in loaded.postings] == [active_canon_1, active_canon_2]
    assert loaded.postings[0].skills == ["python", "sql"]
    assert loaded.postings[0].countries == ["IN"]
    assert loaded.postings[0].embedding is not None
    assert loaded.postings[1].embedding is None

    # Verify loading the snapshot into an isolated temporary DB restores exact IDs and lexeme_df.
    with temporary_eval_database(migrated_db_url, loaded) as eval_db, eval_db.pool.connection() as eval_conn:
        restored_ids = [int(r[0]) for r in eval_conn.execute("SELECT id FROM postings ORDER BY id ASC").fetchall()]
        assert restored_ids == [active_canon_1, active_canon_2]
        df_count = eval_conn.execute("SELECT count(*) FROM lexeme_df").fetchone()
        assert df_count is not None and int(df_count[0]) > 0


def test_smoke_corpus_generator_is_reproducible_and_synthetic(tmp_path: Path) -> None:
    generated = generate_smoke_corpus(out_dir=tmp_path)
    for name in ("postings.jsonl", "queries.yaml", "qrels.csv"):
        committed_path = SMOKE_DIR / name
        assert committed_path.is_file(), f"Missing committed smoke fixture: {committed_path}"
        assert generated[name.split(".")[0]].read_bytes() == committed_path.read_bytes(), (
            f"tests/fixtures/eval_smoke/{name} is not identical to generator output"
        )

    postings_lines = (SMOKE_DIR / "postings.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(postings_lines) == 200
    assert all("SYNTHETIC" in line for line in postings_lines)

    for file_path in (
        SMOKE_DIR / "README.md",
        SMOKE_DIR / "generate.py",
        SMOKE_DIR / "postings.jsonl",
        SMOKE_DIR / "queries.yaml",
        SMOKE_DIR / "qrels.csv",
    ):
        assert "SYNTHETIC" in file_path.read_text(encoding="utf-8"), f"{file_path} must mention SYNTHETIC"

    readme_text = (SMOKE_DIR / "README.md").read_text(encoding="utf-8").lower()
    assert "constructed" in readme_text or "construction" in readme_text
