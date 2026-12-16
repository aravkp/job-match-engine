"""Tests for `jobmatch ingest`, `jobmatch boards check`, `jobmatch dev seed`, and post-ingest maintenance."""

from __future__ import annotations

import json
import shutil
from datetime import UTC, datetime, timedelta
from pathlib import Path

import httpx
import psycopg
import pytest
import respx
from psycopg import Connection
from psycopg.rows import TupleRow
from psycopg_pool import ConnectionPool
from typer.testing import CliRunner

from jobmatch.cli import app
from jobmatch.config import load_limits
from jobmatch.embed.handler import embed_posting, make_embed_handler
from jobmatch.ingest.adapters.ashby import ASHBY_TIMEOUT_SECONDS
from jobmatch.ingest.adapters.base import BoardConfig
from jobmatch.ingest.maintenance import (
    database_has_synthetic_data,
    delete_expired_posting_embeddings,
    refresh_lexeme_df,
)
from jobmatch.ingest.normalize import normalize_posting
from jobmatch.ingest.runs import ensure_source
from jobmatch.ingest.seed import DeterministicFakeEncoder, seed_dev_database
from jobmatch.ingest.upsert import upsert_posting
from jobmatch.models.posting import RawPosting
from jobmatch.queue.jobs import enqueue_job
from jobmatch.queue.schedule import trigger_ingest
from jobmatch.worker import Worker, create_default_handler_registry

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SMOKE_FIXTURES_DIR = PROJECT_ROOT / "tests" / "fixtures" / "ingest_smoke"

runner = CliRunner()


def test_cli_ingest_fixtures_end_to_end_and_second_run_is_idempotent(
    migrated_db_url: str,
    db_pool: ConnectionPool[Connection[TupleRow]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    del db_pool  # ensures clean DB truncation after test
    monkeypatch.setenv("DATABASE_URL", migrated_db_url)

    first = runner.invoke(app, ["ingest", "--fixtures", str(SMOKE_FIXTURES_DIR)])
    assert first.exit_code == 0, first.output
    assert "board=greenhouse:examplecorp status=success fetched=2 inserted=2 changed=0 expired=0" in first.output
    assert "board=ashby:acmelabs status=success fetched=1 inserted=1 changed=0 expired=0" in first.output
    assert "board=lever:synthco status=success fetched=1 inserted=1 changed=0 expired=0" in first.output
    assert "summary: status=completed boards=3 ok=3 partial=0 failed=0 inserted=4 changed=0 expired=0" in first.output
    assert "queued=9" in first.output  # 4 * (extract + embed) + 1 dedup job

    with psycopg.connect(migrated_db_url) as conn:
        postings_count = conn.execute("SELECT count(*) FROM postings").fetchone()
        runs_count = conn.execute("SELECT count(*) FROM source_runs WHERE status = 'success'").fetchone()
        jobs_counts = conn.execute("SELECT kind, count(*) FROM jobs GROUP BY kind ORDER BY kind").fetchall()
        lexeme_count = conn.execute("SELECT count(*) FROM lexeme_df").fetchone()
        assert postings_count == (4,)
        assert runs_count == (3,)
        assert jobs_counts == [("dedup", 1), ("embed", 4), ("extract", 4)]
        assert lexeme_count is not None and lexeme_count[0] > 0

        # Ensure a second identical run inserts, changes, and queues nothing.
        max_job_id_before = conn.execute("SELECT max(id) FROM jobs").fetchone()

    second = runner.invoke(app, ["ingest", "--fixtures", str(SMOKE_FIXTURES_DIR)])
    assert second.exit_code == 0, second.output
    assert "inserted=0 changed=0 expired=0" in second.output
    assert "queued=0" in second.output
    assert "summary: status=completed boards=3 ok=3 partial=0 failed=0 inserted=0 changed=0 expired=0 queued=0" in (
        second.output
    )

    with psycopg.connect(migrated_db_url) as conn:
        max_job_id_after = conn.execute("SELECT max(id) FROM jobs").fetchone()
        assert max_job_id_after == max_job_id_before


def test_cli_ingest_failing_and_short_fixture_boards_expire_nothing_and_appear_in_report(
    migrated_db_url: str,
    db_pool: ConnectionPool[Connection[TupleRow]],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    del db_pool
    monkeypatch.setenv("DATABASE_URL", migrated_db_url)

    # Run 1: healthy baseline with 4 postings on greenhouse:halfco and 2 on greenhouse:failco + 1 on ashby:acmelabs.
    run1_dir = tmp_path / "run1"
    run1_dir.mkdir()
    (run1_dir / "greenhouse").mkdir()
    (run1_dir / "ashby").mkdir()
    (run1_dir / "boards.yaml").write_text(
        """
greenhouse:
  - {token: halfco, name: Halfco, hires_in_india: true}
  - {token: failco, name: Failco, hires_in_india: false}
ashby:
  - {token: acmelabs, name: Acme Labs, hires_in_india: true}
""",
        encoding="utf-8",
    )
    shutil.copy2(SMOKE_FIXTURES_DIR / "ashby" / "acmelabs.json", run1_dir / "ashby" / "acmelabs.json")

    def _gh_jobs(token: str, count: int) -> dict[str, object]:
        return {
            "jobs": [
                {
                    "id": 8000 + i,
                    "title": f"SYNTHETIC Role {i}",
                    "location": {"name": "Bengaluru, India"},
                    "absolute_url": f"https://job-boards.greenhouse.io/{token}/jobs/{8000 + i}",
                    "content": f"<p>SYNTHETIC job {i} for {token} using Python.</p>",
                }
                for i in range(count)
            ]
        }

    (run1_dir / "greenhouse" / "halfco.json").write_text(json.dumps(_gh_jobs("halfco", 5)), encoding="utf-8")
    (run1_dir / "greenhouse" / "failco.json").write_text(json.dumps(_gh_jobs("failco", 2)), encoding="utf-8")

    r1 = runner.invoke(app, ["ingest", "--fixtures", str(run1_dir)])
    assert r1.exit_code == 0, r1.output

    # Run 2: failco fails (HTTP 503); halfco drops to 2 of 5 postings (< 50% threshold); acmelabs succeeds.
    run2_dir = tmp_path / "run2"
    shutil.copytree(run1_dir, run2_dir)
    (run2_dir / "greenhouse" / "halfco.json").write_text(json.dumps(_gh_jobs("halfco", 2)), encoding="utf-8")
    (run2_dir / "greenhouse" / "failco.http.json").write_text(
        json.dumps({"status_code": 503, "json": {"error": "SYNTHETIC upstream unavailable"}}),
        encoding="utf-8",
    )

    r2 = runner.invoke(app, ["ingest", "--fixtures", str(run2_dir)])
    assert r2.exit_code == 0, r2.output
    assert "board=greenhouse:halfco status=success fetched=2 inserted=0 changed=0 expired=0 expiry_skipped=True" in (
        r2.output
    )
    assert "board=greenhouse:failco status=failed fetched=0 inserted=0 changed=0 expired=0 expiry_skipped=True" in (
        r2.output
    )
    assert "board=ashby:acmelabs status=success fetched=1 inserted=0 changed=0 expired=0 expiry_skipped=False" in (
        r2.output
    )
    assert "summary: status=completed boards=3 ok=2 partial=0 failed=1 inserted=0 changed=0 expired=0" in r2.output

    with psycopg.connect(migrated_db_url) as conn:
        active_counts = conn.execute(
            """
            SELECT s.board_token, count(*)
            FROM postings p
            JOIN sources s ON s.id = p.source_id
            WHERE p.status = 'active'
            GROUP BY s.board_token
            ORDER BY s.board_token
            """
        ).fetchall()
        assert active_counts == [("acmelabs", 1), ("failco", 2), ("halfco", 5)]


def test_cli_boards_check_with_respx_dead_live_and_large_ashby(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    boards_file = tmp_path / "boards.yaml"
    boards_file.write_text(
        """
greenhouse:
  - {token: deadco, name: Dead Co, hires_in_india: false}
  - {token: liveco, name: Live Co, hires_in_india: true}
ashby:
  - {token: bigashby, name: Big Ashby Co, hires_in_india: true}
""",
        encoding="utf-8",
    )

    # Speed up per-host pacing in CLI invocation while preserving Ashby timeout verification.
    limits = load_limits()
    fast_limits = limits.model_copy(
        update={"ingest": limits.ingest.model_copy(update={"seconds_between_requests": 0.0})}
    )
    monkeypatch.setattr(
        "jobmatch.cli.load_config",
        lambda: type("Cfg", (), {"settings": limits_cfg_settings(), "limits": fast_limits})(),
    )

    # Build an > 10 MB Ashby payload (docs/SOURCES.md notes large Ashby boards can exceed 10 MB).
    big_desc = "<p>SYNTHETIC " + ("distributed retrieval systems " * 400) + "</p>"
    big_ashby_payload = {
        "apiVersion": "1",
        "jobs": [
            {
                "id": f"big-{i}",
                "title": f"SYNTHETIC Engineer {i}",
                "isListed": True,
                "workplaceType": "Remote",
                "jobUrl": f"https://jobs.ashbyhq.com/bigashby/big-{i}",
                "descriptionHtml": big_desc,
            }
            for i in range(950)
        ],
    }
    big_bytes = json.dumps(big_ashby_payload).encode("utf-8")
    assert len(big_bytes) > 10_000_000

    live_gh_payload = json.loads((SMOKE_FIXTURES_DIR / "greenhouse" / "examplecorp.json").read_text(encoding="utf-8"))
    observed_ashby_timeouts: list[object] = []

    def _ashby_callback(request: httpx.Request) -> httpx.Response:
        observed_ashby_timeouts.append(request.extensions.get("timeout"))
        return httpx.Response(200, content=big_bytes, headers={"content-type": "application/json"})

    with respx.mock(assert_all_called=True) as mock_router:
        mock_router.get("https://boards-api.greenhouse.io/v1/boards/deadco/jobs?content=true").mock(
            return_value=httpx.Response(404, json={"error": "not found"})
        )
        mock_router.get("https://boards-api.greenhouse.io/v1/boards/liveco/jobs?content=true").mock(
            return_value=httpx.Response(200, json=live_gh_payload)
        )
        mock_router.get("https://api.ashbyhq.com/posting-api/job-board/bigashby?includeCompensation=true").mock(
            side_effect=_ashby_callback
        )

        res = runner.invoke(app, ["boards", "check", "--boards", str(boards_file)])

    assert res.exit_code == 1
    assert "DEAD greenhouse:deadco (Dead Co): status=404" in res.output
    assert "OK greenhouse:liveco (Live Co): 2 postings" in res.output
    assert "OK ashby:bigashby (Big Ashby Co): 950 postings" in res.output
    assert "summary: live=2 dead=1 error=0 disabled=0 total_postings=952" in res.output
    assert len(observed_ashby_timeouts) == 1
    timeout_ext = observed_ashby_timeouts[0]
    assert isinstance(timeout_ext, dict)
    assert timeout_ext.get("read") == ASHBY_TIMEOUT_SECONDS


def limits_cfg_settings() -> object:
    from jobmatch.config import Settings

    return Settings(database_url=None, log_level="WARNING")


def test_ingest_refreshes_lexeme_df_and_deletes_expired_embeddings_over_14_days(
    db_pool: ConnectionPool[Connection[TupleRow]],
) -> None:
    now = datetime(2026, 12, 16, 12, 0, 0, tzinfo=UTC)
    encoder = DeterministicFakeEncoder()

    with db_pool.connection() as conn, conn.transaction():
        source_id = ensure_source(conn, BoardConfig(kind="greenhouse", slug="examplecorp", name="Examplecorp"))
        old_expired = normalize_posting(
            RawPosting(
                external_id="exp-old",
                url="https://example.invalid/jobs/exp-old",
                title="SYNTHETIC Legacy Mainframe Developer",
                company="Examplecorp",
                description="SYNTHETIC obsoletecobolterm mainframe migration.",
                source_kind="greenhouse",
            )
        )
        recent_expired = normalize_posting(
            RawPosting(
                external_id="exp-recent",
                url="https://example.invalid/jobs/exp-recent",
                title="SYNTHETIC Recent Expired Engineer",
                company="Examplecorp",
                description="SYNTHETIC recentlyexpiredterm service.",
                source_kind="greenhouse",
            )
        )
        active_post = normalize_posting(
            RawPosting(
                external_id="active-1",
                url="https://example.invalid/jobs/active-1",
                title="SYNTHETIC Active Search Engineer",
                company="Examplecorp",
                description="SYNTHETIC hybridsearchterm python postgres.",
                source_kind="greenhouse",
            )
        )

        old_id = upsert_posting(conn, source_id, old_expired).posting_id
        recent_id = upsert_posting(conn, source_id, recent_expired).posting_id
        active_id = upsert_posting(conn, source_id, active_post).posting_id

        for pid in (old_id, recent_id, active_id):
            embed_posting(conn, posting_id=pid, encoder=encoder)

        conn.execute(
            "UPDATE postings SET status = 'expired', last_seen_at = %s WHERE id = %s",
            (now - timedelta(days=15), old_id),
        )
        conn.execute(
            "UPDATE postings SET status = 'expired', last_seen_at = %s WHERE id = %s",
            (now - timedelta(days=5), recent_id),
        )
        conn.execute("INSERT INTO lexeme_df (lexeme, ndoc) VALUES ('stale_lexeme_should_vanish', 99)")

    boards = [BoardConfig(kind="greenhouse", slug="examplecorp", name="Examplecorp")]
    gh_payload = {
        "jobs": [
            {
                "id": "active-1",
                "title": "SYNTHETIC Active Search Engineer",
                "location": {"name": "Bengaluru, India"},
                "absolute_url": "https://example.invalid/jobs/active-1",
                "content": "<p>SYNTHETIC hybridsearchterm python postgres.</p>",
            }
        ]
    }
    with respx.mock(assert_all_called=True) as mock_router:
        mock_router.get("https://boards-api.greenhouse.io/v1/boards/examplecorp/jobs?content=true").mock(
            return_value=httpx.Response(200, json=gh_payload)
        )
        from jobmatch.ingest.http import PoliteHttpClient

        with PoliteHttpClient(sleep=lambda _: None) as client:
            result = trigger_ingest(db_pool, boards=boards, client=client, clock=lambda: now)

    assert result.expired_embeddings_deleted == 1
    assert result.lexeme_df_count > 0

    with db_pool.connection() as conn:
        emb_ids = [row[0] for row in conn.execute("SELECT posting_id FROM posting_embeddings ORDER BY posting_id")]
        assert emb_ids == sorted([recent_id, active_id])

        lexemes = {row[0]: row[1] for row in conn.execute("SELECT lexeme, ndoc FROM lexeme_df")}
        assert "stale_lexeme_should_vanish" not in lexemes
        assert "obsoletecobolterm" not in lexemes
        assert "recentlyexpiredterm" not in lexemes
        assert lexemes.get("hybridsearchterm") == 1


def test_maintenance_helpers_directly_handle_duplicates_and_threshold(db_conn: Connection[TupleRow]) -> None:
    now = datetime(2026, 12, 16, 12, 0, 0, tzinfo=UTC)
    source_id = ensure_source(db_conn, BoardConfig(kind="greenhouse", slug="examplecorp", name="Examplecorp"))
    p_canon = normalize_posting(
        RawPosting(
            external_id="m-1",
            url="https://example.invalid/m-1",
            title="SYNTHETIC Canon Role",
            company="Examplecorp",
            description="SYNTHETIC uniquelexemecanon.",
        )
    )
    p_dup = normalize_posting(
        RawPosting(
            external_id="m-2",
            url="https://example.invalid/m-2",
            title="SYNTHETIC Dup Role",
            company="Examplecorp",
            description="SYNTHETIC uniquelexemedup.",
        )
    )
    canon_id = upsert_posting(db_conn, source_id, p_canon).posting_id
    dup_id = upsert_posting(db_conn, source_id, p_dup).posting_id
    db_conn.execute("UPDATE postings SET canonical_id = %s WHERE id = %s", (canon_id, dup_id))

    count = refresh_lexeme_df(db_conn)
    assert count > 0
    lexemes = {row[0] for row in db_conn.execute("SELECT lexeme FROM lexeme_df")}
    assert "uniquelexemecanon" in lexemes
    assert "uniquelexemedup" not in lexemes
    assert delete_expired_posting_embeddings(db_conn, older_than_days=14, now=now) == 0


def test_cli_dev_seed_if_empty_populates_once_and_skips_second_run(
    migrated_db_url: str,
    db_pool: ConnectionPool[Connection[TupleRow]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    del db_pool
    monkeypatch.setenv("DATABASE_URL", migrated_db_url)

    first = runner.invoke(app, ["dev", "seed", "--n", "60", "--if-empty"])
    assert first.exit_code == 0, first.output
    assert "Seeded made-up data: inserted=60" in first.output
    assert "extracted=60" in first.output
    assert "embedded=60" in first.output

    with psycopg.connect(migrated_db_url) as conn:
        assert database_has_synthetic_data(conn) is True
        postings_count = conn.execute("SELECT count(*) FROM postings").fetchone()
        extractions_count = conn.execute("SELECT count(*) FROM posting_extractions").fetchone()
        embeddings_count = conn.execute("SELECT count(*) FROM posting_embeddings").fetchone()
        lexeme_count = conn.execute("SELECT count(*) FROM lexeme_df").fetchone()
        assert postings_count == (60,)
        assert extractions_count == (60,)
        assert embeddings_count == (60,)
        assert lexeme_count is not None and lexeme_count[0] > 0

        # Verify variety required by spec: C++/C#/.NET, seniorities, India + US-only remote, unknown salaries.
        skills_rows = conn.execute("SELECT skills FROM postings").fetchall()
        flat_skills = {skill for (skills,) in skills_rows for skill in skills}
        assert {"c++", "c#", ".net"}.issubset(flat_skills)

        seniorities = {
            row[0] for row in conn.execute("SELECT DISTINCT seniority FROM postings WHERE seniority IS NOT NULL")
        }
        assert {"intern", "entry", "mid", "senior", "staff_plus", "manager"}.issubset(seniorities)

        us_only_count = conn.execute("SELECT count(*) FROM postings WHERE eligible_countries = ARRAY['US']").fetchone()
        in_count = conn.execute("SELECT count(*) FROM postings WHERE 'IN' = ANY(countries)").fetchone()
        null_salary_count = conn.execute("SELECT count(*) FROM postings WHERE salary_min_inr IS NULL").fetchone()
        known_salary_count = conn.execute("SELECT count(*) FROM postings WHERE salary_min_inr IS NOT NULL").fetchone()
        assert us_only_count is not None and us_only_count[0] > 0
        assert in_count is not None and in_count[0] > 0
        assert null_salary_count is not None and null_salary_count[0] > 0
        assert known_salary_count is not None and known_salary_count[0] > 0

        snapshot_before = conn.execute("SELECT id, xmax FROM postings ORDER BY id").fetchall()

    second = runner.invoke(app, ["dev", "seed", "--n", "60", "--if-empty"])
    assert second.exit_code == 0, second.output
    assert "Skipped dev seed: database already holds 60 postings." in second.output

    with psycopg.connect(migrated_db_url) as conn:
        snapshot_after = conn.execute("SELECT id, xmax FROM postings ORDER BY id").fetchall()
        assert snapshot_after == snapshot_before


def test_dev_seed_default_n_is_500_and_worker_runs_default_extract_handler(
    db_pool: ConnectionPool[Connection[TupleRow]],
) -> None:
    res = seed_dev_database(db_pool, encoder=DeterministicFakeEncoder())
    assert res.skipped is False
    assert res.inserted == 500
    assert res.extracted == 500
    assert res.embedded == 500

    # Also verify Worker's default registry runs `extract` jobs cleanly without NotImplementedError.
    with db_pool.connection() as conn, conn.transaction():
        source_id = ensure_source(conn, BoardConfig(kind="greenhouse", slug="examplecorp", name="Examplecorp"))
        norm = normalize_posting(
            RawPosting(
                external_id="worker-extract-1",
                url="https://example.invalid/jobs/worker-extract-1",
                title="Senior Backend Engineer",
                company="Examplecorp",
                location="Bengaluru, India",
                description="SYNTHETIC Python and PostgreSQL services.",
                source_kind="greenhouse",
            )
        )
        upsert_res = upsert_posting(conn, source_id, norm)
        # Keep only the extract job for this test so embed does not require ONNX model files.
        conn.execute(
            "DELETE FROM jobs WHERE kind <> 'extract' OR dedupe_key NOT LIKE %s",
            (f"posting:{upsert_res.posting_id}:%",),
        )
        enqueue_job(conn, kind="extract", dedupe_key=f"manual:{upsert_res.posting_id}")

    worker = Worker(db_pool, registry=create_default_handler_registry(), kinds=("extract",), worker_id="t11-extract")
    assert worker.run_once() >= 1

    with db_pool.connection() as conn:
        row = conn.execute(
            "SELECT role_family, seniority, countries, cities, skills FROM postings WHERE id = %s",
            (upsert_res.posting_id,),
        ).fetchone()
        assert row == ("backend", "senior", ["IN"], ["Bengaluru"], ["postgresql", "python"])


def test_cli_ingest_followed_by_worker_preserves_source_remote_type_and_pay(
    migrated_db_url: str,
    db_pool: ConnectionPool[Connection[TupleRow]],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("DATABASE_URL", migrated_db_url)

    ingest_res = runner.invoke(app, ["ingest", "--fixtures", str(SMOKE_FIXTURES_DIR)])
    assert ingest_res.exit_code == 0, ingest_res.output

    registry = create_default_handler_registry()
    registry.register("embed", make_embed_handler(encoder=DeterministicFakeEncoder()), replace=True)
    worker = Worker(db_pool, registry=registry, worker_id="t11-e2e-pipeline")
    assert worker.run_once() == 9  # 4 extract + 4 embed + 1 dedup

    with db_pool.connection() as conn:
        rows = conn.execute(
            """
            SELECT s.kind, s.board_token, p.external_id, p.remote_type,
                   p.salary_min_inr, p.salary_max_inr, p.countries, p.cities,
                   p.eligible_countries, p.skills
            FROM postings p
            JOIN sources s ON s.id = p.source_id
            ORDER BY s.kind, p.external_id
            """
        ).fetchall()
        assert rows == [
            (
                "ashby",
                "acmelabs",
                "ashby-smoke-201",
                "hybrid",
                3500000,
                5000000,
                None,
                None,
                None,
                ["onnx", "pgvector"],
            ),
            (
                "greenhouse",
                "examplecorp",
                "920101",
                None,
                None,
                None,
                ["IN"],
                ["Bengaluru"],
                None,
                ["fastapi", "postgresql", "python"],
            ),
            (
                "greenhouse",
                "examplecorp",
                "920102",
                "remote",
                None,
                None,
                ["IN"],
                None,
                ["IN"],
                ["c++", "kubernetes"],
            ),
            (
                "lever",
                "synthco",
                "lever-smoke-301",
                "hybrid",
                None,
                None,
                ["IN"],
                ["Hyderabad"],
                None,
                [".net", "postgresql", "python", "sql"],
            ),
        ]

        # Verify source provenance is stored alongside rules-v1 and embeddings are persisted.
        ext_kinds = conn.execute(
            """
            SELECT s.kind, pe.extractor
            FROM posting_extractions pe
            JOIN postings p ON p.id = pe.posting_id
            JOIN sources s ON s.id = p.source_id
            ORDER BY s.kind, p.external_id, pe.extractor
            """
        ).fetchall()
        assert ext_kinds == [
            ("ashby", "rules-v1"),
            ("ashby", "source"),
            ("greenhouse", "rules-v1"),
            ("greenhouse", "rules-v1"),
            ("lever", "rules-v1"),
            ("lever", "source"),
        ]
        emb_count = conn.execute("SELECT count(*) FROM posting_embeddings").fetchone()
        assert emb_count == (4,)

    # Updating Ashby workplaceType and salary in a later ingest propagates through Worker extract.
    updated_dir = tmp_path / "updated_smoke"
    shutil.copytree(SMOKE_FIXTURES_DIR, updated_dir)
    ashby_path = updated_dir / "ashby" / "acmelabs.json"
    ashby_data = json.loads(ashby_path.read_text(encoding="utf-8"))
    ashby_job = ashby_data["jobs"][0]
    ashby_job["workplaceType"] = "Remote"
    comp_component = ashby_job["compensation"]["compensationTiers"][0]["components"][0]
    comp_component["minValue"] = 4000000
    comp_component["maxValue"] = 6000000
    comp_component["summary"] = "INR 40,00,000 - 60,00,000"
    ashby_path.write_text(json.dumps(ashby_data), encoding="utf-8")

    update_res = runner.invoke(app, ["ingest", "--fixtures", str(updated_dir)])
    assert update_res.exit_code == 0, update_res.output
    assert "board=ashby:acmelabs status=success fetched=1 inserted=0 changed=1" in update_res.output

    assert worker.run_once() == 3  # 1 extract + 1 embed + 1 dedup

    with db_pool.connection() as conn:
        ashby_updated = conn.execute(
            """
            SELECT p.remote_type, p.salary_min_inr, p.salary_max_inr
            FROM postings p
            JOIN sources s ON s.id = p.source_id
            WHERE s.kind = 'ashby' AND p.external_id = 'ashby-smoke-201'
            """
        ).fetchone()
        assert ashby_updated == ("remote", 4000000, 6000000)
