"""Tests for eval/report.py and Makefile targets: eval, eval-smoke, and eval-test."""

from __future__ import annotations

import csv
import json
import os
import shutil
import subprocess
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path

import pytest

from eval.pool import DEFAULT_QRELS_PATH, DEFAULT_QUERIES_PATH
from eval.report import (
    DEFAULT_TEST_RUNS_LOG_PATH,
    append_test_run_log,
    format_ablation_report,
    run_smoke_eval,
)
from eval.report import main as report_main
from eval.snapshot import EmbeddingModelInfo, SnapshotPosting, write_snapshot_files
from jobmatch.config import PROJECT_ROOT, load_limits
from jobmatch.embed.handler import compute_embedding_content_hash
from jobmatch.embed.templates import format_document_text
from jobmatch.ingest.normalize import compute_content_hash, normalize_company
from jobmatch.ingest.seed import DeterministicFakeEncoder
from tests.fixtures.eval_smoke.generate import SMOKE_DIR, build_smoke_snapshot


@pytest.fixture(autouse=True)
def _ensure_real_test_runs_log_untouched() -> Iterator[None]:
    existed_before = DEFAULT_TEST_RUNS_LOG_PATH.exists()
    bytes_before = DEFAULT_TEST_RUNS_LOG_PATH.read_bytes() if existed_before else None
    yield
    if existed_before:
        assert DEFAULT_TEST_RUNS_LOG_PATH.read_bytes() == bytes_before
    else:
        assert not DEFAULT_TEST_RUNS_LOG_PATH.exists()


def _make_env(migrated_db_url: str) -> dict[str, str]:
    env = os.environ.copy()
    env["DATABASE_URL"] = migrated_db_url
    env["UV_NO_PROGRESS"] = "1"
    env["NO_COLOR"] = "1"
    env.pop("GEMINI_API_KEY", None)
    env.pop("GOOGLE_API_KEY", None)
    return env


def _run_make(args: list[str], *, env: dict[str, str]) -> subprocess.CompletedProcess[str]:
    make_bin = shutil.which("make") or "/usr/bin/make"
    return subprocess.run(  # noqa: S603
        [make_bin, "-s", *args],
        cwd=PROJECT_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def test_make_eval_smoke_prints_synthetic_table_and_blocks_network(
    migrated_db_url: str,
    tmp_path: Path,
) -> None:
    smoke_json = tmp_path / "smoke_out" / "smoke.json"
    proc = _run_make(["eval-smoke", f"SMOKE_OUT={smoke_json}"], env=_make_env(migrated_db_url))
    assert proc.returncode == 0, proc.stderr

    stdout_lines = [line for line in proc.stdout.splitlines() if line.strip()]
    assert len(stdout_lines) >= 10
    # Every non-empty line printed by make eval-smoke must be marked SYNTHETIC.
    assert all("SYNTHETIC" in line for line in stdout_lines), proc.stdout

    full_out = proc.stdout
    for expected in (
        "Postgres full-text",
        "BM25",
        "Vector",
        "Hybrid",
        "nDCG@10",
        "MRR@10",
        "P@10",
        "Recall@100*",
        "Judged@10",
        "p50",
        "p95",
        "judged relevant postings",
        "true corpus recall is unknown",
        "ts_rank_cd",
    ):
        assert expected in full_out

    assert "no difference" not in full_out.lower()
    assert smoke_json.is_file()
    # Smoke output must stay outside eval/results/.
    assert not smoke_json.resolve().is_relative_to((PROJECT_ROOT / "eval" / "results").resolve())

    payload = json.loads(smoke_json.read_text(encoding="utf-8"))
    assert payload["is_synthetic"] is True
    assert payload["corpus_label"] == "SYNTHETIC"
    assert payload["split"] == "dev"
    assert payload["query_count"] == 8
    assert len(payload["systems"]) == 5
    # T19: the cross-encoder row is in the smoke table, with latency, marked SYNTHETIC, naming the fake reranker.
    rerank_rows = [line for line in stdout_lines if "Hybrid + cross-encoder" in line and "|" in line]
    assert rerank_rows and all(line.startswith("[SYNTHETIC]") for line in rerank_rows), proc.stdout
    assert "Hybrid + cross-encoder row uses: fake lexical-overlap reranker" in full_out
    assert payload["reranker_label"].startswith("fake lexical-overlap reranker")
    rerank_sys = next(sys for sys in payload["systems"] if sys["system"] == "hybrid_cross_encoder")
    assert rerank_sys["display_name"] == "Hybrid + cross-encoder"

    # T23: the filter eval table (No filter, Rules filters, LLM filters) runs in make eval-smoke, marked SYNTHETIC.
    assert "Hard-constraint filter eval" in full_out
    for filter_label in ("No filter", "Rules filters", "LLM filters"):
        filter_rows = [line for line in stdout_lines if filter_label in line and "|" in line]
        assert filter_rows and all(line.startswith("[SYNTHETIC]") for line in filter_rows), proc.stdout
    assert payload["filter_eval"] is not None
    assert [s["system"] for s in payload["filter_eval"]["systems"]] == ["no_filter", "rules_filters", "llm_filters"]

    # T25: three cold-start slices, simulated-feedback comparison (called a simulation), and round-2 agreement.
    assert "Cold-start slices:" in full_out
    for slice_label in ("Query only (no profile)", "Form profile (no feedback)", "Profile + feedback (simulation)"):
        slice_rows = [line for line in stdout_lines if slice_label in line and "|" in line]
        assert slice_rows and all(line.startswith("[SYNTHETIC]") for line in slice_rows), proc.stdout
    assert [s["slice_name"] for s in payload["cold_start_slices"]] == [
        "query_only",
        "profile_without_feedback",
        "profile_with_feedback",
    ]

    assert "Simulated-feedback personalisation eval (SIMULATION)" in full_out
    assert "Offline simulation:" in full_out
    for sim_label in ("Without shift (simulation)", "With feedback shift (simulation)"):
        sim_rows = [line for line in stdout_lines if sim_label in line and "|" in line]
        assert sim_rows and all(line.startswith("[SYNTHETIC]") for line in sim_rows), proc.stdout
    assert payload["simulated_feedback"] is not None
    assert payload["simulated_feedback"]["is_simulation"] is True
    assert payload["simulated_feedback"]["total_shown_removed"] == 20
    assert "10 days" in full_out
    assert payload["regrade_agreement"]["status"] == "no_round_2"


def test_make_eval_stops_when_queries_or_qrels_missing_and_never_reads_test_split(
    migrated_db_url: str,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    env = _make_env(migrated_db_url)

    # 1. Default `make eval` when eval/queries.yaml or eval/qrels.csv is missing.
    if not DEFAULT_QUERIES_PATH.exists():
        proc_default = _run_make(["eval"], env=env)
        assert proc_default.returncode != 0
        assert "eval/queries.yaml" in proc_default.stderr
    elif not DEFAULT_QRELS_PATH.exists():
        proc_default = _run_make(["eval"], env=env)
        assert proc_default.returncode != 0
        assert "eval/qrels.csv" in proc_default.stderr

    # 2. Missing queries path via CLI / Makefile override.
    missing_queries = tmp_path / "missing_queries.yaml"
    code_q = report_main(["--split", "dev", "--queries", str(missing_queries)])
    assert code_q == 1
    assert "missing_queries.yaml" in capsys.readouterr().err

    # 3. Queries exist, qrels missing -> stops and names qrels file.
    queries_file = tmp_path / "queries.yaml"
    queries_file.write_text((SMOKE_DIR / "queries.yaml").read_text(encoding="utf-8"), encoding="utf-8")
    missing_qrels = tmp_path / "missing_qrels.csv"
    proc_missing_qrels = _run_make(
        ["eval", f"QUERIES={queries_file}", f"QRELS={missing_qrels}"],
        env=env,
    )
    assert proc_missing_qrels.returncode != 0
    assert str(missing_qrels) in proc_missing_qrels.stderr or "missing_qrels.csv" in proc_missing_qrels.stderr

    # 4. Run `make eval` on a temporary copy with both dev and test queries: test split is never touched.
    snap_dir = tmp_path / "snap"
    parquet_path, manifest_path, _ = build_smoke_snapshot(snap_dir)
    out_json = tmp_path / "dev_report.json"

    raw_queries = (SMOKE_DIR / "queries.yaml").read_text(encoding="utf-8")
    dev_only_check_queries = tmp_path / "dev_and_test_queries.yaml"
    dev_only_check_queries.write_text(raw_queries, encoding="utf-8")

    proc_dev = _run_make(
        [
            "eval",
            f"QUERIES={dev_only_check_queries}",
            f"QRELS={SMOKE_DIR / 'qrels.csv'}",
            f"SNAPSHOT={parquet_path}",
            f"MANIFEST={manifest_path}",
            f"EVAL_OUT={out_json}",
        ],
        env=env,
    )
    assert proc_dev.returncode == 0, proc_dev.stderr
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert data["split"] == "dev"
    assert data["query_count"] == 8
    assert all(qid not in {"sq_p03", "sq_a04", "sq_a05", "sq_h04"} for qid in data["query_ids"])


def test_make_eval_test_refuses_without_reason_and_appends_to_temp_log(
    migrated_db_url: str,
    tmp_path: Path,
) -> None:
    env = _make_env(migrated_db_url)
    temp_log = tmp_path / "test_runs.jsonl"

    # 1. Missing REASON is refused before touching anything.
    proc_no_reason = _run_make(["eval-test", f"TEST_RUNS_LOG={temp_log}"], env=env)
    assert proc_no_reason.returncode != 0
    assert "REASON" in proc_no_reason.stderr
    assert not temp_log.exists()

    # 2. Blank REASON is refused.
    proc_blank_reason = _run_make(["eval-test", "REASON=   ", f"TEST_RUNS_LOG={temp_log}"], env=env)
    assert proc_blank_reason.returncode != 0
    assert not temp_log.exists()

    # 3. Create a tiny isolated synthetic test-split fixture in tmp_path (never real eval/ or eval_smoke/ test split).
    limits = load_limits()
    encoder = DeterministicFakeEncoder(limits.embedding)
    title = "SYNTHETIC Python Engineer"
    company = "Examplecorp"
    desc = "SYNTHETIC made-up Python FastAPI role in Bengaluru."
    skills = ["python", "fastapi"]
    doc_text = format_document_text(
        title=title,
        company=company,
        skills=skills,
        description=desc,
        max_description_tokens=limits.embedding.doc_max_description_tokens,
    )
    vec = [float(x) for x in encoder.encode_documents([doc_text])[0]]
    chash = compute_content_hash(
        title=title,
        company=company,
        location="Bengaluru, India",
        description=desc,
        pay=None,
    )
    now_dt = datetime(2026, 12, 16, 0, 0, 0, tzinfo=UTC)
    unit_board = "unit-test"
    posting = SnapshotPosting(
        posting_id=1,
        source_kind="synthetic",
        board_token=unit_board,
        source_display_name="SYNTHETIC unit fixture",
        external_id="u-1",
        url="https://example.invalid/u-1",
        title=title,
        company=company,
        company_norm=normalize_company(company),
        location_raw="Bengaluru, India",
        description=desc,
        first_seen_at=now_dt,
        last_seen_at=now_dt,
        content_hash=chash,
        skills=skills,
        model_id=limits.embedding.model_id,
        embedding_content_hash=compute_embedding_content_hash(chash, doc_text=doc_text),
        embedding=vec,
    )
    snap_dir = tmp_path / "snap"
    parquet_path = snap_dir / "tiny.parquet"
    manifest_path = snap_dir / "tiny_manifest.json"
    write_snapshot_files(
        [posting],
        embedding_models=[
            EmbeddingModelInfo(
                id=limits.embedding.model_id,
                name=limits.embedding.name,
                dims=limits.embedding.dims,
                file_sha256=limits.embedding.files.model.sha256,
                doc_template=limits.embedding.doc_template,
            )
        ],
        parquet_path=parquet_path,
        manifest_path=manifest_path,
        is_synthetic=True,
        synthetic_fake_encoder=True,
    )

    queries_path = tmp_path / "queries.yaml"
    queries_path.write_text(
        "- id: t_tmp_01\n  kind: adhoc\n  split: test\n  query: python fastapi\n",
        encoding="utf-8",
    )
    qrels_path = tmp_path / "qrels.csv"
    with qrels_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["query_id", "posting_id", "grade", "labelled_at", "round", "grader"])
        writer.writerow(["t_tmp_01", 1, 3, "2026-12-16T00:00:00Z", 1, "SYNTHETIC-unit"])

    out_json = tmp_path / "test_report.json"
    proc_run = _run_make(
        [
            "eval-test",
            "REASON=Phase 3 log test",
            f"QUERIES={queries_path}",
            f"QRELS={qrels_path}",
            f"SNAPSHOT={parquet_path}",
            f"MANIFEST={manifest_path}",
            f"EVAL_TEST_OUT={out_json}",
            f"TEST_RUNS_LOG={temp_log}",
        ],
        env=env,
    )
    assert proc_run.returncode == 0, proc_run.stderr

    lines = temp_log.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    entry = json.loads(lines[0])
    assert entry["reason"] == "Phase 3 log test"
    assert entry["date"].endswith("Z")
    assert len(entry["commit"]) >= 7
    assert entry["split"] == "test"

    # Helper unit test: appending a second line keeps existing lines and appends one more.
    append_test_run_log(reason="Second check", log_path=temp_log, git_commit="deadbeef")
    lines2 = temp_log.read_text(encoding="utf-8").splitlines()
    assert len(lines2) == 2
    assert json.loads(lines2[1])["reason"] == "Second check"


def test_run_smoke_eval_and_format_helper(migrated_db_url: str, tmp_path: Path) -> None:
    out_path = tmp_path / "smoke.json"
    result, written, table = run_smoke_eval(
        server_database_url=migrated_db_url,
        out_path=out_path,
        n_resamples=500,
        stats_seed=42,
    )
    assert written == out_path
    assert out_path.is_file()
    assert format_ablation_report(result) == table
    assert all("SYNTHETIC" in line for line in table.splitlines() if line.strip())
