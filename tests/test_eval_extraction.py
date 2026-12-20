"""Tests for eval/extraction.py, filter eval in eval/retrieval.py & eval/report.py, and `make eval-llm`."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path

import pytest
from google.genai import types
from psycopg import Connection
from psycopg.rows import TupleRow
from psycopg_pool import ConnectionPool

from eval.extraction import (
    DEFAULT_EXTRACTION_LABELS_PATH,
    ExtractionLabel,
    MissingCachedExtractionError,
    MissingExtractionLabelsError,
    compute_classification_metrics,
    compute_salary_metrics,
    compute_set_metrics,
    evaluate_extraction,
    format_extraction_report,
    normalize_skill_set,
    run_extraction_eval,
    salary_within_5pct,
    score_extracted_fields,
)
from eval.extraction import main as extraction_main
from eval.retrieval import run_retrieval_eval
from eval.snapshot import EmbeddingModelInfo, SnapshotPosting, write_snapshot_files
from jobmatch.config import PROJECT_ROOT, FxConfig, load_limits
from jobmatch.embed.handler import compute_embedding_content_hash
from jobmatch.embed.templates import format_document_text
from jobmatch.extraction.llm import PROMPT_VERSION, LlmBatchResponse, LlmPostingExtraction
from jobmatch.ingest.normalize import normalize_posting
from jobmatch.ingest.seed import DeterministicFakeEncoder
from jobmatch.llm import FakeLLMClient, LlmCache, make_fake_text_response
from jobmatch.models.extraction import ExtractedFields
from jobmatch.models.posting import NormalizedPosting, RawPosting


@pytest.fixture(autouse=True)
def _ensure_default_extraction_labels_untouched() -> Iterator[None]:
    existed_before = DEFAULT_EXTRACTION_LABELS_PATH.exists()
    bytes_before = DEFAULT_EXTRACTION_LABELS_PATH.read_bytes() if existed_before else None
    yield
    if existed_before:
        assert DEFAULT_EXTRACTION_LABELS_PATH.read_bytes() == bytes_before
    else:
        assert not DEFAULT_EXTRACTION_LABELS_PATH.exists()


def _test_fx() -> FxConfig:
    return FxConfig(
        as_of="2026-12-16",
        source="synthetic-test",
        inr_per={"INR": 1.0, "USD": 85.0, "EUR": 90.0},
        periods={"hour": 2080.0, "day": 260.0, "week": 52.0, "month": 12.0, "year": 1.0},
    )


def _make_norm_posting(
    external_id: str,
    *,
    title: str,
    company: str = "Examplecorp",
    location: str | None = None,
    description: str,
    pay: str | None = None,
    source_kind: str = "hn",
) -> NormalizedPosting:
    return normalize_posting(
        RawPosting(
            external_id=external_id,
            url=f"https://example.invalid/jobs/{external_id}",
            title=title,
            company=company,
            location=location,
            description=description,
            pay=pay,
            source_kind=source_kind,  # type: ignore[arg-type]
        )
    )


def test_hand_example_checks_every_extraction_metric_and_invented_values() -> None:
    fx = _test_fx()

    # 1. Skills: set precision, recall, F1 after alias mapping.
    # Posting 1: gold={python, postgresql, kubernetes}, pred={python, postgresql, docker} -> TP=2, FP=1, FN=1
    # Posting 2: gold={go}, pred={go} -> TP=1, FP=0, FN=0
    # Posting 3: gold={}, pred={rust} -> TP=0, FP=1, FN=0, invented=1
    # Total: TP=3, FP=2, FN=1 -> P=3/5=0.6, R=3/4=0.75, F1=2*0.6*0.75/1.35=2/3
    gold_skills = [
        normalize_skill_set(["Python3", "Postgres", "k8s"]),
        normalize_skill_set(["Golang"]),
        normalize_skill_set([]),
    ]
    pred_skills = [
        normalize_skill_set(["python", "PostgreSQL", "Docker"]),
        normalize_skill_set(["go"]),
        normalize_skill_set(["rust"]),
    ]
    skills_m = compute_set_metrics(gold_skills, pred_skills)
    assert skills_m.tp == 3
    assert skills_m.fp == 2
    assert skills_m.fn == 1
    assert skills_m.precision == pytest.approx(0.6)
    assert skills_m.recall == pytest.approx(0.75)
    assert skills_m.f1 == pytest.approx(2.0 / 3.0)
    assert skills_m.invented == 1

    # 2. Seniority, remote_type, visa_sponsorship: accuracy and per-class F1 with "unknown" as a class.
    # Gold: ["entry", "senior", None, None] -> unknown=2
    # Pred: ["entry", "mid",    "senior", None]
    # Matches: pos 0 (entry), pos 3 (unknown) -> accuracy = 2/4 = 0.5, invented = 1 (pos 2)
    # Per-class:
    #   entry: TP=1, FP=0, FN=0 -> F1=1.0
    #   senior: TP=0, FP=1, FN=1 -> F1=0.0
    #   mid: TP=0, FP=1, FN=0 -> F1=0.0
    #   unknown: TP=1, FP=0, FN=1 -> P=1.0, R=0.5, F1=2/3
    sen_m = compute_classification_metrics(
        ["entry", "senior", None, None],
        ["entry", "mid", "senior", None],
        classes=("intern", "entry", "mid", "senior", "staff_plus", "manager", "unknown"),
    )
    assert sen_m.accuracy == pytest.approx(0.5)
    assert sen_m.invented == 1
    assert sen_m.per_class["entry"].f1 == pytest.approx(1.0)
    assert sen_m.per_class["senior"].f1 == pytest.approx(0.0)
    assert sen_m.per_class["mid"].f1 == pytest.approx(0.0)
    assert sen_m.per_class["unknown"].precision == pytest.approx(1.0)
    assert sen_m.per_class["unknown"].recall == pytest.approx(0.5)
    assert sen_m.per_class["unknown"].f1 == pytest.approx(2.0 / 3.0)

    rem_m = compute_classification_metrics(
        ["remote", None, "hybrid"],
        ["remote", "remote", "onsite"],
        classes=("remote", "hybrid", "onsite", "unknown"),
    )
    assert rem_m.accuracy == pytest.approx(1.0 / 3.0)
    assert rem_m.invented == 1
    assert rem_m.per_class["remote"].f1 == pytest.approx(2.0 / 3.0)
    assert rem_m.per_class["unknown"].f1 == pytest.approx(0.0)

    visa_m = compute_classification_metrics(
        ["yes", None, "no"],
        ["yes", None, "yes"],
        classes=("yes", "no", "unknown"),
    )
    assert visa_m.accuracy == pytest.approx(2.0 / 3.0)
    assert visa_m.invented == 0
    assert visa_m.per_class["unknown"].f1 == pytest.approx(1.0)
    assert visa_m.per_class["yes"].f1 == pytest.approx(2.0 / 3.0)
    assert visa_m.per_class["no"].f1 == pytest.approx(0.0)

    # 3. Countries & eligible_countries set F1.
    countries_m = compute_set_metrics([{"IN", "US"}, set()], [{"IN"}, {"DE"}])
    assert countries_m.tp == 1 and countries_m.fp == 1 and countries_m.fn == 1
    assert countries_m.f1 == pytest.approx(0.5)
    assert countries_m.invented == 1

    elig_m = compute_set_metrics([{"*"}, {"IN"}], [{"*"}, {"IN", "US"}])
    assert elig_m.tp == 2 and elig_m.fp == 1 and elig_m.fn == 0
    assert elig_m.precision == pytest.approx(2.0 / 3.0)
    assert elig_m.recall == pytest.approx(1.0)
    assert elig_m.f1 == pytest.approx(0.8)

    # 4. Salary within 5% after FX & period conversion.
    # Label: USD 100,000 / year -> 8,500,000 INR.
    label_usd = ExtractionLabel(
        posting_id=1,
        salary_min_amount=100_000,
        salary_max_amount=100_000,
        salary_currency="USD",
        salary_period="year",
    )
    gold_min, gold_max = label_usd.resolved_salary_inr(fx=fx)
    assert gold_min == 8_500_000 and gold_max == 8_500_000
    assert salary_within_5pct(gold_min, gold_max, 8_900_000, None) is True  # +4.71% single-bound
    assert salary_within_5pct(gold_min, gold_max, 9_000_000, 9_000_000) is False  # +5.88%

    # Monthly INR 100,000 -> 1,200,000 INR/year vs predicted 1,250,000 (+4.17% within 5%)
    # Plus one invented salary on unknown gold.
    sal_m = compute_salary_metrics(
        [(8_500_000, 8_500_000), (1_200_000, 1_200_000), (None, None)],
        [(8_900_000, 8_900_000), (1_300_000, 1_300_000), (1_000_000, 1_000_000)],
    )
    assert sal_m.gold_has_salary == 2
    assert sal_m.pred_has_salary == 3
    assert sal_m.within_5pct_count == 1
    assert sal_m.within_5pct_rate == pytest.approx(0.5)
    assert sal_m.precision == pytest.approx(1.0 / 3.0)
    assert sal_m.invented == 1

    # 5. Full system scoring + report line for invented values.
    gold_fields = [
        label_usd.to_extracted_fields(fx=fx),
        ExtractedFields(seniority=None, remote_type=None, visa_sponsorship=None, skills=[]),
    ]
    pred_fields = [
        ExtractedFields(
            salary_min_inr=8_500_000,
            salary_max_inr=8_500_000,
            skills=["python"],
        ),
        ExtractedFields(
            seniority="senior",
            remote_type="remote",
            visa_sponsorship="yes",
            countries=["US"],
            eligible_countries=["US"],
            salary_min_inr=1_000_000,
            salary_max_inr=1_000_000,
            skills=["rust"],
        ),
    ]
    metrics = score_extracted_fields(system="llm_batch_1", gold_fields=gold_fields, pred_fields=pred_fields)
    assert metrics.invented_values.by_field["seniority"] == 1
    assert metrics.invented_values.by_field["remote_type"] == 1
    assert metrics.invented_values.by_field["visa_sponsorship"] == 1
    assert metrics.invented_values.by_field["countries"] == 1
    assert metrics.invented_values.by_field["eligible_countries"] == 1
    assert metrics.invented_values.by_field["salary"] == 1
    assert metrics.invented_values.by_field["skills"] == 2  # both postings had gold skills=[] and pred non-empty
    assert metrics.invented_values.total_invented == 8


def test_missing_labels_stops_and_says_author_labels_80_to_150_postings(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    missing_labels = tmp_path / "missing_extraction.jsonl"
    with pytest.raises(MissingExtractionLabelsError) as exc_info:
        run_extraction_eval(labels_path=missing_labels)
    msg = str(exc_info.value)
    assert str(missing_labels) in msg
    assert "80-150 postings" in msg

    code = extraction_main(["--labels", str(missing_labels)])
    assert code == 1
    err = capsys.readouterr().err
    assert "80-150 postings" in err

    # Also test `make eval-llm` when default eval/labels/extraction.jsonl is absent.
    if not DEFAULT_EXTRACTION_LABELS_PATH.exists():
        env = os.environ.copy()
        env.pop("GEMINI_API_KEY", None)
        env.pop("GOOGLE_API_KEY", None)
        make_bin = shutil.which("make") or "/usr/bin/make"
        proc = subprocess.run(  # noqa: S603
            [make_bin, "-s", "eval-llm"],
            cwd=PROJECT_ROOT,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode != 0
        assert "eval/labels/extraction.jsonl" in proc.stderr
        assert "80-150 postings" in proc.stderr


def test_missing_cached_output_and_key_stops_and_says_what_is_missing(
    migrated_db_url: str,
    db_pool: ConnectionPool[Connection[TupleRow]],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    p1 = _make_norm_posting(
        "ex-1",
        title="Backend Engineer",
        location="Bengaluru, India",
        description="Python and PostgreSQL role in Bengaluru.",
    )
    postings_path = tmp_path / "postings.jsonl"
    postings_path.write_text(
        json.dumps(
            {
                "posting_id": 1,
                "source_kind": "hn",
                "title": p1.title,
                "company": p1.company,
                "location_raw": p1.location_raw,
                "description": p1.description,
                "content_hash": p1.content_hash.hex(),
            }
        )
        + "\n",
        encoding="utf-8",
    )
    labels_path = tmp_path / "labels.jsonl"
    labels_path.write_text(
        ExtractionLabel(posting_id=1, skills=["python", "postgresql"]).model_dump_json() + "\n",
        encoding="utf-8",
    )

    unavailable_client = FakeLLMClient(available=False)
    with pytest.raises(MissingCachedExtractionError) as exc_info:
        run_extraction_eval(
            labels_path=labels_path,
            postings_path=postings_path,
            database_url=migrated_db_url,
            cache=LlmCache(db_pool),
            client=unavailable_client,
            fx=_test_fx(),
        )
    msg = str(exc_info.value)
    assert "Missing cached LLM extraction output" in msg
    assert "batch_size=1" in msg
    assert "GEMINI_API_KEY" in msg

    code = extraction_main(
        [
            "--labels",
            str(labels_path),
            "--postings",
            str(postings_path),
            "--database-url",
            migrated_db_url,
        ]
    )
    assert code == 1
    err = capsys.readouterr().err
    assert "Missing cached LLM extraction output" in err
    assert "GEMINI_API_KEY" in err


def test_extraction_eval_compares_rules_batch1_and_batch8_from_cached_output(
    db_pool: ConnectionPool[Connection[TupleRow]],
    tmp_path: Path,
) -> None:
    limits = load_limits()
    fx = _test_fx()
    cache = LlmCache(db_pool)

    p1 = _make_norm_posting(
        "hn-1",
        title="Software Engineer",
        location=None,
        description=(
            "Build Python and PostgreSQL services. Remote worldwide. "
            "Compensation: USD 100,000 per year. Visa sponsorship available."
        ),
    )
    p2 = _make_norm_posting(
        "hn-2",
        title="Senior Go Engineer",
        location="Bengaluru, India",
        description="Distributed systems in Go and Kubernetes. No visa sponsorship.",
    )
    postings_by_id = {1: p1, 2: p2}
    labels = [
        ExtractionLabel(
            posting_id=1,
            content_hash=p1.content_hash.hex(),
            source_kind="hn",
            seniority=None,
            remote_type="remote",
            countries=None,
            eligible_countries=["*"],
            salary_min_amount=100_000,
            salary_max_amount=100_000,
            salary_currency="USD",
            salary_period="year",
            visa_sponsorship="yes",
            skills=["python", "postgresql"],
        ),
        ExtractionLabel(
            posting_id=2,
            content_hash=p2.content_hash.hex(),
            source_kind="hn",
            seniority="senior",
            remote_type=None,
            countries=["IN"],
            cities=["Bengaluru"],
            eligible_countries=["IN"],
            visa_sponsorship="no",
            skills=["go", "kubernetes"],
        ),
    ]

    def _batch_resp(items: list[dict[str, object]]) -> types.GenerateContentResponse:
        payload = LlmBatchResponse.model_validate({"items": items}).model_dump_json()
        return make_fake_text_response(payload)

    b1_item_1: dict[str, object] = {
        "item_id": "1",
        "title_norm": "software engineer",
        "role_family": "backend",
        "seniority": None,
        "min_years": None,
        "remote_type": "remote",
        "countries": None,
        "cities": None,
        "eligible_countries": ["*"],
        "salary": {
            "min_amount": 100000,
            "max_amount": 100000,
            "currency": "USD",
            "period": "year",
            "original_text": "USD 100,000 per year",
            "evidence": "USD 100,000 per year",
        },
        "visa": {"sponsorship": "yes", "evidence": "Visa sponsorship available"},
        "skills": ["Python3", "Postgres"],
    }
    b1_item_2: dict[str, object] = {
        "item_id": "2",
        "title_norm": "senior go engineer",
        "role_family": "backend",
        "seniority": "senior",
        "min_years": None,
        "remote_type": "hybrid",  # invented value: posting 2 does not state remote_type!
        "countries": ["IN"],
        "cities": ["Bengaluru"],
        "eligible_countries": ["IN"],
        "salary": None,
        "visa": {"sponsorship": "no", "evidence": "No visa sponsorship"},
        "skills": ["golang", "k8s"],
    }
    # Batch 8 misses item 1's salary to show batch_1 vs batch_8 comparison cleanly.
    b8_item_1: dict[str, object] = {**b1_item_1, "salary": None}
    b8_item_2: dict[str, object] = {**b1_item_2, "remote_type": None}

    # First run populates llm_cache using FakeLLMClient (2 calls for batch_size=1, 1 call for batch_size=8).
    fake = FakeLLMClient(
        [_batch_resp([b1_item_1]), _batch_resp([b1_item_2]), _batch_resp([b8_item_1, b8_item_2])],
        limits=limits,
        cache=cache,
    )
    first_res = evaluate_extraction(
        labels=labels,
        postings_by_id=postings_by_id,
        sources_by_id={1: "hn", 2: "hn"},
        cache=cache,
        client=fake,
        fx=fx,
        limits=limits,
    )
    assert fake.request_count == 3
    by_sys = {s.system: s for s in first_res.systems}
    assert by_sys["llm_batch_1"].requests_made == 2
    assert by_sys["llm_batch_8"].requests_made == 1
    assert by_sys["llm_batch_1"].salary.within_5pct_rate == pytest.approx(1.0)
    assert by_sys["llm_batch_8"].salary.within_5pct_rate == pytest.approx(0.0)
    assert by_sys["llm_batch_1"].invented_values.by_field["remote_type"] == 1
    assert by_sys["llm_batch_8"].invented_values.by_field["remote_type"] == 0
    assert by_sys["rules"].skills.f1 == pytest.approx(1.0)
    assert by_sys["rules"].salary.within_5pct_rate == pytest.approx(0.0)

    # Second run with cache_only=True and an unavailable client costs 0 requests and matches identically.
    offline_fake = FakeLLMClient([], available=False, limits=limits, cache=cache)
    cached_res = evaluate_extraction(
        labels=labels,
        postings_by_id=postings_by_id,
        sources_by_id={1: "hn", 2: "hn"},
        cache=cache,
        client=offline_fake,
        fx=fx,
        limits=limits,
        cache_only=True,
    )
    assert offline_fake.request_count == 0
    cached_by_sys = {s.system: s for s in cached_res.systems}
    assert cached_by_sys["llm_batch_1"].cache_hits == 2
    assert cached_by_sys["llm_batch_8"].cache_hits == 2
    assert cached_by_sys["llm_batch_1"].salary.within_5pct_rate == pytest.approx(1.0)

    report = format_extraction_report(cached_res)
    invented_lines = [line for line in report.splitlines() if line.startswith("Invented values")]
    assert len(invented_lines) == 3
    assert "remote_type=1" in invented_lines[1]
    assert "Per-class F1 (including unknown):" in report
    assert "seniority:unknown" in report
    assert "remote_type:unknown" in report
    assert "visa_sponsorship:unknown" in report


def test_filter_eval_runs_no_filter_rules_and_cached_llm_through_retrieval_eval(
    migrated_db_url: str,
    db_pool: ConnectionPool[Connection[TupleRow]],
    tmp_path: Path,
) -> None:
    limits = load_limits()
    encoder = DeterministicFakeEncoder(limits.embedding)
    now_dt = datetime(2026, 12, 16, 0, 0, 0, tzinfo=UTC)

    # Two postings matching the query:
    # Posting 1 is the US-only trap with stronger lexical overlap ("Entry-level machine learning engineer...")
    # and "Remote" in location_raw with "US only" hidden in description.
    # Posting 2 is the ideal Bengaluru role ("Junior ML Developer").
    # Rules sees location_raw="Remote" -> eligible_countries=None (unknown -> included at rank 1 -> nDCG < 1.0),
    # while LLM extracts eligible_countries=["US"] -> filtered out by apply_from="IN" -> rank 1 is posting 2 (nDCG=1.0).
    p_trap = _make_norm_posting(
        "f-1",
        title="Entry-level machine learning engineer Python PyTorch",
        location="Remote",
        description=(
            "Entry-level machine learning engineer building Python PyTorch SQL models. "
            "Candidates must be work-authorized in the US only."
        ),
        source_kind="hn",
    )
    p_ideal = _make_norm_posting(
        "f-2",
        title="Junior ML Developer",
        location="Bengaluru, India",
        description="Applied AI role in Bengaluru India using Python and PyTorch.",
        source_kind="greenhouse",
    )

    def _snap(
        pid: int,
        p: NormalizedPosting,
        *,
        eligible: list[str] | None,
        countries: list[str] | None,
    ) -> SnapshotPosting:
        doc_text = format_document_text(
            title=p.title,
            company=p.company,
            skills=["python", "pytorch"],
            description=p.description,
            max_description_tokens=limits.embedding.doc_max_description_tokens,
        )
        vec = [float(x) for x in encoder.encode_documents([doc_text])[0]]
        unit_board = "unit-filter"
        return SnapshotPosting(
            posting_id=pid,
            source_kind=p.source_kind or "greenhouse",
            board_token=unit_board,
            source_display_name="SYNTHETIC unit",
            external_id=p.external_id,
            url=p.url,
            title=p.title,
            company=p.company,
            company_norm=p.company_norm,
            location_raw=p.location_raw,
            description=p.description,
            first_seen_at=now_dt,
            last_seen_at=now_dt,
            content_hash=p.content_hash,
            seniority="entry",
            remote_type="remote" if pid == 1 else "onsite",
            countries=countries,
            eligible_countries=eligible,
            skills=["python", "pytorch"],
            model_id=limits.embedding.model_id,
            embedding_content_hash=compute_embedding_content_hash(p.content_hash, doc_text=doc_text),
            embedding=vec,
        )

    snap_dir = tmp_path / "snap"
    parquet_path = snap_dir / "corpus.parquet"
    manifest_path = snap_dir / "manifest.json"
    write_snapshot_files(
        [_snap(1, p_trap, eligible=None, countries=None), _snap(2, p_ideal, eligible=["IN"], countries=["IN"])],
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
        is_synthetic=False,
    )

    # Populate llm_cache in db_pool for posting 1 (trap) with eligible_countries=["US"].
    cache = LlmCache(db_pool)
    cache.put(
        LlmPostingExtraction(
            seniority="entry",
            remote_type="remote",
            countries=["US"],
            eligible_countries=["US"],
            skills=["python", "pytorch"],
        ),
        model=limits.llm.default_model,
        prompt_version=PROMPT_VERSION,
        purpose="extract",
        content_hash=p_trap.content_hash,
    )

    queries_path = tmp_path / "queries.yaml"
    queries_path.write_text(
        "- id: q_hard\n"
        "  kind: persona\n"
        "  split: dev\n"
        "  profile:\n"
        "    skills: [python, pytorch]\n"
        "    seniority: [entry]\n"
        "    locations: {countries: [IN], remote_ok: true}\n"
        "    apply_from: IN\n",
        encoding="utf-8",
    )
    qrels_path = tmp_path / "qrels.csv"
    qrels_path.write_text(
        "query_id,posting_id,grade,labelled_at,round,grader\n"
        "q_hard,1,0,2026-12-16T00:00:00Z,1,unit\n"
        "q_hard,2,3,2026-12-16T00:00:00Z,1,unit\n",
        encoding="utf-8",
    )

    result = run_retrieval_eval(
        server_database_url=migrated_db_url,
        queries_path=queries_path,
        qrels_path=qrels_path,
        parquet_path=parquet_path,
        manifest_path=manifest_path,
        split="dev",
        systems=("hybrid",),
        encoder=encoder,
        n_resamples=100,
    )
    assert result.filter_eval is not None
    fe = result.filter_eval
    assert fe.llm_source == "llm_cache"
    assert fe.llm_cached_postings == 1
    by_filter = {s.system: s for s in fe.systems}
    assert set(by_filter.keys()) == {"no_filter", "rules_filters", "llm_filters"}
    assert by_filter["llm_filters"].ndcg_at_10 == pytest.approx(1.0)
    assert by_filter["llm_filters"].ndcg_at_10 > by_filter["rules_filters"].ndcg_at_10
