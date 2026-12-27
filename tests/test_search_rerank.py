"""Tests for search/rerank.py and the rerank stage of search/service.py (T19 part 1)."""

from __future__ import annotations

import threading
from collections.abc import Callable, Sequence
from pathlib import Path

import pytest
from psycopg import Connection
from psycopg.rows import TupleRow

import jobmatch.search.service as service_module
from jobmatch.config import load_limits
from jobmatch.embed.fetch import ModelFilesMissingError, verify_model_files
from jobmatch.ingest.maintenance import refresh_lexeme_df
from jobmatch.ingest.seed import DeterministicFakeEncoder
from jobmatch.search.rerank import (
    RERANK_BUSY_FLAG,
    RERANK_TIMEOUT_FLAG,
    RERANK_UNAVAILABLE_FLAG,
    OnnxReranker,
    RerankCandidate,
    RerankOutput,
    format_rerank_document_text,
)
from jobmatch.search.service import RerankerUnavailableError, SearchMode, SearchService
from tests.test_search_service import _insert_posting_with_embedding, _setup_model_and_source

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Made-up candidates in fused order: the obviously relevant posting comes last.
_DOCS: dict[int, str] = {
    1: "Office Manager | Acme Labs | Pune | scheduling, vendor management | Runs the front office and travel bookings.",
    2: "Sales Executive | Examplecorp | Mumbai | crm, negotiation | Grow enterprise accounts in western India.",
    3: "Graphic Designer | Acme Labs | Delhi | figma, illustrator | Design marketing assets for campaigns.",
    4: (
        "Senior Python Backend Engineer | Examplecorp | Bengaluru | python, django, postgresql | "
        "Build REST APIs with Django and PostgreSQL."
    ),
}


def _candidates(order: Sequence[int] = (1, 2, 3, 4)) -> list[RerankCandidate]:
    return [
        RerankCandidate(posting_id=pid, rrf_score=1.0 / (60 + rank), rrf_rank=rank, doc_text=_DOCS[pid])
        for rank, pid in enumerate(order, start=1)
    ]


def _model_files_present() -> bool:
    cfg = load_limits().rerank
    if cfg is None:
        return False
    try:
        verify_model_files(cfg, verify_sha256=False)
    except ModelFilesMissingError:
        return False
    return True


requires_model = pytest.mark.skipif(
    not _model_files_present(),
    reason="reranker model files are not in models/ (run `jobmatch models fetch`)",
)


class _FakeClock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


@requires_model
def test_onnx_reranker_lifts_the_obviously_relevant_posting() -> None:
    reranker = OnnxReranker()
    outputs, degraded = reranker.rerank("python backend engineer django postgres", _candidates(), timeout_ms=10_000)
    assert degraded == []
    assert [o.posting_id for o in outputs][0] == 4
    assert all(o.score is not None for o in outputs)


def test_forced_timeout_returns_fused_order_with_rerank_timeout() -> None:
    clock = _FakeClock()

    def slow_scorer(query: str, docs: Sequence[str]) -> list[float]:
        del query
        clock.now += 5.0  # each batch takes 5 s against a 2.5 s budget
        return [float(i) for i in range(len(docs))]

    retrieval = load_limits().retrieval
    reranker = OnnxReranker(retrieval_config=retrieval, scorer=slow_scorer, clock=clock, batch_size=2)
    outputs, degraded = reranker.rerank("python", _candidates(), timeout_ms=2500)
    assert degraded == [RERANK_TIMEOUT_FLAG]
    assert [o.posting_id for o in outputs] == [1, 2, 3, 4]
    assert all(o.score is None for o in outputs)


def _timed_scorer(clock: _FakeClock, calls: list[int]) -> Callable[[str, Sequence[str]], list[float]]:
    def scorer(query: str, docs: Sequence[str]) -> list[float]:
        del query
        calls.append(len(docs))
        clock.now += 1.5  # one batch fits in 2.5 s, the second ends late
        return [float(len(calls) * 10 + i) for i in range(len(docs))]

    return scorer


def test_a_finished_ranking_is_used_even_when_its_last_batch_ends_late() -> None:
    clock, calls = _FakeClock(), list[int]()
    reranker = OnnxReranker(
        retrieval_config=load_limits().retrieval, scorer=_timed_scorer(clock, calls), clock=clock, batch_size=2
    )
    outputs, degraded = reranker.rerank("python", _candidates(), timeout_ms=2500)
    assert degraded == []
    assert calls == [2, 2]
    assert [o.posting_id for o in outputs] == [4, 3, 2, 1]


def test_no_batch_starts_after_the_deadline_and_the_whole_fused_order_comes_back() -> None:
    clock, calls = _FakeClock(), list[int]()
    reranker = OnnxReranker(
        retrieval_config=load_limits().retrieval, scorer=_timed_scorer(clock, calls), clock=clock, batch_size=1
    )
    outputs, degraded = reranker.rerank("python", _candidates(), timeout_ms=2500)
    assert degraded == [RERANK_TIMEOUT_FLAG]
    assert calls == [1, 1]
    assert [o.posting_id for o in outputs] == [1, 2, 3, 4]
    assert all(o.score is None for o in outputs)


def test_a_second_rerank_while_one_is_running_skips_at_once_and_the_first_still_finishes() -> None:
    started, release = threading.Event(), threading.Event()

    def _slow_scorer(query: str, docs: Sequence[str]) -> list[float]:
        started.set()
        assert release.wait(timeout=10)
        return [float(i) for i in range(len(docs))]

    reranker = OnnxReranker(scorer=_slow_scorer)
    first: list[tuple[list[RerankOutput], list[str]]] = []
    thread = threading.Thread(
        target=lambda: first.append(reranker.rerank("python", _candidates(), timeout_ms=60_000)), daemon=True
    )
    thread.start()
    try:
        assert started.wait(timeout=10)
        outputs, degraded = reranker.rerank("python", _candidates(), timeout_ms=60_000)
        assert degraded == [RERANK_BUSY_FLAG]
        assert [o.posting_id for o in outputs] == [1, 2, 3, 4]
        assert all(o.score is None for o in outputs)
    finally:
        release.set()
        thread.join(timeout=10)

    assert first[0][1] == []
    assert [o.posting_id for o in first[0][0]] == [4, 3, 2, 1]


def test_a_scorer_error_does_not_leave_the_reranker_marked_busy() -> None:
    calls: list[int] = []

    def _fails_once(query: str, docs: Sequence[str]) -> list[float]:
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("boom")
        return [0.0] * len(docs)

    reranker = OnnxReranker(scorer=_fails_once)
    with pytest.raises(RuntimeError, match="boom"):
        reranker.rerank("python", _candidates(), timeout_ms=60_000)
    assert reranker.rerank("python", _candidates(), timeout_ms=60_000)[1] == []


def test_scores_order_candidates_and_ties_break_by_posting_id() -> None:
    def scorer(query: str, docs: Sequence[str]) -> list[float]:
        del query
        return [9.0 if "Python" in d else 1.0 for d in docs]

    reranker = OnnxReranker(retrieval_config=load_limits().retrieval, scorer=scorer)
    outputs, degraded = reranker.rerank("python", _candidates(), timeout_ms=1000)
    assert degraded == []
    assert [o.posting_id for o in outputs] == [4, 1, 2, 3]


def test_blank_query_and_empty_candidates_keep_fused_order() -> None:
    reranker = OnnxReranker(retrieval_config=load_limits().retrieval, scorer=lambda q, d: [0.0] * len(d))
    outputs, degraded = reranker.rerank("   ", _candidates(), timeout_ms=1000)
    assert [o.posting_id for o in outputs] == [1, 2, 3, 4] and degraded == []
    assert reranker.rerank("python", [], timeout_ms=1000) == ([], [])


def test_document_text_is_capped_at_rerank_doc_tokens() -> None:
    text = format_rerank_document_text(
        title="Python Engineer", company="Examplecorp", description="word " * 5000, max_tokens=32
    )
    assert len(text.split()) <= 40
    assert text.startswith("Python Engineer | Examplecorp")


def test_reranker_model_files_are_pinned_in_config_not_src() -> None:
    cfg = load_limits().rerank
    assert cfg is not None
    assert len(cfg.files.model.sha256) == 64 and len(cfg.files.tokenizer.sha256) == 64
    model_name = cfg.name
    for path in (PROJECT_ROOT / "src").rglob("*.py"):
        assert model_name not in path.read_text(encoding="utf-8"), path


def test_default_reranker_is_built_once_and_a_load_failure_is_not_retried(monkeypatch: pytest.MonkeyPatch) -> None:
    built: list[int] = []

    class _CountingReranker:
        def __init__(self, *args: object, **kwargs: object) -> None:
            built.append(1)

    limits = load_limits()
    assert limits.rerank is not None
    monkeypatch.setattr(service_module, "_RERANKER_CACHE", {})
    monkeypatch.setattr(service_module, "_RERANKER_FAILED", set())
    monkeypatch.setattr(service_module, "OnnxReranker", _CountingReranker)
    first = service_module._get_default_reranker(limits.rerank, limits.retrieval)
    second = service_module._get_default_reranker(limits.rerank, limits.retrieval)
    assert first is second and len(built) == 1

    failures: list[int] = []

    class _BrokenReranker:
        def __init__(self, *args: object, **kwargs: object) -> None:
            failures.append(1)
            raise ModelFilesMissingError("missing")

    monkeypatch.setattr(service_module, "_RERANKER_CACHE", {})
    monkeypatch.setattr(service_module, "OnnxReranker", _BrokenReranker)
    for _ in range(3):
        with pytest.raises(RerankerUnavailableError):
            service_module._get_default_reranker(limits.rerank, limits.retrieval)
    assert len(failures) == 1


def _seed_postings(conn: Connection[TupleRow], token: str) -> tuple[DeterministicFakeEncoder, list[int]]:
    encoder = DeterministicFakeEncoder()
    source_id = _setup_model_and_source(conn, token)
    ids = [
        _insert_posting_with_embedding(
            conn,
            encoder=encoder,
            source_id=source_id,
            external_id=f"{token}-{idx}",
            title=f"Python Engineer {idx}",
            description="SYNTHETIC Python backend role.",
            skills=["python"],
        )
        for idx in range(4)
    ]
    refresh_lexeme_df(conn)
    return encoder, ids


def test_a_failing_reranker_never_fails_the_search(db_conn: Connection[TupleRow]) -> None:
    encoder, ids = _seed_postings(db_conn, "rr-broken")

    class _ExplodingReranker:
        def rerank(
            self, query: str, candidates: Sequence[RerankCandidate], *, timeout_ms: int
        ) -> tuple[list[RerankOutput], list[str]]:
            raise RuntimeError("onnx session died")

    baseline = SearchService(encoder=encoder, reranker=_NoopLike()).search(
        db_conn, query="python", k=4, exact_vector=True
    )
    resp = SearchService(encoder=encoder, reranker=_ExplodingReranker()).search(
        db_conn, query="python", k=4, exact_vector=True
    )
    assert resp.degraded == [RERANK_UNAVAILABLE_FLAG]
    assert [r.posting_id for r in resp.results] == [r.posting_id for r in baseline.results]
    assert set(r.posting_id for r in resp.results) == set(ids)


def test_missing_reranker_model_degrades_hybrid_but_not_other_modes(
    db_conn: Connection[TupleRow], monkeypatch: pytest.MonkeyPatch
) -> None:
    encoder, _ = _seed_postings(db_conn, "rr-missing")

    def _unavailable(*args: object, **kwargs: object) -> OnnxReranker:
        raise RerankerUnavailableError("ModelFilesMissingError")

    monkeypatch.setattr(service_module, "_get_default_reranker", _unavailable)
    svc = SearchService(encoder=encoder)
    hybrid = svc.search(db_conn, query="python", k=4, exact_vector=True, mode="hybrid")
    assert RERANK_UNAVAILABLE_FLAG in hybrid.degraded
    assert len(hybrid.results) == 4
    other_modes: tuple[SearchMode, ...] = ("fulltext", "vector")
    for mode in other_modes:
        other = svc.search(db_conn, query="python", k=4, exact_vector=True, mode=mode)
        assert RERANK_UNAVAILABLE_FLAG not in other.degraded


def test_hybrid_search_reranks_with_the_injected_scorer(db_conn: Connection[TupleRow]) -> None:
    encoder, ids = _seed_postings(db_conn, "rr-order")
    target = ids[2]

    def scorer(query: str, docs: Sequence[str]) -> list[float]:
        del query
        return [10.0 if "Python Engineer 2" in d else 0.0 for d in docs]

    reranker = OnnxReranker(retrieval_config=load_limits().retrieval, scorer=scorer)
    resp = SearchService(encoder=encoder, reranker=reranker).search(
        db_conn, query="python", k=4, exact_vector=True, debug=True
    )
    assert resp.degraded == []
    assert resp.results[0].posting_id == target
    assert resp.results[0].stage_scores is not None
    assert resp.results[0].stage_scores.rerank_rank == 1


class _NoopLike:
    def rerank(
        self, query: str, candidates: Sequence[RerankCandidate], *, timeout_ms: int
    ) -> tuple[list[RerankOutput], list[str]]:
        del query, timeout_ms
        return [RerankOutput(posting_id=c.posting_id, score=None) for c in candidates], []
