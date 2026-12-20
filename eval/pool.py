"""Blind evaluation pooling, unjudged posting lookup, and judged@10 coverage reporting."""

from __future__ import annotations

import csv
import json
import math
import re
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Literal

import bm25s
import numpy as np
from psycopg import Connection
from psycopg.rows import TupleRow
from pydantic import BaseModel, ConfigDict, Field, model_validator

from eval.snapshot import (
    DEFAULT_SNAPSHOT_MANIFEST_PATH,
    DEFAULT_SNAPSHOT_PARQUET_PATH,
    LoadedSnapshot,
    SnapshotPosting,
    load_snapshot,
    temporary_eval_database,
)
from jobmatch.config import PROJECT_ROOT, load_limits
from jobmatch.embed.fetch import verify_model_files
from jobmatch.embed.onnx_encoder import OnnxEncoder, TextEncoder
from jobmatch.embed.templates import truncate_description
from jobmatch.ingest.seed import DeterministicFakeEncoder
from jobmatch.models.profile import Profile
from jobmatch.models.search import FilterField, Filters
from jobmatch.profile.to_query import profile_to_query
from jobmatch.search.rerank import NoopReranker, OnnxReranker, RerankCandidate, Reranker, RerankOutput
from jobmatch.search.service import SearchService

DEFAULT_QUERIES_PATH = PROJECT_ROOT / "eval" / "queries.yaml"
DEFAULT_QRELS_PATH = PROJECT_ROOT / "eval" / "qrels.csv"
DEFAULT_POOL_PATH = PROJECT_ROOT / "eval" / "private" / "pool.jsonl"

DEFAULT_POOL_SEED = 42
DEFAULT_TOP_K = 10
DEFAULT_HYBRID_RANK_START = 11
DEFAULT_HYBRID_RANK_END = 50
DEFAULT_HYBRID_SAMPLE_COUNT = 3
DEFAULT_JUDGED_THRESHOLD = 0.95

V0_SYSTEMS: tuple[str, ...] = ("postgres_fulltext", "bm25", "vector", "hybrid")
RETRIEVAL_SYSTEMS: tuple[str, ...] = (
    "postgres_fulltext",
    "bm25",
    "vector",
    "hybrid",
    "hybrid_cross_encoder",
)
_SYSTEM_ALIASES: dict[str, str] = {
    "fulltext": "postgres_fulltext",
    "postgres_fulltext": "postgres_fulltext",
    "bm25": "bm25",
    "vector": "vector",
    "hybrid": "hybrid",
    "hybrid_cross_encoder": "hybrid_cross_encoder",
    "hybrid+cross-encoder": "hybrid_cross_encoder",
    "hybrid_rerank": "hybrid_cross_encoder",
    "rerank": "hybrid_cross_encoder",
    "cross_encoder": "hybrid_cross_encoder",
}

EvalKind = Literal["persona", "adhoc", "hard"]
EvalSplit = Literal["dev", "test"]
SplitSelection = Literal["dev", "test", "all"]

SystemRanker = Callable[[Connection[TupleRow], "EvalQuery", int], list[int]]


class MissingQueriesError(FileNotFoundError):
    """Raised when eval/queries.yaml (or a specified queries file) does not exist."""


class MissingQrelsError(FileNotFoundError):
    """Raised when eval/qrels.csv (or a specified qrels file) does not exist."""


class EvalQuery(BaseModel):
    """Single evaluation query loaded from queries.yaml."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1)
    kind: EvalKind
    split: EvalSplit
    profile: Profile | None = None
    query: str | None = None
    filters: Filters | None = None
    intent: str | None = None
    notes: str | None = None

    @model_validator(mode="after")
    def _validate_query_or_profile(self) -> EvalQuery:
        q_clean = self.query.strip() if self.query is not None else ""
        if q_clean:
            return self
        if self.profile is not None:
            # Verify profile can produce a non-empty query string.
            profile_to_query(self.profile)
            return self
        raise ValueError(f"Query {self.id!r} must provide a non-empty 'query' or 'profile'")

    def effective_query_text(self) -> str:
        """Return the resolved search query text matching search/service.py."""
        q_clean = self.query.strip() if self.query is not None else ""
        p_clean = profile_to_query(self.profile) if self.profile is not None else ""
        if q_clean and p_clean:
            return f"{q_clean} {p_clean}"
        return q_clean or p_clean


class QrelEntry(BaseModel):
    """Single relevance judgment row from qrels.csv."""

    model_config = ConfigDict(extra="forbid")

    query_id: str = Field(min_length=1)
    posting_id: int = Field(gt=0)
    grade: int = Field(ge=0, le=3)
    labelled_at: str = ""
    round: int = Field(default=1, ge=1)
    grader: str = ""


class PoolEntry(BaseModel):
    """Single blind (query_id, posting_id) pair for human labelling (no system, rank, or score)."""

    model_config = ConfigDict(extra="forbid")

    query_id: str = Field(min_length=1)
    posting_id: int = Field(gt=0)


class PoolBuildSummary(BaseModel):
    """Summary metadata returned by build_pools (in-memory only; never written into the pool file)."""

    model_config = ConfigDict(extra="forbid")

    query_count: int = Field(ge=0)
    total_pairs: int = Field(ge=0)
    seed: int
    systems: list[str]
    out_path: Path | None = None
    entries: list[PoolEntry] = Field(default_factory=list)


class QueryJudgedStats(BaseModel):
    """Per-query judged@10 coverage statistics."""

    model_config = ConfigDict(extra="forbid")

    query_id: str
    returned_count: int = Field(ge=0)
    judged_count: int = Field(ge=0)
    judged_at_10: float = Field(ge=0.0, le=1.0)
    unjudged_posting_ids: list[int] = Field(default_factory=list)


class UnjudgedReport(BaseModel):
    """Judged@10 and unjudged top-10 pairs for one retrieval system."""

    model_config = ConfigDict(extra="forbid")

    system: str
    split: SplitSelection
    query_count: int = Field(ge=0)
    total_top10: int = Field(ge=0)
    total_judged: int = Field(ge=0)
    judged_at_10: float = Field(ge=0.0, le=1.0)
    unjudged: list[PoolEntry] = Field(default_factory=list)
    per_query: list[QueryJudgedStats] = Field(default_factory=list)


def norm_tech_text(text: str) -> str:
    """Apply the same tech token normalization as Postgres `norm_tech()`."""
    out = text.lower()
    for src, dst in (
        ("c++", " cplusplus "),
        ("c#", " csharp "),
        ("f#", " fsharp "),
        (".net", " dotnet "),
        ("ci/cd", " cicd "),
    ):
        out = out.replace(src, dst)
    return out


def _matches_field_filter(
    *,
    is_active: bool,
    matches: bool,
    unknown: bool,
    explicit_override: bool | None,
    allow_unknown: bool,
) -> bool:
    if is_active:
        return matches or (unknown and allow_unknown)
    if explicit_override is False:
        return not unknown
    return True


def posting_matches_filters(posting: SnapshotPosting, filters: Filters | None) -> bool:
    """Evaluate `Filters` against a `SnapshotPosting` with exact parity to SQL `build_posting_filter_sql`."""
    if filters is None:
        return True

    def allow(field: FilterField) -> bool:
        return filters.allows_unknown(field)

    rt_active = bool(filters.remote_types)
    rt_unknown = posting.remote_type is None
    rt_match = (posting.remote_type in filters.remote_types) if (rt_active and filters.remote_types) else False
    if not _matches_field_filter(
        is_active=rt_active,
        matches=rt_match,
        unknown=rt_unknown,
        explicit_override=filters.include_unknown_remote_type,
        allow_unknown=allow("remote_type"),
    ):
        return False

    c_active = bool(filters.countries)
    c_unknown = not posting.countries
    c_match = (
        bool(set(posting.countries or ()) & set(filters.countries or ())) if (c_active and not c_unknown) else False
    )
    if not _matches_field_filter(
        is_active=c_active,
        matches=c_match,
        unknown=c_unknown,
        explicit_override=filters.include_unknown_countries,
        allow_unknown=allow("countries"),
    ):
        return False

    city_active = bool(filters.cities)
    city_unknown = not posting.cities
    if city_active and not city_unknown:
        posting_cities = {c.casefold() for c in (posting.cities or ())}
        city_match = any(c.casefold() in posting_cities for c in (filters.cities or ()))
    else:
        city_match = False
    if not _matches_field_filter(
        is_active=city_active,
        matches=city_match,
        unknown=city_unknown,
        explicit_override=filters.include_unknown_cities,
        allow_unknown=allow("cities"),
    ):
        return False

    sen_active = bool(filters.seniority)
    sen_unknown = posting.seniority is None
    sen_match = (posting.seniority in filters.seniority) if (sen_active and filters.seniority) else False
    if not _matches_field_filter(
        is_active=sen_active,
        matches=sen_match,
        unknown=sen_unknown,
        explicit_override=filters.include_unknown_seniority,
        allow_unknown=allow("seniority"),
    ):
        return False

    sal_active = filters.min_salary_inr is not None
    sal_unknown = posting.salary_min_inr is None and posting.salary_max_inr is None
    if sal_active and not sal_unknown and filters.min_salary_inr is not None:
        bound = posting.salary_max_inr if posting.salary_max_inr is not None else posting.salary_min_inr
        sal_match = bound is not None and bound >= filters.min_salary_inr
    else:
        sal_match = False
    if not _matches_field_filter(
        is_active=sal_active,
        matches=sal_match,
        unknown=sal_unknown,
        explicit_override=filters.include_unknown_salary,
        allow_unknown=allow("salary"),
    ):
        return False

    app_active = filters.apply_from is not None
    app_unknown = not posting.eligible_countries
    if app_active and not app_unknown and filters.apply_from is not None:
        elig = set(posting.eligible_countries or ())
        app_match = "*" in elig or filters.apply_from in elig
    else:
        app_match = False
    return _matches_field_filter(
        is_active=app_active,
        matches=app_match,
        unknown=app_unknown,
        explicit_override=filters.include_unknown_apply_from,
        allow_unknown=allow("apply_from"),
    )


class Bm25Corpus:
    """In-memory BM25 retriever (`bm25s`) built strictly over the frozen snapshot corpus."""

    def __init__(self, postings: Sequence[SnapshotPosting]) -> None:
        self._postings = sorted(postings, key=lambda p: p.posting_id)
        self._retriever: bm25s.BM25 | None = None
        if self._postings:
            docs = [norm_tech_text(f"{p.title} {p.description}") for p in self._postings]
            tokenized = bm25s.tokenize(docs, lower=True, stopwords="english", return_ids=True, show_progress=False)
            retriever = bm25s.BM25()
            retriever.index(tokenized, show_progress=False)
            self._retriever = retriever

    def search(
        self,
        query_text: str,
        *,
        filters: Filters | None = None,
        k: int = DEFAULT_TOP_K,
    ) -> list[int]:
        """Return top-k posting IDs scored by BM25 (> 0), breaking ties on posting_id."""
        if k <= 0:
            raise ValueError("k must be > 0")
        if self._retriever is None or not self._postings:
            return []

        norm_query = norm_tech_text(query_text).strip()
        if not norm_query:
            return []
        q_tokens = bm25s.tokenize([norm_query], lower=True, stopwords="english", return_ids=False, show_progress=False)
        if not q_tokens or not q_tokens[0]:
            return []

        doc_indices, scores = self._retriever.retrieve(
            q_tokens,
            k=len(self._postings),
            sorted=True,
            show_progress=False,
        )
        scored_hits: list[tuple[float, int]] = []
        for idx_raw, score_raw in zip(doc_indices[0], scores[0], strict=True):
            score = float(score_raw)
            if score <= 0.0:
                continue
            posting = self._postings[int(idx_raw)]
            if not posting_matches_filters(posting, filters):
                continue
            scored_hits.append((score, posting.posting_id))

        scored_hits.sort(key=lambda item: (-item[0], item[1]))
        return [posting_id for _, posting_id in scored_hits[:k]]


def load_queries(
    path: Path = DEFAULT_QUERIES_PATH,
    *,
    split: SplitSelection = "all",
) -> list[EvalQuery]:
    """Load evaluation queries from YAML; stop with a clear author message when missing."""
    import yaml

    if not path.is_file():
        if path.resolve() == DEFAULT_QUERIES_PATH.resolve():
            raise MissingQueriesError(
                "eval/queries.yaml is missing: the author writes the queries before seeing any results"
            )
        raise MissingQueriesError(f"{path} is missing: the author writes the queries before seeing any results")

    raw: object = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError(f"Expected a YAML list of queries in {path}")

    queries: list[EvalQuery] = []
    seen_ids: set[str] = set()
    for item in raw:
        q = EvalQuery.model_validate(item)
        if q.id in seen_ids:
            raise ValueError(f"Duplicate query id {q.id!r} in {path}")
        seen_ids.add(q.id)
        if split == "all" or q.split == split:
            queries.append(q)
    return queries


def load_qrels(path: Path = DEFAULT_QRELS_PATH) -> list[QrelEntry]:
    """Load relevance judgments from CSV; stop with a clear message when missing."""
    if not path.is_file():
        if path.resolve() == DEFAULT_QRELS_PATH.resolve():
            raise MissingQrelsError("eval/qrels.csv is missing: label these postings before running eval checks")
        raise MissingQrelsError(f"{path} is missing: label these postings before running eval checks")

    entries: list[QrelEntry] = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"Empty qrels CSV file: {path}")
        required = {"query_id", "posting_id", "grade"}
        missing_cols = required - set(reader.fieldnames)
        if missing_cols:
            raise ValueError(f"qrels file {path} is missing columns: {sorted(missing_cols)}")
        for row in reader:
            entries.append(
                QrelEntry(
                    query_id=str(row["query_id"]).strip(),
                    posting_id=int(str(row["posting_id"]).strip()),
                    grade=int(str(row["grade"]).strip()),
                    labelled_at=str(row.get("labelled_at") or "").strip(),
                    round=int(str(row.get("round") or "1").strip()),
                    grader=str(row.get("grader") or "").strip(),
                )
            )
    return entries


def judged_pairs_from_qrels(qrels: Sequence[QrelEntry]) -> set[tuple[str, int]]:
    """Return the set of `(query_id, posting_id)` pairs that have at least one judgment."""
    return {(entry.query_id, entry.posting_id) for entry in qrels}


def canonicalize_system_name(name: str) -> str:
    """Resolve user-supplied system aliases into canonical v0 system names."""
    cleaned = name.strip().lower()
    return _SYSTEM_ALIASES.get(cleaned, name.strip())


_FAKE_RERANK_TOKEN_RE = re.compile(r"[a-z0-9_+#.]+")


class DeterministicFakeReranker:
    """Deterministic lexical-overlap reranker used for SYNTHETIC smoke evals without model files."""

    def __init__(self, *, doc_tokens: int = 256) -> None:
        if doc_tokens <= 0:
            raise ValueError("doc_tokens must be > 0")
        self._doc_tokens = doc_tokens

    def rerank(
        self,
        query: str,
        candidates: Sequence[RerankCandidate],
        *,
        timeout_ms: int,
    ) -> tuple[list[RerankOutput], list[str]]:
        if timeout_ms <= 0:
            raise ValueError("timeout_ms must be > 0")
        q_tokens = _FAKE_RERANK_TOKEN_RE.findall(norm_tech_text(query))
        q_counts: dict[str, int] = {}
        for tok in q_tokens:
            q_counts[tok] = q_counts.get(tok, 0) + 1
        q_norm = math.sqrt(sum(v * v for v in q_counts.values())) or 1.0

        scored: list[tuple[float, RerankCandidate]] = []
        for cand in candidates:
            doc_excerpt = truncate_description(cand.doc_text, max_tokens=self._doc_tokens) if cand.doc_text else ""
            d_tokens = _FAKE_RERANK_TOKEN_RE.findall(norm_tech_text(doc_excerpt))
            d_counts: dict[str, int] = {}
            for tok in d_tokens:
                d_counts[tok] = d_counts.get(tok, 0) + 1
            d_norm = math.sqrt(sum(v * v for v in d_counts.values())) or 1.0
            dot = sum(q_counts[t] * d_counts[t] for t in q_counts if t in d_counts)
            # Combine deterministic lexical cosine with fused RRF tie-breaker.
            score = (dot / (q_norm * d_norm)) + 0.01 * cand.rrf_score
            scored.append((float(score), cand))

        scored.sort(key=lambda item: (-item[0], item[1].posting_id))
        return (
            [RerankOutput(posting_id=c.posting_id, score=s) for s, c in scored],
            [],
        )


def resolve_eval_encoder(
    snapshot: LoadedSnapshot,
    *,
    encoder: TextEncoder | None = None,
) -> TextEncoder:
    """Select the encoder matching the snapshot's embedded vectors."""
    if encoder is not None:
        return encoder

    emb_cfg = load_limits().embedding
    if snapshot.manifest.is_synthetic and snapshot.manifest.synthetic_fake_encoder:
        return DeterministicFakeEncoder(emb_cfg)

    verify_model_files(emb_cfg)
    return OnnxEncoder(emb_cfg)


def resolve_eval_reranker(
    snapshot: LoadedSnapshot,
    *,
    reranker: Reranker | None = None,
) -> Reranker:
    """Select the cross-encoder reranker for eval (fake for synthetic smoke, pinned ONNX for real)."""
    if reranker is not None:
        return reranker

    limits = load_limits()
    if snapshot.manifest.is_synthetic and snapshot.manifest.synthetic_fake_encoder:
        return DeterministicFakeReranker(doc_tokens=limits.retrieval.rerank_doc_tokens)

    if limits.rerank is None:
        raise ValueError("rerank configuration is missing from config/limits.yaml")
    verify_model_files(limits.rerank)
    return OnnxReranker(limits.rerank, retrieval_config=limits.retrieval)


def rank_system_on_snapshot_db(
    conn: Connection[TupleRow],
    *,
    service: SearchService,
    bm25_corpus: Bm25Corpus | None,
    query: EvalQuery,
    system: str,
    k: int,
    extra_systems: Mapping[str, SystemRanker] | None = None,
    rerank_service: SearchService | None = None,
) -> list[int]:
    """Rank up to `k` postings for one query using either `search/service.py`, `bm25s`, or a custom system."""
    canonical = canonicalize_system_name(system)
    if extra_systems and canonical in extra_systems:
        return list(extra_systems[canonical](conn, query, k))[:k]
    if extra_systems and system in extra_systems:
        return list(extra_systems[system](conn, query, k))[:k]

    if canonical == "bm25":
        if bm25_corpus is None:
            raise ValueError("bm25_corpus is required to rank system 'bm25'")
        return bm25_corpus.search(query.effective_query_text(), filters=query.filters, k=k)

    if canonical == "postgres_fulltext":
        resp = service.search(
            conn,
            query=query.query,
            profile=query.profile,
            filters=query.filters,
            k=k,
            mode="fulltext",
        )
        return [r.posting_id for r in resp.results]

    if canonical == "vector":
        resp = service.search(
            conn,
            query=query.query,
            profile=query.profile,
            filters=query.filters,
            k=k,
            exact_vector=True,
            mode="vector",
        )
        return [r.posting_id for r in resp.results]

    if canonical == "hybrid":
        resp = service.search(
            conn,
            query=query.query,
            profile=query.profile,
            filters=query.filters,
            k=k,
            exact_vector=True,
            mode="hybrid",
        )
        return [r.posting_id for r in resp.results]

    if canonical == "hybrid_cross_encoder":
        active_rerank_service = service if rerank_service is None else rerank_service
        resp = active_rerank_service.search(
            conn,
            query=query.query,
            profile=query.profile,
            filters=query.filters,
            k=k,
            exact_vector=True,
            mode="hybrid",
        )
        return [r.posting_id for r in resp.results]

    raise ValueError(f"Unknown eval system: {system!r}")


def build_pools_on_snapshot_db(
    conn: Connection[TupleRow],
    *,
    snapshot: LoadedSnapshot,
    queries: Sequence[EvalQuery],
    seed: int = DEFAULT_POOL_SEED,
    systems: Sequence[str] = RETRIEVAL_SYSTEMS,
    extra_systems: Mapping[str, SystemRanker] | None = None,
    encoder: TextEncoder | None = None,
    top_k: int = DEFAULT_TOP_K,
    hybrid_rank_start: int = DEFAULT_HYBRID_RANK_START,
    hybrid_rank_end: int = DEFAULT_HYBRID_RANK_END,
    hybrid_sample_count: int = DEFAULT_HYBRID_SAMPLE_COUNT,
    out_path: Path | None = None,
) -> PoolBuildSummary:
    """Build blind labelling pools against an already-loaded snapshot database connection."""
    if top_k <= 0:
        raise ValueError("top_k must be > 0")
    if hybrid_rank_start < 1 or hybrid_rank_end < hybrid_rank_start:
        raise ValueError("Invalid hybrid rank range")
    if hybrid_sample_count < 0:
        raise ValueError("hybrid_sample_count must be >= 0")

    active_encoder = resolve_eval_encoder(snapshot, encoder=encoder)
    service = SearchService(encoder=active_encoder, reranker=NoopReranker())
    canonical_systems = [canonicalize_system_name(s) for s in systems]
    rerank_service = (
        SearchService(encoder=active_encoder, reranker=resolve_eval_reranker(snapshot))
        if "hybrid_cross_encoder" in canonical_systems
        else None
    )
    bm25_corpus = Bm25Corpus(snapshot.postings) if "bm25" in canonical_systems else None

    rng = np.random.default_rng(seed)
    all_entries: list[PoolEntry] = []

    for query in queries:
        top10_union: set[int] = set()
        hybrid_top_band: list[int] = []

        for sys_name in canonical_systems:
            if sys_name == "hybrid":
                hybrid_results = rank_system_on_snapshot_db(
                    conn,
                    service=service,
                    bm25_corpus=bm25_corpus,
                    query=query,
                    system="hybrid",
                    k=max(top_k, hybrid_rank_end),
                    extra_systems=extra_systems,
                )
                top10_union.update(hybrid_results[:top_k])
                hybrid_top_band = hybrid_results[hybrid_rank_start - 1 : hybrid_rank_end]
            else:
                hits = rank_system_on_snapshot_db(
                    conn,
                    service=service,
                    bm25_corpus=bm25_corpus,
                    query=query,
                    system=sys_name,
                    k=top_k,
                    extra_systems=extra_systems,
                    rerank_service=rerank_service,
                )
                top10_union.update(hits[:top_k])

        if "hybrid" not in canonical_systems:
            hybrid_results = rank_system_on_snapshot_db(
                conn,
                service=service,
                bm25_corpus=bm25_corpus,
                query=query,
                system="hybrid",
                k=hybrid_rank_end,
                extra_systems=extra_systems,
            )
            hybrid_top_band = hybrid_results[hybrid_rank_start - 1 : hybrid_rank_end]

        sampled: list[int] = []
        if hybrid_sample_count > 0 and hybrid_top_band:
            unseen_band = [pid for pid in hybrid_top_band if pid not in top10_union]
            if len(unseen_band) >= hybrid_sample_count:
                sampled = [int(x) for x in rng.choice(unseen_band, size=hybrid_sample_count, replace=False)]
            else:
                sampled = list(unseen_band)
                remainder_pool = [pid for pid in hybrid_top_band if pid not in set(sampled)]
                need = min(hybrid_sample_count - len(sampled), len(remainder_pool))
                if need > 0:
                    sampled.extend(int(x) for x in rng.choice(remainder_pool, size=need, replace=False))

        pool_ids = sorted(top10_union | set(sampled))
        perm = rng.permutation(len(pool_ids))
        for idx in perm:
            all_entries.append(PoolEntry(query_id=query.id, posting_id=pool_ids[int(idx)]))

    if out_path is not None:
        write_pool_file(all_entries, out_path)

    return PoolBuildSummary(
        query_count=len(queries),
        total_pairs=len(all_entries),
        seed=seed,
        systems=canonical_systems,
        out_path=out_path,
        entries=all_entries,
    )


def write_pool_file(entries: Sequence[PoolEntry], out_path: Path) -> None:
    """Write blind pool entries (`query_id`, `posting_id` only) as JSONL with no system, rank, or score."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        json.dumps({"query_id": entry.query_id, "posting_id": entry.posting_id}, separators=(",", ":"))
        for entry in entries
    ]
    payload = ("\n".join(lines) + "\n") if lines else ""
    out_path.write_text(payload, encoding="utf-8")


def read_pool_file(path: Path) -> list[PoolEntry]:
    """Read blind pool entries from JSONL."""
    if not path.is_file():
        raise FileNotFoundError(f"Pool file not found: {path}")
    entries: list[PoolEntry] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        entries.append(PoolEntry.model_validate(json.loads(line)))
    return entries


def build_pools(
    *,
    server_database_url: str,
    queries_path: Path = DEFAULT_QUERIES_PATH,
    parquet_path: Path = DEFAULT_SNAPSHOT_PARQUET_PATH,
    manifest_path: Path = DEFAULT_SNAPSHOT_MANIFEST_PATH,
    out_path: Path = DEFAULT_POOL_PATH,
    seed: int = DEFAULT_POOL_SEED,
    split: SplitSelection = "all",
    systems: Sequence[str] = RETRIEVAL_SYSTEMS,
    extra_systems: Mapping[str, SystemRanker] | None = None,
    encoder: TextEncoder | None = None,
) -> PoolBuildSummary:
    """Verify queries + snapshot, load snapshot into an isolated temporary DB, and build blind pools."""
    queries = load_queries(queries_path, split=split)
    snapshot = load_snapshot(parquet_path=parquet_path, manifest_path=manifest_path)

    with temporary_eval_database(server_database_url, snapshot) as eval_db, eval_db.pool.connection() as conn:
        return build_pools_on_snapshot_db(
            conn,
            snapshot=snapshot,
            queries=queries,
            seed=seed,
            systems=systems,
            extra_systems=extra_systems,
            encoder=encoder,
            out_path=out_path,
        )


def find_unjudged_top10_on_snapshot_db(
    conn: Connection[TupleRow],
    *,
    snapshot: LoadedSnapshot,
    queries: Sequence[EvalQuery],
    qrels: Sequence[QrelEntry],
    system: str,
    split: SplitSelection = "dev",
    extra_systems: Mapping[str, SystemRanker] | None = None,
    encoder: TextEncoder | None = None,
    top_k: int = DEFAULT_TOP_K,
) -> UnjudgedReport:
    """Compute judged@10 and unjudged top-10 postings for `system` on an isolated snapshot DB."""
    active_encoder = resolve_eval_encoder(snapshot, encoder=encoder)
    service = SearchService(encoder=active_encoder, reranker=NoopReranker())
    canonical = canonicalize_system_name(system)
    rerank_service = (
        SearchService(encoder=active_encoder, reranker=resolve_eval_reranker(snapshot))
        if canonical == "hybrid_cross_encoder"
        else None
    )
    bm25_corpus = Bm25Corpus(snapshot.postings) if canonical == "bm25" else None
    judged = judged_pairs_from_qrels(qrels)

    filtered_queries = [q for q in queries if split == "all" or q.split == split]
    per_query: list[QueryJudgedStats] = []
    unjudged: list[PoolEntry] = []
    total_top10 = 0
    total_judged = 0

    for query in filtered_queries:
        top10 = rank_system_on_snapshot_db(
            conn,
            service=service,
            bm25_corpus=bm25_corpus,
            query=query,
            system=canonical,
            k=top_k,
            extra_systems=extra_systems,
            rerank_service=rerank_service,
        )
        missing_ids = [pid for pid in top10 if (query.id, pid) not in judged]
        judged_count = len(top10) - len(missing_ids)
        ratio = (judged_count / len(top10)) if top10 else 0.0
        total_top10 += len(top10)
        total_judged += judged_count
        per_query.append(
            QueryJudgedStats(
                query_id=query.id,
                returned_count=len(top10),
                judged_count=judged_count,
                judged_at_10=ratio,
                unjudged_posting_ids=missing_ids,
            )
        )
        for pid in sorted(missing_ids):
            unjudged.append(PoolEntry(query_id=query.id, posting_id=pid))

    mean_judged = (sum(q.judged_at_10 for q in per_query) / len(per_query)) if per_query else 0.0
    return UnjudgedReport(
        system=canonical,
        split=split,
        query_count=len(filtered_queries),
        total_top10=total_top10,
        total_judged=total_judged,
        judged_at_10=mean_judged,
        unjudged=unjudged,
        per_query=per_query,
    )


def compute_judged_at_10(
    *,
    server_database_url: str,
    queries_path: Path = DEFAULT_QUERIES_PATH,
    qrels_path: Path = DEFAULT_QRELS_PATH,
    parquet_path: Path = DEFAULT_SNAPSHOT_PARQUET_PATH,
    manifest_path: Path = DEFAULT_SNAPSHOT_MANIFEST_PATH,
    systems: Sequence[str] = RETRIEVAL_SYSTEMS,
    split: SplitSelection = "dev",
    extra_systems: Mapping[str, SystemRanker] | None = None,
    encoder: TextEncoder | None = None,
) -> dict[str, UnjudgedReport]:
    """Compute judged@10 and unjudged top-10 postings per system on an isolated snapshot DB."""
    queries = load_queries(queries_path, split=split)
    qrels = load_qrels(qrels_path)
    snapshot = load_snapshot(parquet_path=parquet_path, manifest_path=manifest_path)

    reports: dict[str, UnjudgedReport] = {}
    with temporary_eval_database(server_database_url, snapshot) as eval_db, eval_db.pool.connection() as conn:
        for sys_name in systems:
            report = find_unjudged_top10_on_snapshot_db(
                conn,
                snapshot=snapshot,
                queries=queries,
                qrels=qrels,
                system=sys_name,
                split=split,
                extra_systems=extra_systems,
                encoder=encoder,
            )
            reports[report.system] = report
    return reports
