"""Two-stage posting deduplication: MinHash over description shingles + embedding similarity."""

from __future__ import annotations

import csv
import re
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from datasketch import MinHash, MinHashLSH
from numpy.typing import NDArray
from psycopg import Connection
from psycopg.rows import TupleRow
from pydantic import BaseModel, ConfigDict, Field, model_validator

from jobmatch.config import DedupConfig, load_limits
from jobmatch.db.sql import get_query

if TYPE_CHECKING:
    from jobmatch.queue.jobs import ClaimedJob

DedupHandler = Callable[[Connection[TupleRow], "ClaimedJob"], None]

_TOKEN_RE = re.compile(r"[^\W_]+(?:[+#][^\W_+#]*)*")
_EXACT_MINHASH_PAIRWISE_LIMIT = 500
_TRUTHY_LABELS = frozenset({"1", "true", "yes", "y", "duplicate", "dup"})
_FALSY_LABELS = frozenset({"0", "false", "no", "n", "not_duplicate", "distinct"})

CANDIDATE_PAIR_CSV_FIELDS: tuple[str, ...] = (
    "posting_id_a",
    "posting_id_b",
    "company_norm",
    "title_a",
    "title_b",
    "location_a",
    "location_b",
    "url_a",
    "url_b",
    "minhash_jaccard",
    "cosine_similarity",
    "is_duplicate",
)


class DedupPosting(BaseModel):
    """Minimal active posting record needed for deduplication."""

    model_config = ConfigDict(extra="forbid")

    id: int = Field(gt=0)
    company_norm: str = Field(min_length=1)
    title: str = Field(min_length=1)
    location_raw: str | None = None
    url: str = Field(min_length=1)
    description: str
    first_seen_at: datetime
    canonical_id: int | None = None
    cities: list[str] | None = None
    own_cities: list[str] | None = None

    @model_validator(mode="after")
    def _default_own_cities(self) -> DedupPosting:
        if "own_cities" not in self.model_fields_set:
            self.own_cities = list(self.cities) if self.cities is not None else None
        return self


class CandidatePair(BaseModel):
    """A posting pair that passed both MinHash and embedding-similarity checks."""

    model_config = ConfigDict(extra="forbid")

    posting_id_a: int = Field(gt=0)
    posting_id_b: int = Field(gt=0)
    company_norm: str = Field(min_length=1)
    title_a: str
    title_b: str
    location_a: str | None = None
    location_b: str | None = None
    url_a: str
    url_b: str
    minhash_jaccard: float = Field(ge=0.0, le=1.0)
    cosine_similarity: float = Field(ge=-1.0, le=1.0)


class DedupCompanyResult(BaseModel):
    """Outcome summary of deduplicating active postings for one company_norm."""

    model_config = ConfigDict(extra="forbid")

    company_norm: str
    postings_scanned: int = Field(ge=0)
    candidate_pairs_minhash: int = Field(ge=0)
    verified_pairs: int = Field(ge=0)
    skipped_missing_embedding: int = Field(ge=0)
    rejected_embedding: int = Field(ge=0)
    rejected_title: int = Field(ge=0)
    canonical_rows_updated: int = Field(ge=0)
    city_lists_updated: int = Field(ge=0)


class DedupRunSummary(BaseModel):
    """Aggregated outcome of deduplicating all active companies."""

    model_config = ConfigDict(extra="forbid")

    companies_processed: int = Field(ge=0)
    postings_scanned: int = Field(ge=0)
    candidate_pairs_minhash: int = Field(ge=0)
    verified_pairs: int = Field(ge=0)
    skipped_missing_embedding: int = Field(ge=0)
    rejected_embedding: int = Field(ge=0)
    rejected_title: int = Field(ge=0)
    canonical_rows_updated: int = Field(ge=0)
    city_lists_updated: int = Field(ge=0)


class DedupPrecisionReport(BaseModel):
    """Precision computed from author-checked candidate pairs CSV."""

    model_config = ConfigDict(extra="forbid")

    total_pairs: int = Field(gt=0)
    true_positives: int = Field(ge=0)
    false_positives: int = Field(ge=0)
    precision: float = Field(ge=0.0, le=1.0)


class _UnionFind:
    def __init__(self, items: Sequence[int]) -> None:
        self._parent: dict[int, int] = {item: item for item in items}

    def find(self, item: int) -> int:
        root = item
        while self._parent[root] != root:
            root = self._parent[root]
        while self._parent[item] != root:
            parent = self._parent[item]
            self._parent[item] = root
            item = parent
        return root

    def union(self, a: int, b: int) -> None:
        root_a = self.find(a)
        root_b = self.find(b)
        if root_a == root_b:
            return
        if root_a < root_b:
            self._parent[root_b] = root_a
        else:
            self._parent[root_a] = root_b


def _ensure_utc(value: datetime) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        return value.replace(tzinfo=UTC)
    return value.astimezone(UTC)


def shingle_description(text: str, *, shingle_size: int = 3) -> list[bytes]:
    """Tokenize and build deduplicated word k-shingles as UTF-8 bytes."""
    if shingle_size <= 0:
        raise ValueError("shingle_size must be > 0")
    tokens = _TOKEN_RE.findall(text.casefold())
    if not tokens:
        return []
    if len(tokens) < shingle_size:
        return [token.encode("utf-8") for token in dict.fromkeys(tokens)]
    shingles = (" ".join(tokens[idx : idx + shingle_size]) for idx in range(len(tokens) - shingle_size + 1))
    return [shingle.encode("utf-8") for shingle in dict.fromkeys(shingles)]


def compute_minhash(
    text: str,
    *,
    num_perm: int = 128,
    shingle_size: int = 3,
    seed: int = 1,
) -> MinHash | None:
    """Compute a deterministic MinHash signature over description word shingles."""
    shingles = shingle_description(text, shingle_size=shingle_size)
    if not shingles:
        return None
    signature = MinHash(num_perm=num_perm, seed=seed)
    signature.update_batch(shingles)
    return signature


def cosine_similarity(
    vec_a: Sequence[float] | NDArray[np.float32],
    vec_b: Sequence[float] | NDArray[np.float32],
) -> float:
    """Compute cosine similarity between two non-empty 1-D vectors."""
    a = np.asarray(vec_a, dtype=np.float64)
    b = np.asarray(vec_b, dtype=np.float64)
    if a.ndim != 1 or b.ndim != 1 or a.shape != b.shape or a.size == 0:
        raise ValueError(f"Expected matching non-empty 1-D vectors, got {a.shape} and {b.shape}")
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom <= 0.0:
        return 0.0
    score = float(np.dot(a, b) / denom)
    return max(-1.0, min(1.0, score))


def merge_city_lists(city_lists: Sequence[Sequence[str] | None]) -> list[str] | None:
    """Combine city lists deterministically while preserving first-seen casing and NULL when empty."""
    merged: list[str] = []
    seen: set[str] = set()
    for city_list in city_lists:
        if not city_list:
            continue
        for raw_city in city_list:
            cleaned = " ".join(raw_city.split()).strip()
            if not cleaned:
                continue
            key = cleaned.casefold()
            if key in seen:
                continue
            seen.add(key)
            merged.append(cleaned)
    return merged or None


def title_key(posting: DedupPosting) -> tuple[str, ...]:
    """Casefolded title tokens without the posting's own place words.

    "Backend Engineer - Bengaluru" (location "Bengaluru, India") and "Backend Engineer (Pune)"
    (location "Pune") both give ("backend", "engineer"). Only the posting's own location field and
    cities are removed, so an unlisted word keeps two titles apart. If every token is a place word
    the full title is kept, so a key is never empty when the title has words.
    """
    place_tokens: set[str] = set()
    if posting.location_raw:
        place_tokens.update(_TOKEN_RE.findall(posting.location_raw.casefold()))
    for city in posting.own_cities or ():
        place_tokens.update(_TOKEN_RE.findall(city.casefold()))
    tokens = _TOKEN_RE.findall(posting.title.casefold())
    kept = tuple(token for token in tokens if token not in place_tokens)
    return kept or tuple(tokens)


def titles_match(a: DedupPosting, b: DedupPosting) -> bool:
    """Whether two postings advertise the same role title once their own place words are removed.

    Needed because a shared description passes both MinHash and the embedding check: with the pinned
    model, "Backend Engineer" and "Frontend Engineer" over one made-up description had cosine above 0.98.
    """
    return title_key(a) == title_key(b)


def filter_pairs_by_title(
    pairs: Sequence[CandidatePair],
    postings_by_id: Mapping[int, DedupPosting],
) -> tuple[list[CandidatePair], int]:
    """Keep only verified pairs whose titles match; return (kept, rejected count)."""
    kept: list[CandidatePair] = []
    rejected = 0
    for pair in pairs:
        if titles_match(postings_by_id[pair.posting_id_a], postings_by_id[pair.posting_id_b]):
            kept.append(pair)
        else:
            rejected += 1
    return kept, rejected


def find_minhash_candidates(
    postings: Sequence[DedupPosting],
    config: DedupConfig,
) -> list[tuple[DedupPosting, DedupPosting, float]]:
    """Find posting pairs within one company whose MinHash Jaccard meets `config.minhash_threshold`."""
    indexed: list[tuple[DedupPosting, MinHash]] = []
    for posting in sorted(postings, key=lambda item: item.id):
        signature = compute_minhash(
            posting.description,
            num_perm=config.num_perm,
            shingle_size=config.shingle_size,
            seed=config.seed,
        )
        if signature is not None:
            indexed.append((posting, signature))

    n = len(indexed)
    if n < 2:
        return []

    candidates: list[tuple[DedupPosting, DedupPosting, float]] = []
    if n <= _EXACT_MINHASH_PAIRWISE_LIMIT:
        sigs = np.vstack([sig.hashvalues for _, sig in indexed])
        for idx in range(n - 1):
            p_a, _ = indexed[idx]
            scores = np.mean(sigs[idx : idx + 1] == sigs[idx + 1 :], axis=1)
            matching_offsets = np.flatnonzero(scores >= config.minhash_threshold)
            for offset in matching_offsets:
                p_b, _ = indexed[idx + 1 + int(offset)]
                candidates.append((p_a, p_b, float(scores[int(offset)])))
        return candidates

    # For large companies, use a recall-oriented LSH prefilter and verify exact MinHash Jaccard.
    lsh_threshold = max(0.1, config.minhash_threshold - 0.2)
    lsh = MinHashLSH(threshold=lsh_threshold, num_perm=config.num_perm)
    by_id: dict[int, tuple[DedupPosting, MinHash]] = {}
    for posting, signature in indexed:
        by_id[posting.id] = (posting, signature)
        lsh.insert(posting.id, signature)

    seen_pairs: set[tuple[int, int]] = set()
    for posting, signature in indexed:
        for match_raw in lsh.query(signature):
            match_id = int(match_raw)
            if match_id == posting.id:
                continue
            pair_key = (posting.id, match_id) if posting.id < match_id else (match_id, posting.id)
            if pair_key in seen_pairs:
                continue
            seen_pairs.add(pair_key)
            p_a, sig_a = by_id[pair_key[0]]
            p_b, sig_b = by_id[pair_key[1]]
            jaccard = float(sig_a.jaccard(sig_b))
            if jaccard >= config.minhash_threshold:
                candidates.append((p_a, p_b, jaccard))

    candidates.sort(key=lambda item: (item[0].id, item[1].id))
    return candidates


def verify_pairs_with_embeddings(
    candidates: Sequence[tuple[DedupPosting, DedupPosting, float]],
    embeddings_by_id: Mapping[int, Sequence[float] | NDArray[np.float32]],
    *,
    embedding_threshold: float,
) -> tuple[list[CandidatePair], int, int]:
    """Filter MinHash candidate pairs by cosine similarity of their stored embeddings."""
    verified: list[CandidatePair] = []
    skipped_missing_embedding = 0
    rejected_embedding = 0

    for p_a, p_b, mh_score in candidates:
        vec_a = embeddings_by_id.get(p_a.id)
        vec_b = embeddings_by_id.get(p_b.id)
        if vec_a is None or vec_b is None:
            skipped_missing_embedding += 1
            continue
        emb_sim = cosine_similarity(vec_a, vec_b)
        if emb_sim < embedding_threshold:
            rejected_embedding += 1
            continue
        verified.append(
            CandidatePair(
                posting_id_a=p_a.id,
                posting_id_b=p_b.id,
                company_norm=p_a.company_norm,
                title_a=p_a.title,
                title_b=p_b.title,
                location_a=p_a.location_raw,
                location_b=p_b.location_raw,
                url_a=p_a.url,
                url_b=p_b.url,
                minhash_jaccard=mh_score,
                cosine_similarity=emb_sim,
            )
        )

    return verified, skipped_missing_embedding, rejected_embedding


def plan_company_dedup(
    postings: Sequence[DedupPosting],
    verified_pairs: Sequence[CandidatePair],
) -> tuple[dict[int, int | None], dict[int, list[str] | None]]:
    """Compute target `canonical_id` and target `cities` for all active postings."""
    if not postings:
        return {}, {}

    uf = _UnionFind([p.id for p in postings])
    for pair in verified_pairs:
        uf.union(pair.posting_id_a, pair.posting_id_b)

    clusters: dict[int, list[DedupPosting]] = {}
    for posting in postings:
        clusters.setdefault(uf.find(posting.id), []).append(posting)

    target_canonical_ids: dict[int, int | None] = {}
    target_cities: dict[int, list[str] | None] = {}

    for members in clusters.values():
        ordered = sorted(members, key=lambda item: (_ensure_utc(item.first_seen_at), item.id))
        canonical = ordered[0]
        target_canonical_ids[canonical.id] = None
        target_cities[canonical.id] = merge_city_lists([member.own_cities for member in ordered])
        for duplicate in ordered[1:]:
            target_canonical_ids[duplicate.id] = canonical.id
            target_cities[duplicate.id] = merge_city_lists([duplicate.own_cities])

    return target_canonical_ids, target_cities


def _parse_text_array(raw: object) -> list[str] | None:
    if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
        return [str(c) for c in raw]
    return None


def _row_to_dedup_posting(row: tuple[object, ...]) -> DedupPosting:
    (
        posting_id,
        company_norm,
        title,
        location_raw,
        url,
        description,
        first_seen_at,
        canonical_id,
        raw_cities,
        raw_own_cities,
    ) = row
    if isinstance(posting_id, bool) or not isinstance(posting_id, int):
        raise TypeError(f"Expected int for postings.id, got {type(posting_id).__name__}")
    if not isinstance(first_seen_at, datetime):
        raise TypeError(f"Expected datetime for postings.first_seen_at, got {type(first_seen_at).__name__}")
    resolved_canonical_id: int | None = None
    if canonical_id is not None:
        if isinstance(canonical_id, bool) or not isinstance(canonical_id, int):
            raise TypeError(f"Expected int | None for postings.canonical_id, got {type(canonical_id).__name__}")
        resolved_canonical_id = canonical_id
    return DedupPosting(
        id=posting_id,
        company_norm=str(company_norm),
        title=str(title),
        location_raw=str(location_raw) if location_raw is not None else None,
        url=str(url),
        description=str(description),
        first_seen_at=first_seen_at,
        canonical_id=resolved_canonical_id,
        cities=_parse_text_array(raw_cities),
        own_cities=_parse_text_array(raw_own_cities),
    )


def _fetch_company_postings(
    conn: Connection[TupleRow],
    company_norm: str,
    *,
    use_llm_cities: bool = False,
) -> list[DedupPosting]:
    rows = conn.execute(
        get_query("get_active_postings_for_company", "dedup.sql"),
        {"company_norm": company_norm, "use_llm_cities": use_llm_cities},
    ).fetchall()
    return [_row_to_dedup_posting(row) for row in rows]


def _fetch_embeddings_by_id(
    conn: Connection[TupleRow],
    *,
    posting_ids: Sequence[int],
    model_id: int,
) -> dict[int, list[float]]:
    if not posting_ids:
        return {}
    rows = conn.execute(
        get_query("get_embeddings_for_postings", "dedup.sql"),
        {"model_id": model_id, "posting_ids": sorted(set(posting_ids))},
    ).fetchall()
    result: dict[int, list[float]] = {}
    for row in rows:
        pid = int(row[0])
        vec = row[1]
        if isinstance(vec, Sequence) and not isinstance(vec, (str, bytes)):
            result[pid] = [float(x) for x in vec]
    return result


def find_company_duplicate_pairs(
    conn: Connection[TupleRow],
    *,
    company_norm: str,
    dedup_config: DedupConfig | None = None,
    model_id: int | None = None,
    use_llm_cities: bool | None = None,
) -> tuple[list[DedupPosting], list[CandidatePair], int, int, int, int]:
    """Scan one company's active postings and return verified duplicate pairs and stage counts.

    Stages: MinHash over description shingles, then cosine similarity of stored embeddings, then the
    title check. Returns (postings, verified, minhash candidates, skipped for a missing embedding,
    rejected by embedding, rejected by title).
    """
    limits = load_limits()
    active_dedup = limits.dedup if dedup_config is None else dedup_config
    active_model_id = limits.embedding.model_id if model_id is None else model_id
    active_use_llm_cities = limits.extraction.llm_fields_enabled.cities if use_llm_cities is None else use_llm_cities

    postings = _fetch_company_postings(conn, company_norm, use_llm_cities=active_use_llm_cities)
    minhash_candidates = find_minhash_candidates(postings, active_dedup)
    if not minhash_candidates:
        return postings, [], 0, 0, 0, 0

    candidate_ids: list[int] = []
    for p_a, p_b, _ in minhash_candidates:
        candidate_ids.append(p_a.id)
        candidate_ids.append(p_b.id)
    embeddings_by_id = _fetch_embeddings_by_id(conn, posting_ids=candidate_ids, model_id=active_model_id)
    verified, skipped_missing, rejected_emb = verify_pairs_with_embeddings(
        minhash_candidates,
        embeddings_by_id,
        embedding_threshold=active_dedup.embedding_threshold,
    )
    verified, rejected_title = filter_pairs_by_title(verified, {posting.id: posting for posting in postings})
    return postings, verified, len(minhash_candidates), skipped_missing, rejected_emb, rejected_title


def find_all_duplicate_pairs(
    conn: Connection[TupleRow],
    *,
    dedup_config: DedupConfig | None = None,
    model_id: int | None = None,
) -> list[CandidatePair]:
    """Return all verified duplicate pairs across all active companies in deterministic order."""
    limits = load_limits()
    active_dedup = limits.dedup if dedup_config is None else dedup_config
    active_model_id = limits.embedding.model_id if model_id is None else model_id

    companies = [str(row[0]) for row in conn.execute(get_query("list_active_dedup_companies", "dedup.sql")).fetchall()]
    all_pairs: list[CandidatePair] = []
    for company_norm in companies:
        _, verified, _, _, _, _ = find_company_duplicate_pairs(
            conn,
            company_norm=company_norm,
            dedup_config=active_dedup,
            model_id=active_model_id,
        )
        all_pairs.extend(verified)
    all_pairs.sort(key=lambda pair: (pair.posting_id_a, pair.posting_id_b))
    return all_pairs


def dedup_company(
    conn: Connection[TupleRow],
    *,
    company_norm: str,
    dedup_config: DedupConfig | None = None,
    model_id: int | None = None,
) -> DedupCompanyResult:
    """Deduplicate active postings for one company_norm, setting canonical_id and merging cities."""
    postings, verified, minhash_count, skipped_missing, rejected_emb, rejected_title = find_company_duplicate_pairs(
        conn,
        company_norm=company_norm,
        dedup_config=dedup_config,
        model_id=model_id,
    )
    target_canonical_ids, target_cities_by_id = plan_company_dedup(postings, verified)
    current_by_id = {posting.id: posting for posting in postings}

    canonical_sql = get_query("update_posting_canonical_id", "dedup.sql")
    cities_sql = get_query("update_posting_cities", "dedup.sql")
    canonical_rows_updated = 0
    city_lists_updated = 0

    for posting_id in sorted(current_by_id):
        posting = current_by_id[posting_id]
        target_canon = target_canonical_ids[posting_id]
        if posting.canonical_id != target_canon:
            updated = conn.execute(
                canonical_sql,
                {"posting_id": posting_id, "canonical_id": target_canon},
            ).fetchone()
            if updated is not None:
                canonical_rows_updated += 1

        target_cities = target_cities_by_id[posting_id]
        if posting.cities != target_cities:
            updated_cities = conn.execute(
                cities_sql,
                {"posting_id": posting_id, "cities": target_cities},
            ).fetchone()
            if updated_cities is not None:
                city_lists_updated += 1

    return DedupCompanyResult(
        company_norm=company_norm,
        postings_scanned=len(postings),
        candidate_pairs_minhash=minhash_count,
        verified_pairs=len(verified),
        skipped_missing_embedding=skipped_missing,
        rejected_embedding=rejected_emb,
        rejected_title=rejected_title,
        canonical_rows_updated=canonical_rows_updated,
        city_lists_updated=city_lists_updated,
    )


def dedup_all(
    conn: Connection[TupleRow],
    *,
    dedup_config: DedupConfig | None = None,
    model_id: int | None = None,
) -> DedupRunSummary:
    """Deduplicate active postings across every company_norm in deterministic order."""
    limits = load_limits()
    active_dedup = limits.dedup if dedup_config is None else dedup_config
    active_model_id = limits.embedding.model_id if model_id is None else model_id

    companies = [str(row[0]) for row in conn.execute(get_query("list_active_dedup_companies", "dedup.sql")).fetchall()]
    summary = DedupRunSummary(
        companies_processed=0,
        postings_scanned=0,
        candidate_pairs_minhash=0,
        verified_pairs=0,
        skipped_missing_embedding=0,
        rejected_embedding=0,
        rejected_title=0,
        canonical_rows_updated=0,
        city_lists_updated=0,
    )
    for company_norm in companies:
        res = dedup_company(
            conn,
            company_norm=company_norm,
            dedup_config=active_dedup,
            model_id=active_model_id,
        )
        summary.companies_processed += 1
        summary.postings_scanned += res.postings_scanned
        summary.candidate_pairs_minhash += res.candidate_pairs_minhash
        summary.verified_pairs += res.verified_pairs
        summary.skipped_missing_embedding += res.skipped_missing_embedding
        summary.rejected_embedding += res.rejected_embedding
        summary.rejected_title += res.rejected_title
        summary.canonical_rows_updated += res.canonical_rows_updated
        summary.city_lists_updated += res.city_lists_updated
    return summary


def make_dedup_handler(
    *,
    dedup_config: DedupConfig | None = None,
    model_id: int | None = None,
) -> DedupHandler:
    """Create a queue worker handler for `dedup` jobs (scoped by company_norm, posting_id, or all)."""

    def _handle(conn: Connection[TupleRow], job: ClaimedJob) -> None:
        raw_company = job.payload.get("company_norm")
        if isinstance(raw_company, str) and raw_company.strip():
            dedup_company(
                conn,
                company_norm=raw_company.strip(),
                dedup_config=dedup_config,
                model_id=model_id,
            )
            return

        raw_posting_id = job.payload.get("posting_id")
        if raw_posting_id is not None:
            if isinstance(raw_posting_id, bool) or not isinstance(raw_posting_id, int) or raw_posting_id <= 0:
                raise ValueError(f"Dedup job payload 'posting_id' must be a positive int, got {raw_posting_id!r}")
            row = conn.execute(
                get_query("get_posting_company_norm", "dedup.sql"),
                {"posting_id": raw_posting_id},
            ).fetchone()
            if row is None:
                return
            dedup_company(
                conn,
                company_norm=str(row[0]),
                dedup_config=dedup_config,
                model_id=model_id,
            )
            return

        dedup_all(conn, dedup_config=dedup_config, model_id=model_id)

    return _handle


def write_candidate_pairs_csv(
    pairs: Sequence[CandidatePair],
    *,
    out_path: Path,
    sample: int = 50,
    seed: int = 1,
) -> tuple[int, int]:
    """Write up to `sample` deterministic candidate pairs to `out_path` for hand-checking."""
    if sample <= 0:
        raise ValueError("sample must be > 0")

    ordered = sorted(pairs, key=lambda item: (item.posting_id_a, item.posting_id_b))
    total = len(ordered)
    if total > sample:
        rng = np.random.default_rng(seed)
        chosen_indices = sorted(int(idx) for idx in rng.choice(total, size=sample, replace=False))
        selected = [ordered[idx] for idx in chosen_indices]
    else:
        selected = ordered

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(CANDIDATE_PAIR_CSV_FIELDS))
        writer.writeheader()
        for pair in selected:
            writer.writerow(
                {
                    "posting_id_a": pair.posting_id_a,
                    "posting_id_b": pair.posting_id_b,
                    "company_norm": pair.company_norm,
                    "title_a": pair.title_a,
                    "title_b": pair.title_b,
                    "location_a": pair.location_a or "",
                    "location_b": pair.location_b or "",
                    "url_a": pair.url_a,
                    "url_b": pair.url_b,
                    "minhash_jaccard": f"{pair.minhash_jaccard:.4f}",
                    "cosine_similarity": f"{pair.cosine_similarity:.4f}",
                    "is_duplicate": "",
                }
            )
    return len(selected), total


def _parse_bool_label(raw: str, *, column: str, row_num: int) -> bool:
    normalized = raw.strip().lower()
    if normalized in _TRUTHY_LABELS:
        return True
    if normalized in _FALSY_LABELS:
        return False
    raise ValueError(f"Invalid or missing boolean value in column '{column}' at CSV row {row_num}: {raw!r}")


def compute_dedup_precision(labels_path: Path) -> DedupPrecisionReport:
    """Compute deduplication precision from an author-labelled candidate pairs CSV."""
    if not labels_path.is_file():
        raise FileNotFoundError(
            f"Dedup labels file not found: {labels_path}. "
            "Run `jobmatch dedup pairs --sample 50 --out FILE` first; "
            "the author checks 50 pairs by hand and saves labels to eval/labels/dedup_pairs.csv."
        )

    with labels_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            raise ValueError(f"Dedup labels CSV has no header: {labels_path}")

        label_col = next(
            (name for name in ("is_duplicate", "label", "duplicate") if name in reader.fieldnames),
            None,
        )
        if label_col is None:
            raise ValueError(
                f"Dedup labels CSV {labels_path} must contain an 'is_duplicate' (or 'label'/'duplicate') column"
            )
        predicted_col = next(
            (name for name in ("predicted", "predicted_duplicate", "merged") if name in reader.fieldnames),
            None,
        )

        true_positives = 0
        false_positives = 0
        for row_num, row in enumerate(reader, start=2):
            if predicted_col is not None and (row.get(predicted_col) or "").strip() != "":
                predicted = _parse_bool_label(row[predicted_col], column=predicted_col, row_num=row_num)
                if not predicted:
                    continue
            is_dup = _parse_bool_label(row.get(label_col) or "", column=label_col, row_num=row_num)
            if is_dup:
                true_positives += 1
            else:
                false_positives += 1

    total = true_positives + false_positives
    if total == 0:
        raise ValueError(f"No labelled predicted-duplicate pairs found in {labels_path}")

    return DedupPrecisionReport(
        total_pairs=total,
        true_positives=true_positives,
        false_positives=false_positives,
        precision=true_positives / total,
    )
