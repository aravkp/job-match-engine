"""Feedback recording and embedding-shift personalisation (PRD 6.4; no LLM)."""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Literal
from uuid import UUID

import numpy as np
from numpy.typing import NDArray
from psycopg import Connection
from psycopg.rows import TupleRow

from jobmatch.config import EmbeddingConfig, FeedbackConfig, load_limits
from jobmatch.db.sql import get_query
from jobmatch.embed.fetch import ModelFilesMissingError, ModelIntegrityError
from jobmatch.embed.handler import ensure_embedding_model, format_halfvec_literal
from jobmatch.embed.onnx_encoder import TextEncoder
from jobmatch.models.profile import Profile
from jobmatch.profile.to_query import profile_to_query

FeedbackKind = Literal["click", "save", "dismiss", "apply", "unsave"]
PostingFeedbackState = Literal["saved", "dismissed", "applied"]

_NORM_EPS = 1e-12


@dataclass(frozen=True)
class FeedbackSets:
    """Resolved positive and negative posting IDs and UI state from chronological feedback events."""

    positive_ids: list[int]
    negative_ids: list[int]
    state_by_posting: dict[int, PostingFeedbackState]


@dataclass(frozen=True)
class RecordedFeedback:
    """Result of persisting a feedback event and refreshing any stored adjusted embedding."""

    id: int
    posting_id: int
    kind: FeedbackKind
    search_id: UUID | None
    rank: int | None
    created_at: datetime
    embedding_updated: bool


def l2_normalize(vector: Sequence[float] | NDArray[np.float32] | NDArray[np.float64]) -> NDArray[np.float32]:
    """Return an L2-normalized float32 1-D vector, raising on empty, non-finite, or zero vectors."""
    arr = np.asarray(vector, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError(f"Expected non-empty 1-D vector, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Vector contains non-finite values")
    norm = float(np.linalg.norm(arr))
    if not math.isfinite(norm) or norm <= _NORM_EPS:
        raise ValueError("Cannot normalize a zero-norm vector")
    return (arr / norm).astype(np.float32)


def compute_adjusted_embedding(
    base_embedding: Sequence[float] | NDArray[np.float32] | NDArray[np.float64],
    *,
    positive_embeddings: Sequence[Sequence[float] | NDArray[np.float32] | NDArray[np.float64]] = (),
    negative_embeddings: Sequence[Sequence[float] | NDArray[np.float32] | NDArray[np.float64]] = (),
    positive_weight: float | None = None,
    negative_weight: float | None = None,
) -> NDArray[np.float32]:
    """Compute `normalise(base + w_pos * mean(saved, applied) - w_neg * mean(dismissed))`."""
    if positive_weight is None or negative_weight is None:
        cfg = load_limits().feedback
        w_pos = cfg.positive_weight if positive_weight is None else positive_weight
        w_neg = cfg.negative_weight if negative_weight is None else negative_weight
    else:
        w_pos = positive_weight
        w_neg = negative_weight

    if w_pos < 0.0 or not math.isfinite(w_pos):
        raise ValueError(f"positive_weight must be finite and >= 0, got {w_pos!r}")
    if w_neg < 0.0 or not math.isfinite(w_neg):
        raise ValueError(f"negative_weight must be finite and >= 0, got {w_neg!r}")

    base = np.asarray(base_embedding, dtype=np.float64)
    if base.ndim != 1 or base.size == 0 or not np.all(np.isfinite(base)):
        raise ValueError("base_embedding must be a non-empty finite 1-D vector")
    if float(np.linalg.norm(base)) <= _NORM_EPS:
        raise ValueError("base_embedding must have non-zero norm")

    adjusted = base.copy()

    if positive_embeddings:
        pos_arr = np.asarray(positive_embeddings, dtype=np.float64)
        if pos_arr.ndim != 2 or pos_arr.shape[1] != base.shape[0] or not np.all(np.isfinite(pos_arr)):
            raise ValueError(
                f"positive_embeddings must have shape (N, {base.shape[0]}) with finite values, got {pos_arr.shape}"
            )
        adjusted += w_pos * np.mean(pos_arr, axis=0)

    if negative_embeddings:
        neg_arr = np.asarray(negative_embeddings, dtype=np.float64)
        if neg_arr.ndim != 2 or neg_arr.shape[1] != base.shape[0] or not np.all(np.isfinite(neg_arr)):
            raise ValueError(
                f"negative_embeddings must have shape (N, {base.shape[0]}) with finite values, got {neg_arr.shape}"
            )
        adjusted -= w_neg * np.mean(neg_arr, axis=0)

    norm = float(np.linalg.norm(adjusted))
    if not math.isfinite(norm) or norm <= _NORM_EPS:
        return l2_normalize(base)
    return (adjusted / norm).astype(np.float32)


def resolve_feedback_sets(events: Iterable[tuple[int, str]]) -> FeedbackSets:
    """Resolve chronological `(posting_id, kind)` events into positive/negative sets and UI states."""
    saved: set[int] = set()
    applied: set[int] = set()
    dismissed: set[int] = set()

    for posting_id, kind in events:
        pid = int(posting_id)
        if kind == "save":
            saved.add(pid)
            dismissed.discard(pid)
        elif kind == "unsave":
            saved.discard(pid)
        elif kind == "apply":
            applied.add(pid)
            dismissed.discard(pid)
        elif kind == "dismiss":
            dismissed.add(pid)
            saved.discard(pid)
            applied.discard(pid)
        elif kind == "click":
            continue
        else:
            raise ValueError(f"Unsupported feedback kind: {kind!r}")

    positive_set = saved | applied
    state_by_posting: dict[int, PostingFeedbackState] = {}
    for pid in dismissed:
        state_by_posting[pid] = "dismissed"
    for pid in saved:
        state_by_posting[pid] = "saved"
    for pid in applied:
        state_by_posting[pid] = "applied"

    return FeedbackSets(
        positive_ids=sorted(positive_set),
        negative_ids=sorted(dismissed),
        state_by_posting=state_by_posting,
    )


def get_user_feedback_states(
    conn: Connection[TupleRow],
    *,
    user_id: UUID,
    posting_ids: Sequence[int],
) -> dict[int, PostingFeedbackState]:
    """Return the current UI feedback state ('saved' | 'dismissed' | 'applied') for the given postings."""
    if not posting_ids:
        return {}
    rows = conn.execute(
        get_query("list_user_feedback_events_for_postings", "feedback.sql"),
        {"user_id": user_id, "posting_ids": [int(pid) for pid in posting_ids]},
    ).fetchall()
    return resolve_feedback_sets((int(row[0]), str(row[1])) for row in rows).state_by_posting


def _fetch_posting_embeddings_map(
    conn: Connection[TupleRow],
    *,
    model_id: int,
    posting_ids: Sequence[int],
) -> dict[int, NDArray[np.float32]]:
    if not posting_ids:
        return {}
    rows = conn.execute(
        get_query("get_posting_embeddings_for_ids", "feedback.sql"),
        {"model_id": model_id, "posting_ids": [int(pid) for pid in posting_ids]},
    ).fetchall()
    out: dict[int, NDArray[np.float32]] = {}
    for row in rows:
        pid = int(row[0])
        vec_raw = row[1]
        if vec_raw is None:
            continue
        arr = np.asarray(vec_raw, dtype=np.float32)
        if arr.ndim == 1 and arr.size > 0 and np.all(np.isfinite(arr)):
            out[pid] = arr
    return out


def recompute_profile_adjusted_embedding(
    conn: Connection[TupleRow],
    *,
    user_id: UUID,
    base_embedding: Sequence[float] | NDArray[np.float32],
    model_id: int,
    feedback_config: FeedbackConfig | None = None,
) -> NDArray[np.float32]:
    """Recompute and persist `profiles.adjusted_embedding` from `base_embedding` and `feedback_events`."""
    fb_cfg = load_limits().feedback if feedback_config is None else feedback_config
    event_rows = conn.execute(
        get_query("list_user_feedback_events", "feedback.sql"),
        {"user_id": user_id},
    ).fetchall()
    sets = resolve_feedback_sets((int(row[0]), str(row[1])) for row in event_rows)

    all_ids = sorted(set(sets.positive_ids) | set(sets.negative_ids))
    emb_map = _fetch_posting_embeddings_map(conn, model_id=model_id, posting_ids=all_ids)
    pos_vecs = [emb_map[pid] for pid in sets.positive_ids if pid in emb_map]
    neg_vecs = [emb_map[pid] for pid in sets.negative_ids if pid in emb_map]

    adjusted = compute_adjusted_embedding(
        base_embedding,
        positive_embeddings=pos_vecs,
        negative_embeddings=neg_vecs,
        positive_weight=fb_cfg.positive_weight,
        negative_weight=fb_cfg.negative_weight,
    )
    conn.execute(
        get_query("update_profile_embeddings", "feedback.sql"),
        {
            "user_id": user_id,
            "model_id": model_id,
            "base_embedding": format_halfvec_literal(base_embedding),
            "adjusted_embedding": format_halfvec_literal(adjusted),
        },
    )
    return adjusted


def resolve_profile_query_vector(
    conn: Connection[TupleRow],
    *,
    user_id: UUID,
    profile: Profile,
    encoder: TextEncoder | None = None,
    embedding_config: EmbeddingConfig | None = None,
    feedback_config: FeedbackConfig | None = None,
) -> tuple[NDArray[np.float32] | None, bool]:
    """Return the user's current feedback-shifted profile embedding, computing & persisting it if needed.

    Returns `(vector, updated)` where `vector` is `None` only when no stored embedding exists and the
    encoder is unavailable (callers fall back gracefully to full-text search).
    """
    limits = load_limits()
    emb_cfg = (
        encoder.config if encoder is not None else (limits.embedding if embedding_config is None else embedding_config)
    )
    fb_cfg = limits.feedback if feedback_config is None else feedback_config

    row = conn.execute(
        get_query("get_profile_with_embeddings", "feedback.sql"),
        {"user_id": user_id},
    ).fetchone()
    if row is None:
        return None, False

    stored_model_id = int(row[1]) if row[1] is not None else None
    stored_base = row[2]
    stored_adjusted = row[3]

    if stored_model_id == emb_cfg.model_id and stored_base is not None:
        base_arr = np.asarray(stored_base, dtype=np.float32)
        if stored_adjusted is not None:
            adj_arr = np.asarray(stored_adjusted, dtype=np.float32)
            if adj_arr.ndim == 1 and adj_arr.size == emb_cfg.dims and np.all(np.isfinite(adj_arr)):
                return adj_arr, False
        adjusted = recompute_profile_adjusted_embedding(
            conn,
            user_id=user_id,
            base_embedding=base_arr,
            model_id=emb_cfg.model_id,
            feedback_config=fb_cfg,
        )
        return adjusted, True

    if encoder is None:
        return None, False

    query_text = profile_to_query(profile)
    try:
        base_arr = encoder.encode_query(query_text)
    except (ModelFilesMissingError, ModelIntegrityError, OSError, RuntimeError, ValueError):
        return None, False

    model_id = ensure_embedding_model(conn, emb_cfg)
    adjusted = recompute_profile_adjusted_embedding(
        conn,
        user_id=user_id,
        base_embedding=base_arr,
        model_id=model_id,
        feedback_config=fb_cfg,
    )
    return adjusted, True


def refresh_profile_embeddings_after_feedback(
    conn: Connection[TupleRow],
    *,
    user_id: UUID,
    kind: FeedbackKind,
    encoder: TextEncoder | None = None,
    embedding_config: EmbeddingConfig | None = None,
    feedback_config: FeedbackConfig | None = None,
) -> bool:
    """Recompute `profiles.adjusted_embedding` when the user has a saved profile."""
    limits = load_limits()
    emb_cfg = (
        encoder.config if encoder is not None else (limits.embedding if embedding_config is None else embedding_config)
    )
    fb_cfg = limits.feedback if feedback_config is None else feedback_config

    row = conn.execute(
        get_query("get_profile_with_embeddings", "feedback.sql"),
        {"user_id": user_id},
    ).fetchone()
    if row is None or row[0] is None:
        return False

    profile = Profile.model_validate(row[0])
    try:
        query_text = profile_to_query(profile)
    except ValueError:
        return False

    stored_model_id = int(row[1]) if row[1] is not None else None
    stored_base = row[2]
    stored_adjusted = row[3]

    if stored_model_id == emb_cfg.model_id and stored_base is not None:
        if kind == "click" and stored_adjusted is not None:
            return False
        base_arr = np.asarray(stored_base, dtype=np.float32)
        recompute_profile_adjusted_embedding(
            conn,
            user_id=user_id,
            base_embedding=base_arr,
            model_id=emb_cfg.model_id,
            feedback_config=fb_cfg,
        )
        return True

    if encoder is None:
        return False

    try:
        base_arr = encoder.encode_query(query_text)
    except (ModelFilesMissingError, ModelIntegrityError, OSError, RuntimeError, ValueError):
        return False

    model_id = ensure_embedding_model(conn, emb_cfg)
    recompute_profile_adjusted_embedding(
        conn,
        user_id=user_id,
        base_embedding=base_arr,
        model_id=model_id,
        feedback_config=fb_cfg,
    )
    return True


def record_feedback_event(
    conn: Connection[TupleRow],
    *,
    user_id: UUID,
    posting_id: int,
    kind: FeedbackKind,
    search_id: UUID | None = None,
    rank: int | None = None,
    encoder: TextEncoder | None = None,
    embedding_config: EmbeddingConfig | None = None,
    feedback_config: FeedbackConfig | None = None,
    created_at: datetime | None = None,
) -> RecordedFeedback:
    """Persist one feedback event and update `profiles.adjusted_embedding` when applicable."""
    row = conn.execute(
        get_query("insert_feedback_event", "feedback.sql"),
        {
            "user_id": user_id,
            "posting_id": posting_id,
            "search_id": search_id,
            "kind": kind,
            "rank": rank,
            "created_at": created_at,
        },
    ).fetchone()
    if row is None:
        raise RuntimeError("insert_feedback_event returned no row")

    event_id = int(row[0])
    stored_created_at = row[1]
    if not isinstance(stored_created_at, datetime):
        raise TypeError(f"Expected datetime for created_at, got {type(stored_created_at).__name__}")

    embedding_updated = refresh_profile_embeddings_after_feedback(
        conn,
        user_id=user_id,
        kind=kind,
        encoder=encoder,
        embedding_config=embedding_config,
        feedback_config=feedback_config,
    )

    return RecordedFeedback(
        id=event_id,
        posting_id=posting_id,
        kind=kind,
        search_id=search_id,
        rank=rank,
        created_at=stored_created_at,
        embedding_updated=embedding_updated,
    )
