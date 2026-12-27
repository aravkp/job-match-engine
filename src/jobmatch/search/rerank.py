"""Cross-encoder ONNX reranker with time budget, document token cap, and no-op fallback."""

from __future__ import annotations

import math
import threading
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Protocol, cast

import numpy as np
import onnxruntime as ort
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field
from tokenizers import CompiledTokenizer, Padding, Tokenizer, Truncation

from jobmatch.config import RerankModelConfig, RetrievalConfig, load_limits
from jobmatch.embed.fetch import verify_model_files
from jobmatch.embed.templates import truncate_description

_PAD_SYMBOL = "[PAD]"
RERANK_TIMEOUT_FLAG = "rerank_timeout"
RERANK_BUSY_FLAG = "rerank_busy"
RERANK_UNAVAILABLE_FLAG = "rerank_unavailable"


class RerankCandidate(BaseModel):
    """Input candidate passed from RRF fusion to the rerank stage."""

    model_config = ConfigDict(extra="forbid")

    posting_id: int = Field(gt=0)
    rrf_score: float
    rrf_rank: int = Field(ge=1)
    doc_text: str = ""


class RerankOutput(BaseModel):
    """Single candidate returned by a Reranker implementation."""

    model_config = ConfigDict(extra="forbid")

    posting_id: int = Field(gt=0)
    score: float | None = None


class Reranker(Protocol):
    """Protocol implemented by rerankers."""

    def rerank(
        self,
        query: str,
        candidates: Sequence[RerankCandidate],
        *,
        timeout_ms: int,
    ) -> tuple[list[RerankOutput], list[str]]: ...


PairScorer = Callable[[str, Sequence[str]], Sequence[float]]


def format_rerank_document_text(
    *,
    title: str,
    company: str,
    location: str | None = None,
    skills: Sequence[str] = (),
    description: str = "",
    max_tokens: int = 256,
) -> str:
    """Format a candidate posting for cross-encoder scoring and cap at `max_tokens`."""
    if max_tokens <= 0:
        raise ValueError("max_tokens must be > 0")
    clean_title = " ".join(title.split())
    clean_company = " ".join(company.split())
    clean_location = " ".join(location.split()) if location else ""
    clean_skills = ", ".join(s for s in (" ".join(sk.split()) for sk in skills) if s)
    desc_excerpt = truncate_description(description, max_tokens=max_tokens)

    parts = [part for part in (clean_title, clean_company, clean_location, clean_skills, desc_excerpt) if part]
    combined = " | ".join(parts)
    return truncate_description(combined, max_tokens=max_tokens)


class NoopReranker:
    """No-op reranker preserving fused order with no degraded flags."""

    def rerank(
        self,
        query: str,
        candidates: Sequence[RerankCandidate],
        *,
        timeout_ms: int,
    ) -> tuple[list[RerankOutput], list[str]]:
        del query, timeout_ms
        return (
            [RerankOutput(posting_id=c.posting_id, score=None) for c in candidates],
            [],
        )


def _fused_order_outputs(candidates: Sequence[RerankCandidate]) -> list[RerankOutput]:
    return [RerankOutput(posting_id=c.posting_id, score=None) for c in candidates]


class OnnxReranker:
    """CPU-only ONNX cross-encoder reranker enforcing token caps and a wall-clock timeout."""

    def __init__(
        self,
        config: RerankModelConfig | None = None,
        *,
        retrieval_config: RetrievalConfig | None = None,
        model_dir: Path | None = None,
        verify_sha256: bool = True,
        scorer: PairScorer | None = None,
        clock: Callable[[], float] = time.perf_counter,
        doc_tokens: int | None = None,
        batch_size: int | None = None,
    ) -> None:
        limits = load_limits() if (config is None or retrieval_config is None) else None
        if config is not None:
            self._config: RerankModelConfig | None = config
        elif limits is not None:
            self._config = limits.rerank
        else:
            self._config = None

        if retrieval_config is not None:
            active_retrieval = retrieval_config
        elif limits is not None:
            active_retrieval = limits.retrieval
        else:
            raise ValueError("retrieval_config could not be loaded")

        effective_doc_tokens = active_retrieval.rerank_doc_tokens if doc_tokens is None else doc_tokens
        if effective_doc_tokens <= 0:
            raise ValueError("doc_tokens must be > 0")
        self._doc_tokens = effective_doc_tokens

        if batch_size is not None:
            effective_batch = batch_size
        elif self._config is not None:
            effective_batch = self._config.batch_size
        else:
            effective_batch = 8
        if effective_batch <= 0:
            raise ValueError("batch_size must be > 0")
        self._batch_size = effective_batch

        self._clock = clock
        self._busy = threading.Lock()
        self._scorer = scorer
        self._compiled_tokenizer: CompiledTokenizer | None = None
        self._session: ort.InferenceSession | None = None
        self._input_names: frozenset[str] = frozenset()

        if self._scorer is None:
            if self._config is None:
                raise ValueError("rerank model configuration is missing from config/limits.yaml")
            paths = verify_model_files(self._config, model_dir=model_dir, verify_sha256=verify_sha256)

            tokenizer = Tokenizer.from_file(str(paths["tokenizer"]))
            compiled_probe = tokenizer.compile()
            pad_id = compiled_probe.token_to_id(_PAD_SYMBOL)
            tokenizer.truncation = Truncation(
                max_length=self._config.max_seq_length,
                strategy="only_second",
            )
            tokenizer.padding = Padding(
                pad_id=0 if pad_id is None else pad_id,
                pad_type_id=0,
                pad_token=_PAD_SYMBOL,
            )
            self._compiled_tokenizer = tokenizer.compile()
            self._session = ort.InferenceSession(str(paths["model"]), providers=["CPUExecutionProvider"])
            self._input_names = frozenset(str(inp.name) for inp in self._session.get_inputs())
            if "input_ids" not in self._input_names or "attention_mask" not in self._input_names:
                raise ValueError(
                    f"Unexpected ONNX reranker inputs {sorted(self._input_names)}; "
                    "expected 'input_ids' and 'attention_mask'"
                )

    @property
    def config(self) -> RerankModelConfig | None:
        """Return the pinned reranker model configuration, if available."""
        return self._config

    @property
    def doc_tokens(self) -> int:
        """Return the maximum number of tokens kept per candidate document."""
        return self._doc_tokens

    def _score_onnx_batch(self, query: str, docs: Sequence[str]) -> list[float]:
        if self._compiled_tokenizer is None or self._session is None:
            raise RuntimeError("ONNX reranker session is not initialized")

        pairs = [(query, doc) for doc in docs]
        encodings = self._compiled_tokenizer.encode_batch(pairs)

        input_ids = np.asarray([enc.ids for enc in encodings], dtype=np.int64)
        attention_mask = np.asarray([enc.attention_mask for enc in encodings], dtype=np.int64)
        ort_inputs: dict[str, NDArray[np.int64]] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
        }
        if "token_type_ids" in self._input_names:
            ort_inputs["token_type_ids"] = np.asarray([enc.type_ids for enc in encodings], dtype=np.int64)

        raw_outputs = cast(list[object], self._session.run(None, ort_inputs))
        if not raw_outputs:
            raise RuntimeError("ONNX reranker InferenceSession returned no outputs")
        logits = np.asarray(raw_outputs[0], dtype=np.float32)
        if logits.ndim == 2 and logits.shape == (len(docs), 1):
            flat = logits[:, 0]
        elif logits.ndim == 1 and logits.shape == (len(docs),):
            flat = logits
        else:
            raise ValueError(f"Expected reranker logits shape ({len(docs)}, 1) or ({len(docs)},), got {logits.shape}")
        return [float(val) for val in flat]

    def _score_batch(self, query: str, docs: Sequence[str]) -> list[float]:
        if self._scorer is not None:
            scores = [float(s) for s in self._scorer(query, docs)]
        else:
            scores = self._score_onnx_batch(query, docs)
        if len(scores) != len(docs):
            raise ValueError(f"Reranker scorer returned {len(scores)} scores for {len(docs)} documents")
        for score in scores:
            if not math.isfinite(score):
                raise ValueError(f"Reranker produced non-finite score: {score!r}")
        return scores

    def rerank(
        self,
        query: str,
        candidates: Sequence[RerankCandidate],
        *,
        timeout_ms: int,
    ) -> tuple[list[RerankOutput], list[str]]:
        """Score candidates against `query`; return fused order on timeout or when busy.

        No batch starts after `timeout_ms`. If the last batch ends a little late, its scores are still used: the
        time is already spent, so dropping a finished ranking would only make the answer worse.

        One rerank already uses every core, so two at once would both run out of time. A call that arrives while
        another is running keeps the fused order straight away instead of waiting.
        """
        if timeout_ms <= 0:
            raise ValueError("timeout_ms must be > 0")
        if not candidates:
            return [], []

        clean_query = " ".join(query.split())
        if not clean_query:
            return _fused_order_outputs(candidates), []

        if not self._busy.acquire(blocking=False):
            return _fused_order_outputs(candidates), [RERANK_BUSY_FLAG]
        try:
            return self._rerank_exclusive(clean_query, candidates, timeout_ms=timeout_ms)
        finally:
            self._busy.release()

    def _rerank_exclusive(
        self,
        clean_query: str,
        candidates: Sequence[RerankCandidate],
        *,
        timeout_ms: int,
    ) -> tuple[list[RerankOutput], list[str]]:
        truncated_docs = [
            truncate_description(c.doc_text, max_tokens=self._doc_tokens) if c.doc_text.strip() else ""
            for c in candidates
        ]

        deadline = self._clock() + (timeout_ms / 1000.0)
        scored: list[tuple[float, RerankCandidate]] = []

        for start in range(0, len(candidates), self._batch_size):
            if self._clock() > deadline:
                return _fused_order_outputs(candidates), [RERANK_TIMEOUT_FLAG]

            batch_candidates = candidates[start : start + self._batch_size]
            batch_docs = truncated_docs[start : start + self._batch_size]
            batch_scores = self._score_batch(clean_query, batch_docs)
            for candidate, score in zip(batch_candidates, batch_scores, strict=True):
                scored.append((score, candidate))

        scored.sort(key=lambda item: (-item[0], item[1].posting_id))
        return (
            [RerankOutput(posting_id=candidate.posting_id, score=score) for score, candidate in scored],
            [],
        )
