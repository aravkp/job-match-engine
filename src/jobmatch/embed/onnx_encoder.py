"""CPU ONNX Runtime text encoder with pinned tokenizer, pooling, and L2 normalisation."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Protocol, cast

import numpy as np
import onnxruntime as ort
from numpy.typing import NDArray
from tokenizers import Padding, Tokenizer, Truncation

from jobmatch.config import EmbeddingConfig, PoolingMode, load_limits
from jobmatch.embed.fetch import verify_model_files
from jobmatch.embed.templates import format_query_text

_PAD_SYMBOL = "[PAD]"
_DEFAULT_BATCH_SIZE = 32


class TextEncoder(Protocol):
    """Protocol implemented by local ONNX and test-double text encoders."""

    @property
    def config(self) -> EmbeddingConfig: ...

    def encode_documents(
        self, texts: Sequence[str], *, batch_size: int = _DEFAULT_BATCH_SIZE
    ) -> NDArray[np.float32]: ...

    def encode_queries(
        self, queries: Sequence[str], *, batch_size: int = _DEFAULT_BATCH_SIZE
    ) -> NDArray[np.float32]: ...

    def encode_document(self, text: str) -> NDArray[np.float32]: ...

    def encode_query(self, query: str) -> NDArray[np.float32]: ...


def _pool_embeddings(
    token_embeddings: NDArray[np.float32],
    attention_mask: NDArray[np.int64],
    pooling: PoolingMode,
) -> NDArray[np.float32]:
    if pooling == "cls":
        return np.asarray(token_embeddings[:, 0, :], dtype=np.float32)
    if pooling == "mean":
        mask = attention_mask[:, :, np.newaxis].astype(np.float32)
        summed = np.sum(token_embeddings * mask, axis=1)
        counts = np.maximum(np.sum(mask, axis=1), np.float32(1e-12))
        return np.asarray(summed / counts, dtype=np.float32)
    raise ValueError(f"Unsupported pooling mode: {pooling!r}")


def _l2_normalize(vectors: NDArray[np.float32]) -> NDArray[np.float32]:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    safe_norms = np.maximum(norms, np.float32(1e-12))
    return np.asarray(vectors / safe_norms, dtype=np.float32)


class OnnxEncoder:
    """CPU-only ONNX Runtime + tokenizers encoder configured from config/limits.yaml."""

    def __init__(
        self,
        config: EmbeddingConfig | None = None,
        *,
        model_dir: Path | None = None,
        verify_sha256: bool = True,
    ) -> None:
        self._config = load_limits().embedding if config is None else config
        paths = verify_model_files(self._config, model_dir=model_dir, verify_sha256=verify_sha256)

        tokenizer = Tokenizer.from_file(str(paths["tokenizer"]))
        compiled_probe = tokenizer.compile()
        pad_id = compiled_probe.token_to_id(_PAD_SYMBOL)
        tokenizer.truncation = Truncation(max_length=self._config.max_seq_length)
        tokenizer.padding = Padding(
            pad_id=0 if pad_id is None else pad_id,
            pad_type_id=0,
            pad_token=_PAD_SYMBOL,
        )
        self._tokenizer = tokenizer.compile()

        self._session = ort.InferenceSession(str(paths["model"]), providers=["CPUExecutionProvider"])
        self._input_names: frozenset[str] = frozenset(str(inp.name) for inp in self._session.get_inputs())
        if "input_ids" not in self._input_names or "attention_mask" not in self._input_names:
            raise ValueError(
                f"Unexpected ONNX model inputs {sorted(self._input_names)}; expected 'input_ids' and 'attention_mask'"
            )

    @property
    def config(self) -> EmbeddingConfig:
        """Return the embedding model configuration used by this encoder."""
        return self._config

    @property
    def dims(self) -> int:
        """Return the output vector dimensionality."""
        return self._config.dims

    def _encode_raw(self, texts: Sequence[str], *, batch_size: int) -> NDArray[np.float32]:
        if batch_size <= 0:
            raise ValueError("batch_size must be > 0")
        if not texts:
            return np.empty((0, self._config.dims), dtype=np.float32)

        chunks: list[NDArray[np.float32]] = []
        for start in range(0, len(texts), batch_size):
            batch = list(texts[start : start + batch_size])
            encodings = self._tokenizer.encode_batch(batch)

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
                raise RuntimeError("ONNX InferenceSession returned no outputs")
            token_embeddings = np.asarray(raw_outputs[0], dtype=np.float32)
            if token_embeddings.ndim != 3:
                raise ValueError(f"Expected 3D token embeddings from ONNX model, got shape {token_embeddings.shape}")

            pooled = _pool_embeddings(token_embeddings, attention_mask, self._config.pooling)
            if pooled.shape != (len(batch), self._config.dims):
                raise ValueError(f"Expected pooled shape ({len(batch)}, {self._config.dims}), got {pooled.shape}")
            if self._config.normalize:
                pooled = _l2_normalize(pooled)
            chunks.append(pooled)

        return np.vstack(chunks).astype(np.float32, copy=False)

    def encode_documents(self, texts: Sequence[str], *, batch_size: int = _DEFAULT_BATCH_SIZE) -> NDArray[np.float32]:
        """Encode posting/document texts without applying the query prefix."""
        return self._encode_raw(texts, batch_size=batch_size)

    def encode_queries(self, queries: Sequence[str], *, batch_size: int = _DEFAULT_BATCH_SIZE) -> NDArray[np.float32]:
        """Encode search queries with the configured query-only prefix applied."""
        prefixed = [format_query_text(query, query_prefix=self._config.query_prefix) for query in queries]
        return self._encode_raw(prefixed, batch_size=batch_size)

    def encode_document(self, text: str) -> NDArray[np.float32]:
        """Encode a single document string into a 1-D float32 vector."""
        return np.asarray(self.encode_documents([text], batch_size=1)[0], dtype=np.float32)

    def encode_query(self, query: str) -> NDArray[np.float32]:
        """Encode a single query string (with query prefix) into a 1-D float32 vector."""
        return np.asarray(self.encode_queries([query], batch_size=1)[0], dtype=np.float32)
