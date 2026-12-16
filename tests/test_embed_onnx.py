"""Tests for OnnxEncoder using the real pinned ONNX files (skipped if absent)."""

from __future__ import annotations

import numpy as np
import pytest

from jobmatch.config import load_limits
from jobmatch.embed.fetch import ModelFilesMissingError, resolve_model_dir, verify_model_files
from jobmatch.embed.onnx_encoder import OnnxEncoder
from jobmatch.embed.templates import format_document_text


def _real_model_skip_reason() -> str | None:
    limits = load_limits()
    try:
        verify_model_files(limits.embedding)
    except ModelFilesMissingError:
        model_dir = resolve_model_dir(limits.embedding)
        return f"Pinned ONNX model files missing in {model_dir}; run 'jobmatch models fetch'."
    return None


_SKIP_REASON = _real_model_skip_reason()


@pytest.fixture(scope="module")
def real_encoder() -> OnnxEncoder:
    if _SKIP_REASON is not None:
        pytest.skip(_SKIP_REASON)
    return OnnxEncoder()


@pytest.mark.real_model
def test_onnx_encoder_outputs_384d_unit_vectors_and_handles_empty(real_encoder: OnnxEncoder) -> None:
    empty = real_encoder.encode_documents([])
    assert empty.shape == (0, 384)
    assert empty.dtype == np.float32

    docs = [
        format_document_text(
            title="Backend Engineer",
            company="Examplecorp",
            skills=["python", "postgres"],
            description="Build distributed Python services backed by PostgreSQL.",
        ),
        format_document_text(
            title="Frontend Engineer",
            company="Acme Labs",
            skills=["typescript", "react"],
            description="Design accessible web interfaces with TypeScript.",
        ),
    ]
    vecs = real_encoder.encode_documents(docs, batch_size=1)
    assert vecs.shape == (2, 384)
    assert vecs.dtype == np.float32
    norms = np.linalg.norm(vecs, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-5)

    q_vec = real_encoder.encode_query("Python PostgreSQL backend engineer")
    assert q_vec.shape == (384,)
    assert q_vec.dtype == np.float32
    assert float(np.linalg.norm(q_vec)) == pytest.approx(1.0, abs=1e-5)


@pytest.mark.real_model
def test_onnx_encoder_semantic_similarity_related_closer_than_unrelated(real_encoder: OnnxEncoder) -> None:
    query = real_encoder.encode_query("Senior Python and PostgreSQL distributed systems engineer")
    related_doc = real_encoder.encode_document(
        format_document_text(
            title="Staff Backend Engineer",
            company="Examplecorp",
            skills=["python", "postgres", "kubernetes"],
            description="Build fault-tolerant Python microservices and high-throughput PostgreSQL pipelines.",
        )
    )
    unrelated_doc = real_encoder.encode_document(
        format_document_text(
            title="Executive Pastry Chef",
            company="Sunrise Bakery",
            skills=[],
            description="Prepare artisan sourdough loaves, croissants, and seasonal desserts before dawn.",
        )
    )

    sim_related = float(np.dot(query, related_doc))
    sim_unrelated = float(np.dot(query, unrelated_doc))
    assert sim_related > sim_unrelated + 0.15


@pytest.mark.real_model
def test_onnx_encoder_applies_query_prefix_to_queries_only(real_encoder: OnnxEncoder) -> None:
    text = "machine learning engineer in Bengaluru with PyTorch"
    doc_vec = real_encoder.encode_document(text)
    query_vec = real_encoder.encode_query(text)
    manually_prefixed_doc_vec = real_encoder.encode_document(real_encoder.config.query_prefix + text)

    # Query prefix is applied to queries (matching manually prefixed text) and NOT to documents.
    assert np.allclose(query_vec, manually_prefixed_doc_vec, atol=1e-6)
    assert not np.allclose(query_vec, doc_vec, atol=1e-3)


@pytest.mark.real_model
def test_onnx_encoder_truncates_long_inputs_to_max_seq_length(real_encoder: OnnxEncoder) -> None:
    long_text = "distributed postgres python systems " * 250
    vec = real_encoder.encode_document(long_text)
    assert vec.shape == (384,)
    assert float(np.linalg.norm(vec)) == pytest.approx(1.0, abs=1e-5)
