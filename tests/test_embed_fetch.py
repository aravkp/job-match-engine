"""Tests for `jobmatch models fetch` and SHA-256 verification using fake HTTP downloads."""

from __future__ import annotations

import hashlib
from pathlib import Path

import httpx
import pytest
import respx
from pydantic import ValidationError
from typer.testing import CliRunner

from jobmatch.cli import app
from jobmatch.config import EmbeddingConfig, EmbeddingFilesConfig, EmbeddingFileSpec, LimitsConfig, load_limits
from jobmatch.embed.fetch import (
    ModelFilesMissingError,
    ModelIntegrityError,
    build_hf_resolve_url,
    fetch_embedding_models,
    verify_model_files,
)

runner = CliRunner()


def _make_fake_embedding_config(
    *,
    model_bytes: bytes,
    tokenizer_bytes: bytes,
    model_dir: Path,
) -> EmbeddingConfig:
    return EmbeddingConfig(
        model_id=1,
        name="synthetic-embedder",
        repository="example-org/synthetic-embedder",
        revision="0123456789abcdef0123456789abcdef01234567",
        local_dir=str(model_dir),
        dims=384,
        max_seq_length=512,
        doc_max_description_tokens=400,
        pooling="cls",
        normalize=True,
        query_prefix="Represent this sentence for searching relevant passages: ",
        doc_template="title | company | skills | first ~400 tokens of description",
        files=EmbeddingFilesConfig(
            model=EmbeddingFileSpec(
                path="onnx/model.onnx",
                sha256=hashlib.sha256(model_bytes).hexdigest(),
            ),
            tokenizer=EmbeddingFileSpec(
                path="tokenizer.json",
                sha256=hashlib.sha256(tokenizer_bytes).hexdigest(),
            ),
        ),
    )


def _patch_limits_embedding(monkeypatch: pytest.MonkeyPatch, fake_embedding: EmbeddingConfig) -> None:
    real_limits = load_limits()
    patched = LimitsConfig(
        llm=real_limits.llm,
        extraction=real_limits.extraction,
        agent=real_limits.agent,
        ingest=real_limits.ingest,
        retrieval=real_limits.retrieval,
        queue=real_limits.queue,
        embedding=fake_embedding,
    )
    monkeypatch.setattr("jobmatch.cli.load_limits", lambda: patched)


def test_cli_models_fetch_downloads_pinned_files_and_skips_when_cached(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    model_bytes = b"SYNTHETIC-ONNX-MODEL-BYTES"
    tokenizer_bytes = b'{"synthetic":"tokenizer"}'
    dest = tmp_path / "models" / "synthetic"
    fake_cfg = _make_fake_embedding_config(
        model_bytes=model_bytes,
        tokenizer_bytes=tokenizer_bytes,
        model_dir=dest,
    )
    _patch_limits_embedding(monkeypatch, fake_cfg)

    model_url = build_hf_resolve_url(fake_cfg.repository, fake_cfg.revision, fake_cfg.files.model.path)
    tok_url = build_hf_resolve_url(fake_cfg.repository, fake_cfg.revision, fake_cfg.files.tokenizer.path)

    with respx.mock(assert_all_called=True) as mock_router:
        model_route = mock_router.get(model_url).mock(return_value=httpx.Response(200, content=model_bytes))
        tok_route = mock_router.get(tok_url).mock(return_value=httpx.Response(200, content=tokenizer_bytes))

        first = runner.invoke(app, ["models", "fetch", "--dest", str(dest)])
        assert first.exit_code == 0, first.stdout
        assert "downloaded:" in first.stdout
        assert model_route.call_count == 1
        assert tok_route.call_count == 1

    model_file = dest / "onnx" / "model.onnx"
    tok_file = dest / "tokenizer.json"
    assert model_file.read_bytes() == model_bytes
    assert tok_file.read_bytes() == tokenizer_bytes
    assert verify_model_files(fake_cfg, model_dir=dest) == {
        "model": model_file.resolve(),
        "tokenizer": tok_file.resolve(),
    }

    # Second run finds verified local files and issues zero HTTP requests.
    with respx.mock(assert_all_called=False) as mock_router:
        second = runner.invoke(app, ["models", "fetch", "--dest", str(dest)])
        assert second.exit_code == 0, second.stdout
        assert "cached:" in second.stdout
        assert mock_router.calls.call_count == 0


def test_cli_models_fetch_refuses_sha256_mismatch_and_leaves_no_corrupt_file(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    expected_model = b"EXPECTED-ONNX-BYTES"
    tampered_model = b"TAMPERED-ONNX-BYTES"
    tokenizer_bytes = b'{"synthetic":"tokenizer"}'
    dest = tmp_path / "models" / "tampered"
    fake_cfg = _make_fake_embedding_config(
        model_bytes=expected_model,
        tokenizer_bytes=tokenizer_bytes,
        model_dir=dest,
    )
    _patch_limits_embedding(monkeypatch, fake_cfg)

    model_url = build_hf_resolve_url(fake_cfg.repository, fake_cfg.revision, fake_cfg.files.model.path)
    with respx.mock(assert_all_called=True) as mock_router:
        mock_router.get(model_url).mock(return_value=httpx.Response(200, content=tampered_model))
        result = runner.invoke(app, ["models", "fetch", "--dest", str(dest)])

    assert result.exit_code != 0
    assert "SHA-256 mismatch" in result.output
    assert not (dest / "onnx" / "model.onnx").exists()
    leftover_temps = list((dest / "onnx").glob(".download-*.tmp")) if (dest / "onnx").exists() else []
    assert leftover_temps == []


def test_verify_model_files_detects_missing_and_tampered_local_files(tmp_path: Path) -> None:
    model_bytes = b"VALID-MODEL"
    tokenizer_bytes = b"VALID-TOK"
    dest = tmp_path / "models" / "check"
    fake_cfg = _make_fake_embedding_config(
        model_bytes=model_bytes,
        tokenizer_bytes=tokenizer_bytes,
        model_dir=dest,
    )

    with pytest.raises(ModelFilesMissingError, match="jobmatch models fetch"):
        verify_model_files(fake_cfg, model_dir=dest)

    model_url = build_hf_resolve_url(fake_cfg.repository, fake_cfg.revision, fake_cfg.files.model.path)
    tok_url = build_hf_resolve_url(fake_cfg.repository, fake_cfg.revision, fake_cfg.files.tokenizer.path)
    with respx.mock() as mock_router:
        mock_router.get(model_url).mock(return_value=httpx.Response(200, content=model_bytes))
        mock_router.get(tok_url).mock(return_value=httpx.Response(200, content=tokenizer_bytes))
        fetch_embedding_models(fake_cfg, model_dir=dest, user_agent="test/1.0")

    (dest / "tokenizer.json").write_bytes(b"CORRUPTED")
    with pytest.raises(ModelIntegrityError, match="SHA-256 mismatch"):
        verify_model_files(fake_cfg, model_dir=dest)


def test_embedding_file_spec_rejects_traversal() -> None:
    with pytest.raises(ValidationError, match="must not contain"):
        EmbeddingFileSpec(path="../escape.onnx", sha256="a" * 64)
    with pytest.raises(ValidationError, match="relative POSIX path"):
        EmbeddingFileSpec(path="/etc/passwd", sha256="a" * 64)
