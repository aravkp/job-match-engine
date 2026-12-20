"""Download and SHA-256 verification for pinned Hugging Face ONNX model files."""

from __future__ import annotations

import hashlib
import os
import tempfile
from pathlib import Path
from typing import Literal, Protocol

import httpx
from pydantic import BaseModel, ConfigDict, Field

from jobmatch.config import PROJECT_ROOT, EmbeddingFilesConfig, EmbeddingFileSpec, load_limits

HUGGINGFACE_BASE_URL = "https://huggingface.co"
_DOWNLOAD_CHUNK_BYTES = 1024 * 1024
_DEFAULT_TIMEOUT = httpx.Timeout(connect=15.0, read=120.0, write=30.0, pool=15.0)


class ModelFilesMissingError(FileNotFoundError):
    """Raised when pinned local model files are missing."""


class ModelIntegrityError(ValueError):
    """Raised when a local or downloaded model file fails SHA-256 verification."""


class FetchedFile(BaseModel):
    """Status of one pinned model file after fetch/verification."""

    model_config = ConfigDict(extra="forbid")

    key: str = Field(min_length=1)
    relative_path: str = Field(min_length=1)
    local_path: Path
    sha256: str = Field(min_length=64, max_length=64)
    size_bytes: int = Field(ge=0)
    status: Literal["downloaded", "cached"]


class FetchResult(BaseModel):
    """Summary of fetching all pinned files for an embedding model."""

    model_config = ConfigDict(extra="forbid")

    repository: str
    revision: str
    model_dir: Path
    files: list[FetchedFile]


class PinnedModelConfig(Protocol):
    """Protocol shared by pinned ONNX embedding and reranker model configs."""

    @property
    def repository(self) -> str: ...

    @property
    def revision(self) -> str: ...

    @property
    def local_dir(self) -> str: ...

    @property
    def files(self) -> EmbeddingFilesConfig: ...


def resolve_model_dir(config: PinnedModelConfig, *, model_dir: Path | None = None) -> Path:
    """Resolve the local directory where pinned files for `config` are stored."""
    if model_dir is not None:
        return model_dir.resolve()
    raw = Path(config.local_dir)
    if raw.is_absolute():
        return raw.resolve()
    return (PROJECT_ROOT / raw).resolve()


def resolve_pinned_path(model_dir: Path, relative_path: str) -> Path:
    """Resolve a pinned relative path inside `model_dir`, rejecting path traversal."""
    root = model_dir.resolve()
    candidate = (root / relative_path).resolve()
    if not candidate.is_relative_to(root):
        raise ValueError(f"Pinned file path escapes model directory: {relative_path!r}")
    return candidate


def sha256_file(path: Path) -> str:
    """Compute the lowercase hexadecimal SHA-256 digest of a local file."""
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest().lower()


def _pinned_specs(config: PinnedModelConfig) -> tuple[tuple[str, EmbeddingFileSpec], ...]:
    return (
        ("model", config.files.model),
        ("tokenizer", config.files.tokenizer),
    )


def verify_model_files(
    config: PinnedModelConfig,
    *,
    model_dir: Path | None = None,
    verify_sha256: bool = True,
) -> dict[str, Path]:
    """Verify pinned model and tokenizer files exist locally and match SHA-256 digests."""
    resolved_dir = resolve_model_dir(config, model_dir=model_dir)
    resolved_paths: dict[str, Path] = {}

    for key, spec in _pinned_specs(config):
        target = resolve_pinned_path(resolved_dir, spec.path)
        if not target.is_file():
            raise ModelFilesMissingError(
                f"Missing pinned model file '{target}'. Run 'jobmatch models fetch' (or 'make models') first."
            )
        if verify_sha256:
            actual = sha256_file(target)
            if actual != spec.sha256:
                raise ModelIntegrityError(
                    f"SHA-256 mismatch for local file '{target}': expected {spec.sha256}, got {actual}"
                )
        resolved_paths[key] = target

    return resolved_paths


def build_hf_resolve_url(repository: str, revision: str, relative_path: str) -> str:
    """Build the Hugging Face Hub resolve URL for a pinned repository revision and file path."""
    repo = repository.strip("/")
    rev = revision.strip("/")
    rel = relative_path.lstrip("/")
    return f"{HUGGINGFACE_BASE_URL}/{repo}/resolve/{rev}/{rel}"


def _download_and_verify(
    client: httpx.Client,
    *,
    url: str,
    target_path: Path,
    expected_sha256: str,
) -> int:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".download-", suffix=".tmp", dir=str(target_path.parent))
    tmp_path = Path(tmp_name)
    digest = hashlib.sha256()
    size_bytes = 0
    try:
        with os.fdopen(fd, "wb") as handle, client.stream("GET", url) as response:
            response.raise_for_status()
            for chunk in response.iter_bytes(chunk_size=_DOWNLOAD_CHUNK_BYTES):
                if not chunk:
                    continue
                handle.write(chunk)
                digest.update(chunk)
                size_bytes += len(chunk)
        actual_sha256 = digest.hexdigest().lower()
        if actual_sha256 != expected_sha256.lower():
            raise ModelIntegrityError(
                f"SHA-256 mismatch downloading '{url}': expected {expected_sha256}, got {actual_sha256}"
            )
        os.replace(tmp_path, target_path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return size_bytes


def fetch_embedding_models(
    config: PinnedModelConfig | None = None,
    *,
    model_dir: Path | None = None,
    client: httpx.Client | None = None,
    user_agent: str | None = None,
    force: bool = False,
) -> FetchResult:
    """Download pinned ONNX model files from Hugging Face and verify SHA-256 digests."""
    limits = load_limits() if config is None or user_agent is None else None
    active_config: PinnedModelConfig
    if config is None:
        if limits is None:
            raise RuntimeError("Embedding config could not be loaded")
        active_config = limits.embedding
    else:
        active_config = config

    resolved_dir = resolve_model_dir(active_config, model_dir=model_dir)
    ua = user_agent
    if ua is None:
        contact = limits.ingest.user_agent_contact if limits is not None else ""
        ua = f"jobmatch/0.1.0 ({contact})" if contact else "jobmatch/0.1.0"

    owns_client = client is None
    active_client = (
        httpx.Client(
            follow_redirects=True,
            timeout=_DEFAULT_TIMEOUT,
            headers={"User-Agent": ua},
        )
        if client is None
        else client
    )

    fetched: list[FetchedFile] = []
    try:
        for key, spec in _pinned_specs(active_config):
            target = resolve_pinned_path(resolved_dir, spec.path)
            if not force and target.is_file():
                existing_sha = sha256_file(target)
                if existing_sha == spec.sha256:
                    fetched.append(
                        FetchedFile(
                            key=key,
                            relative_path=spec.path,
                            local_path=target,
                            sha256=existing_sha,
                            size_bytes=target.stat().st_size,
                            status="cached",
                        )
                    )
                    continue

            url = build_hf_resolve_url(active_config.repository, active_config.revision, spec.path)
            size_bytes = _download_and_verify(
                active_client,
                url=url,
                target_path=target,
                expected_sha256=spec.sha256,
            )
            fetched.append(
                FetchedFile(
                    key=key,
                    relative_path=spec.path,
                    local_path=target,
                    sha256=spec.sha256,
                    size_bytes=size_bytes,
                    status="downloaded",
                )
            )
    finally:
        if owns_client:
            active_client.close()

    return FetchResult(
        repository=active_config.repository,
        revision=active_config.revision,
        model_dir=resolved_dir,
        files=fetched,
    )
