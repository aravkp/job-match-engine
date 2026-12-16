"""Local ONNX embedding encoder, document templates, model fetcher, and worker handler."""

from jobmatch.embed.fetch import (
    FetchedFile,
    FetchResult,
    ModelFilesMissingError,
    ModelIntegrityError,
    fetch_embedding_models,
    resolve_model_dir,
    sha256_file,
    verify_model_files,
)
from jobmatch.embed.handler import (
    EmbedPostingResult,
    compute_embedding_content_hash,
    embed_posting,
    ensure_embedding_model,
    format_halfvec_literal,
    make_embed_handler,
)
from jobmatch.embed.onnx_encoder import OnnxEncoder, TextEncoder
from jobmatch.embed.templates import (
    DEFAULT_MAX_DESCRIPTION_TOKENS,
    DOC_TEMPLATE,
    format_document_text,
    format_query_text,
    truncate_description,
)

__all__ = [
    "DEFAULT_MAX_DESCRIPTION_TOKENS",
    "DOC_TEMPLATE",
    "EmbedPostingResult",
    "FetchResult",
    "FetchedFile",
    "ModelFilesMissingError",
    "ModelIntegrityError",
    "OnnxEncoder",
    "TextEncoder",
    "compute_embedding_content_hash",
    "embed_posting",
    "ensure_embedding_model",
    "fetch_embedding_models",
    "format_document_text",
    "format_halfvec_literal",
    "format_query_text",
    "make_embed_handler",
    "resolve_model_dir",
    "sha256_file",
    "truncate_description",
    "verify_model_files",
]
