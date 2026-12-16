"""Command-line interface for jobmatch."""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Annotated

import httpx
import typer

from jobmatch.config import load_config, load_limits
from jobmatch.embed.fetch import ModelIntegrityError, fetch_embedding_models
from jobmatch.logging import configure_logging, log_event

app = typer.Typer(
    name="jobmatch",
    help="Hybrid job search and recommendation engine CLI.",
    no_args_is_help=True,
)
models_app = typer.Typer(
    name="models",
    help="Manage pinned local model files.",
    no_args_is_help=True,
)
app.add_typer(models_app, name="models")


@app.callback()
def main() -> None:
    """Job match engine command-line tools."""


@app.command("version")
def show_version() -> None:
    """Print the installed package version."""
    try:
        pkg_version = version("jobmatch")
    except PackageNotFoundError:
        pkg_version = "0.1.0"
    typer.echo(pkg_version)


@app.command("check-config")
def check_config() -> None:
    """Validate config/limits.yaml and environment settings."""
    cfg = load_config()
    configure_logging(cfg.settings.log_level)
    log_event(
        "config.validated",
        default_model=cfg.limits.llm.default_model,
        gemini_tier=cfg.settings.gemini_tier,
    )
    typer.echo(f"OK (default_model={cfg.limits.llm.default_model}, tier={cfg.settings.gemini_tier})")


@models_app.command("fetch")
def fetch_models(
    dest: Annotated[
        Path | None,
        typer.Option(
            "--dest",
            help="Override target directory for the pinned model files.",
        ),
    ] = None,
    force: Annotated[
        bool,
        typer.Option(
            "--force",
            help="Re-download files even if they already exist with matching SHA-256 digests.",
        ),
    ] = False,
) -> None:
    """Download pinned ONNX model files from Hugging Face and verify SHA-256 checksums."""
    limits = load_limits()
    try:
        result = fetch_embedding_models(
            limits.embedding,
            model_dir=dest,
            user_agent=f"jobmatch/0.1.0 ({limits.ingest.user_agent_contact})",
            force=force,
        )
    except (ModelIntegrityError, httpx.HTTPError, ValueError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    for item in result.files:
        typer.echo(f"{item.status}: {item.local_path} ({item.size_bytes} bytes, sha256={item.sha256[:12]}...)")
