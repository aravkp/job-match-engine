"""Command-line interface for jobmatch."""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version

import typer

from jobmatch.config import load_config
from jobmatch.logging import configure_logging, log_event

app = typer.Typer(
    name="jobmatch",
    help="Hybrid job search and recommendation engine CLI.",
    no_args_is_help=True,
)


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
