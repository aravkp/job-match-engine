"""Command-line interface for jobmatch."""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Annotated

import httpx
import psycopg
import typer

from jobmatch.config import PROJECT_ROOT, load_config, load_limits
from jobmatch.embed.fetch import ModelIntegrityError, fetch_embedding_models
from jobmatch.ingest.dedup import (
    compute_dedup_precision,
    find_all_duplicate_pairs,
    write_candidate_pairs_csv,
)
from jobmatch.logging import configure_logging, log_event

DEFAULT_DEDUP_LABELS_PATH = PROJECT_ROOT / "eval" / "labels" / "dedup_pairs.csv"
EVAL_LABELS_DIR = PROJECT_ROOT / "eval" / "labels"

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
dedup_app = typer.Typer(
    name="dedup",
    help="Sample candidate duplicate pairs and measure deduplication precision.",
    no_args_is_help=True,
)
app.add_typer(models_app, name="models")
app.add_typer(dedup_app, name="dedup")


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


@dedup_app.command("pairs")
def dedup_pairs(
    out: Annotated[
        Path,
        typer.Option(
            "--out",
            help="Output CSV path (must be outside eval/labels/).",
        ),
    ],
    sample: Annotated[
        int,
        typer.Option(
            "--sample",
            min=1,
            help="Maximum number of candidate pairs to write for hand-checking.",
        ),
    ] = 50,
) -> None:
    """Write a deterministic sample of candidate duplicate pairs to CSV for hand-checking."""
    resolved_out = out.resolve()
    if resolved_out.is_relative_to(EVAL_LABELS_DIR.resolve()):
        typer.echo(
            f"Error: Refusing to write candidate pairs inside {EVAL_LABELS_DIR}: "
            "pass an --out path outside eval/labels/.",
            err=True,
        )
        raise typer.Exit(code=1)

    cfg = load_config()
    if not cfg.settings.database_url:
        typer.echo("Error: DATABASE_URL is required to read postings for dedup pairs.", err=True)
        raise typer.Exit(code=1)

    try:
        with psycopg.connect(cfg.settings.database_url) as conn:
            pairs = find_all_duplicate_pairs(
                conn,
                dedup_config=cfg.limits.dedup,
                model_id=cfg.limits.embedding.model_id,
            )
    except psycopg.Error as exc:
        typer.echo(f"Error: Database query failed: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    written, total = write_candidate_pairs_csv(
        pairs,
        out_path=out,
        sample=sample,
        seed=cfg.limits.dedup.seed,
    )
    typer.echo(f"Wrote {written} candidate dedup pairs (out of {total} total) to {out}")
    typer.echo(
        "Titles, locations and URLs are for checking only. Copy just "
        "posting_id_a, posting_id_b, is_duplicate into eval/labels/dedup_pairs.csv: "
        "the public repo holds ids and labels, never posting text."
    )


@dedup_app.command("precision")
def dedup_precision(
    labels: Annotated[
        Path | None,
        typer.Option(
            "--labels",
            help="Override path to the hand-labelled dedup pairs CSV.",
        ),
    ] = None,
) -> None:
    """Compute deduplication precision from eval/labels/dedup_pairs.csv."""
    target = DEFAULT_DEDUP_LABELS_PATH if labels is None else labels
    try:
        report = compute_dedup_precision(target)
    except (FileNotFoundError, ValueError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    typer.echo(
        f"precision={report.precision:.4f} "
        f"({report.true_positives}/{report.total_pairs} true duplicates, "
        f"{report.false_positives} false positives)"
    )
