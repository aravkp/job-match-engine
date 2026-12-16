"""Command-line interface for jobmatch."""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Annotated

import httpx
import psycopg
import typer

from jobmatch.config import PROJECT_ROOT, load_boards, load_config, load_limits
from jobmatch.db.pool import create_pool
from jobmatch.embed.fetch import ModelIntegrityError, fetch_embedding_models
from jobmatch.ingest.boards import check_boards
from jobmatch.ingest.dedup import (
    compute_dedup_precision,
    find_all_duplicate_pairs,
    write_candidate_pairs_csv,
)
from jobmatch.ingest.fixtures import open_fixture_http_client, resolve_boards_for_ingest
from jobmatch.ingest.seed import seed_dev_database
from jobmatch.logging import configure_logging, log_event
from jobmatch.queue.schedule import trigger_ingest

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
boards_app = typer.Typer(
    name="boards",
    help="Inspect and validate configured job boards.",
    no_args_is_help=True,
)
dev_app = typer.Typer(
    name="dev",
    help="Developer helpers for local testing and UI previews.",
    no_args_is_help=True,
)
app.add_typer(models_app, name="models")
app.add_typer(dedup_app, name="dedup")
app.add_typer(boards_app, name="boards")
app.add_typer(dev_app, name="dev")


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


@app.command("ingest")
def ingest_command(
    fixtures: Annotated[
        Path | None,
        typer.Option(
            "--fixtures",
            help="Replay saved HTTP fixture responses from DIR instead of making live HTTP calls.",
        ),
    ] = None,
    boards: Annotated[
        Path | None,
        typer.Option(
            "--boards",
            help="Override path to boards.yaml (defaults to <fixtures>/boards.yaml or config/boards.yaml).",
        ),
    ] = None,
) -> None:
    """Run one end-to-end ingestion pass: fetch, normalise, upsert, expire, dedup, lexeme_df, and cleanup."""
    cfg = load_config()
    configure_logging(cfg.settings.log_level)
    if not cfg.settings.database_url:
        typer.echo("Error: DATABASE_URL is required for `jobmatch ingest`.", err=True)
        raise typer.Exit(code=1)

    try:
        resolved_boards = resolve_boards_for_ingest(boards_path=boards, fixtures_dir=fixtures)
    except (FileNotFoundError, ValueError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    pool = create_pool(cfg.settings.database_url, min_size=1, max_size=4)
    try:
        if fixtures is not None:
            try:
                with open_fixture_http_client(fixtures, ingest_config=cfg.limits.ingest) as client:
                    result = trigger_ingest(
                        pool,
                        boards=resolved_boards,
                        client=client,
                        ingest_config=cfg.limits.ingest,
                    )
            except FileNotFoundError as exc:
                typer.echo(f"Error: {exc}", err=True)
                raise typer.Exit(code=1) from exc
        else:
            result = trigger_ingest(
                pool,
                boards=resolved_boards,
                ingest_config=cfg.limits.ingest,
            )
    except psycopg.Error as exc:
        typer.echo(f"Error: Database ingest failed: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    finally:
        pool.close(timeout=2.0)

    for report in result.reports:
        line = (
            f"board={report.board.board_key} status={report.run.status} "
            f"fetched={report.run.fetched} inserted={report.run.inserted} "
            f"changed={report.run.changed} expired={report.run.expired} "
            f"expiry_skipped={report.run.expiry_skipped} reactivated={report.reactivated} "
            f"queued={report.jobs_enqueued}"
        )
        if report.run.error:
            line += f" error={report.run.error}"
        typer.echo(line)

    dedup_merged = result.dedup_summary.canonical_rows_updated if result.dedup_summary is not None else 0
    typer.echo(
        f"summary: status={result.status} boards={result.boards_attempted} "
        f"ok={result.boards_succeeded} partial={result.boards_partial} failed={result.boards_failed} "
        f"inserted={result.inserted_total} changed={result.changed_total} expired={result.expired_total} "
        f"queued={result.jobs_enqueued_total} dedup_merged={dedup_merged} "
        f"lexeme_df={result.lexeme_df_count} expired_embeddings_deleted={result.expired_embeddings_deleted}"
    )

    if result.status == "failed":
        raise typer.Exit(code=1)


@boards_app.command("check")
def boards_check(
    boards: Annotated[
        Path | None,
        typer.Option(
            "--boards",
            help="Override path to boards.yaml (defaults to config/boards.yaml).",
        ),
    ] = None,
) -> None:
    """Call each configured board once and report dead tokens and posting counts."""
    cfg = load_config()
    configure_logging(cfg.settings.log_level)
    try:
        loaded_boards = load_boards(boards)
    except (FileNotFoundError, ValueError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    report = check_boards(loaded_boards, ingest_config=cfg.limits.ingest)
    for item in report.results:
        if item.status == "live":
            typer.echo(f"OK {item.board_key} ({item.name}): {item.posting_count} postings")
        elif item.status == "dead":
            typer.echo(f"DEAD {item.board_key} ({item.name}): status={item.status_code} ({item.error})")
        elif item.status == "disabled":
            typer.echo(f"DISABLED {item.board_key} ({item.name})")
        else:
            typer.echo(f"ERROR {item.board_key} ({item.name}): {item.error}")

    typer.echo(
        f"summary: live={report.live_count} dead={report.dead_count} "
        f"error={report.error_count} disabled={report.disabled_count} "
        f"total_postings={report.total_postings}"
    )
    if not report.ok:
        raise typer.Exit(code=1)


@dev_app.command("seed")
def dev_seed(
    n: Annotated[
        int,
        typer.Option(
            "--n",
            min=1,
            help="Number of made-up postings to insert.",
        ),
    ] = 500,
    if_empty: Annotated[
        bool,
        typer.Option(
            "--if-empty",
            help="Skip seeding when the postings table already contains rows.",
        ),
    ] = False,
) -> None:
    """Insert made-up postings, mark the database as synthetic, and run extraction + embedding."""
    cfg = load_config()
    configure_logging(cfg.settings.log_level)
    if not cfg.settings.database_url:
        typer.echo("Error: DATABASE_URL is required for `jobmatch dev seed`.", err=True)
        raise typer.Exit(code=1)

    pool = create_pool(cfg.settings.database_url, min_size=1, max_size=4)
    try:
        res = seed_dev_database(pool, n=n, if_empty=if_empty)
    except (psycopg.Error, ValueError, RuntimeError) as exc:
        typer.echo(f"Error: Dev seed failed: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    finally:
        pool.close(timeout=2.0)

    if res.skipped:
        typer.echo(f"Skipped dev seed: database already holds {res.existing_postings} postings.")
        return

    typer.echo(
        f"Seeded made-up data: inserted={res.inserted} changed={res.changed} "
        f"extracted={res.extracted} embedded={res.embedded} "
        f"encoder={res.encoder_mode} lexeme_df={res.lexeme_df_count}"
    )
