"""Command-line interface for jobmatch."""

from __future__ import annotations

import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Annotated, Literal

import httpx
import psycopg
import typer

from jobmatch.config import PROJECT_ROOT, load_boards, load_config, load_limits
from jobmatch.db.pool import create_pool
from jobmatch.embed.fetch import ModelIntegrityError, PinnedModelConfig, fetch_embedding_models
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
eval_app = typer.Typer(
    name="eval",
    help="Offline corpus snapshot, blind pooling, and judged@10 coverage commands.",
    no_args_is_help=True,
)
app.add_typer(models_app, name="models")
app.add_typer(dedup_app, name="dedup")
app.add_typer(boards_app, name="boards")
app.add_typer(dev_app, name="dev")
app.add_typer(eval_app, name="eval")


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
    configs: list[PinnedModelConfig] = [limits.embedding]
    if dest is None and limits.rerank is not None:
        configs.append(limits.rerank)
    user_agent = f"jobmatch/0.1.0 ({limits.ingest.user_agent_contact})"
    try:
        results = [
            fetch_embedding_models(
                model_cfg,
                model_dir=dest,
                user_agent=user_agent,
                force=force,
            )
            for model_cfg in configs
        ]
    except (ModelIntegrityError, httpx.HTTPError, ValueError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    for result in results:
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


def _ensure_project_root_on_path() -> None:
    root_str = str(PROJECT_ROOT)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)


@eval_app.command("snapshot")
def eval_snapshot(
    out: Annotated[
        Path | None,
        typer.Option("--out", help="Output Parquet path (defaults to eval/private/corpus.parquet)."),
    ] = None,
    manifest: Annotated[
        Path | None,
        typer.Option("--manifest", help="Output manifest JSON path (defaults to eval/snapshot_manifest.json)."),
    ] = None,
    model_id: Annotated[
        int | None,
        typer.Option("--model-id", min=1, help="Embedding model_id to export (defaults to config/limits.yaml)."),
    ] = None,
    database_url: Annotated[
        str | None,
        typer.Option("--database-url", help="Override DATABASE_URL to export from."),
    ] = None,
) -> None:
    """Export all active canonical postings to a private Parquet snapshot and public SHA-256 manifest."""
    _ensure_project_root_on_path()
    from eval.snapshot import (
        DEFAULT_SNAPSHOT_MANIFEST_PATH,
        DEFAULT_SNAPSHOT_PARQUET_PATH,
        export_snapshot,
    )

    cfg = load_config()
    configure_logging(cfg.settings.log_level)
    resolved_db_url = database_url if database_url is not None else cfg.settings.database_url
    if not resolved_db_url:
        typer.echo("Error: DATABASE_URL is required for `jobmatch eval snapshot`.", err=True)
        raise typer.Exit(code=1)

    parquet_path = DEFAULT_SNAPSHOT_PARQUET_PATH if out is None else out
    manifest_path = DEFAULT_SNAPSHOT_MANIFEST_PATH if manifest is None else manifest

    try:
        with psycopg.connect(resolved_db_url) as conn:
            exported = export_snapshot(
                conn,
                parquet_path=parquet_path,
                manifest_path=manifest_path,
                model_id=model_id,
            )
    except (psycopg.Error, ValueError) as exc:
        typer.echo(f"Error: Snapshot export failed: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    typer.echo(
        f"Snapshot exported: postings={exported.posting_count} embedded={exported.embedded_count} "
        f"models={exported.model_ids} sha256={exported.parquet_sha256[:12]}... "
        f"parquet={parquet_path} manifest={manifest_path}"
    )


@eval_app.command("pool")
def eval_pool(
    queries: Annotated[
        Path | None,
        typer.Option("--queries", help="Path to eval queries YAML (defaults to eval/queries.yaml)."),
    ] = None,
    snapshot: Annotated[
        Path | None,
        typer.Option("--snapshot", help="Path to snapshot Parquet (defaults to eval/private/corpus.parquet)."),
    ] = None,
    manifest: Annotated[
        Path | None,
        typer.Option("--manifest", help="Path to snapshot manifest (defaults to eval/snapshot_manifest.json)."),
    ] = None,
    out: Annotated[
        Path | None,
        typer.Option("--out", help="Output blind pool JSONL path (defaults to eval/private/pool.jsonl)."),
    ] = None,
    seed: Annotated[
        int,
        typer.Option("--seed", help="Random seed for hybrid 11-50 sampling and blind pool shuffling."),
    ] = 42,
    split: Annotated[
        Literal["dev", "test", "all"],
        typer.Option("--split", help="Query split to pool (dev, test, or all)."),
    ] = "all",
    database_url: Annotated[
        str | None,
        typer.Option("--database-url", help="Postgres server URL used only to create an isolated temporary eval DB."),
    ] = None,
) -> None:
    """Build blind deduplicated, shuffled labelling pools from a verified corpus snapshot."""
    _ensure_project_root_on_path()
    from eval.pool import (
        DEFAULT_POOL_PATH,
        DEFAULT_QUERIES_PATH,
        MissingQueriesError,
        build_pools,
        load_queries,
    )
    from eval.snapshot import (
        DEFAULT_SNAPSHOT_MANIFEST_PATH,
        DEFAULT_SNAPSHOT_PARQUET_PATH,
        SnapshotIntegrityError,
    )

    queries_path = DEFAULT_QUERIES_PATH if queries is None else queries
    try:
        load_queries(queries_path, split=split)
    except (MissingQueriesError, ValueError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc

    cfg = load_config()
    configure_logging(cfg.settings.log_level)
    resolved_db_url = database_url if database_url is not None else cfg.settings.database_url
    if not resolved_db_url:
        typer.echo(
            "Error: DATABASE_URL (or --database-url) is required to host the temporary eval database.",
            err=True,
        )
        raise typer.Exit(code=1)

    try:
        summary = build_pools(
            server_database_url=resolved_db_url,
            queries_path=queries_path,
            parquet_path=DEFAULT_SNAPSHOT_PARQUET_PATH if snapshot is None else snapshot,
            manifest_path=DEFAULT_SNAPSHOT_MANIFEST_PATH if manifest is None else manifest,
            out_path=DEFAULT_POOL_PATH if out is None else out,
            seed=seed,
            split=split,
        )
    except (MissingQueriesError, FileNotFoundError, SnapshotIntegrityError, psycopg.Error, ValueError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc

    typer.echo(
        f"Built blind pool: queries={summary.query_count} pairs={summary.total_pairs} "
        f"seed={summary.seed} out={summary.out_path}"
    )


@eval_app.command("unjudged")
def eval_unjudged(
    system: Annotated[
        str | None,
        typer.Option("--system", help="System name (e.g. postgres_fulltext, bm25, vector, hybrid). Omit for all."),
    ] = None,
    queries: Annotated[
        Path | None,
        typer.Option("--queries", help="Path to eval queries YAML (defaults to eval/queries.yaml)."),
    ] = None,
    qrels: Annotated[
        Path | None,
        typer.Option("--qrels", help="Path to qrels CSV (defaults to eval/qrels.csv)."),
    ] = None,
    snapshot: Annotated[
        Path | None,
        typer.Option("--snapshot", help="Path to snapshot Parquet (defaults to eval/private/corpus.parquet)."),
    ] = None,
    manifest: Annotated[
        Path | None,
        typer.Option("--manifest", help="Path to snapshot manifest (defaults to eval/snapshot_manifest.json)."),
    ] = None,
    split: Annotated[
        Literal["dev", "test", "all"],
        typer.Option("--split", help="Query split to evaluate coverage on (defaults to dev)."),
    ] = "dev",
    out: Annotated[
        Path | None,
        typer.Option("--out", help="Optional JSONL path to write unjudged (query_id, posting_id) pairs."),
    ] = None,
    min_judged: Annotated[
        float | None,
        typer.Option("--min-judged", min=0.0, max=1.0, help="Fail if any system judged@10 is below this threshold."),
    ] = None,
    database_url: Annotated[
        str | None,
        typer.Option("--database-url", help="Postgres server URL used only to create an isolated temporary eval DB."),
    ] = None,
) -> None:
    """List unjudged top-10 postings for `--system` and report judged@10 coverage per system."""
    _ensure_project_root_on_path()
    from eval.pool import (
        DEFAULT_QRELS_PATH,
        DEFAULT_QUERIES_PATH,
        RETRIEVAL_SYSTEMS,
        MissingQrelsError,
        MissingQueriesError,
        PoolEntry,
        compute_judged_at_10,
        load_qrels,
        load_queries,
        write_pool_file,
    )
    from eval.snapshot import (
        DEFAULT_SNAPSHOT_MANIFEST_PATH,
        DEFAULT_SNAPSHOT_PARQUET_PATH,
        SnapshotIntegrityError,
    )

    queries_path = DEFAULT_QUERIES_PATH if queries is None else queries
    qrels_path = DEFAULT_QRELS_PATH if qrels is None else qrels
    try:
        load_queries(queries_path, split=split)
        load_qrels(qrels_path)
    except (MissingQueriesError, MissingQrelsError, ValueError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc

    cfg = load_config()
    configure_logging(cfg.settings.log_level)
    resolved_db_url = database_url if database_url is not None else cfg.settings.database_url
    if not resolved_db_url:
        typer.echo(
            "Error: DATABASE_URL (or --database-url) is required to host the temporary eval database.",
            err=True,
        )
        raise typer.Exit(code=1)

    target_systems = (system,) if system is not None else RETRIEVAL_SYSTEMS
    try:
        reports = compute_judged_at_10(
            server_database_url=resolved_db_url,
            queries_path=queries_path,
            qrels_path=qrels_path,
            parquet_path=DEFAULT_SNAPSHOT_PARQUET_PATH if snapshot is None else snapshot,
            manifest_path=DEFAULT_SNAPSHOT_MANIFEST_PATH if manifest is None else manifest,
            systems=target_systems,
            split=split,
        )
    except (
        MissingQueriesError,
        MissingQrelsError,
        FileNotFoundError,
        SnapshotIntegrityError,
        psycopg.Error,
        ValueError,
    ) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc

    all_unjudged: list[PoolEntry] = []
    seen_pairs: set[tuple[str, int]] = set()
    below_threshold: list[str] = []

    for sys_name, report in reports.items():
        typer.echo(
            f"system={sys_name} split={report.split} judged@10={report.judged_at_10:.4f} "
            f"({report.total_judged}/{report.total_top10}) unjudged={len(report.unjudged)}"
        )
        if system is not None:
            for entry in report.unjudged:
                typer.echo(f"{entry.query_id}\t{entry.posting_id}")
        for entry in report.unjudged:
            key = (entry.query_id, entry.posting_id)
            if key not in seen_pairs:
                seen_pairs.add(key)
                all_unjudged.append(entry)
        if min_judged is not None and report.judged_at_10 < min_judged:
            below_threshold.append(f"{sys_name} ({report.judged_at_10:.4f} < {min_judged:.2f})")

    if out is not None:
        write_pool_file(all_unjudged, out)
        typer.echo(f"Wrote {len(all_unjudged)} unjudged pairs to {out}")

    if below_threshold:
        typer.echo(f"label these postings: judged@10 below threshold for {', '.join(below_threshold)}", err=True)
        raise typer.Exit(code=1)


@eval_app.command("baseline")
def eval_baseline(
    out: Annotated[
        Path | None,
        typer.Option("--out", help="Output baseline JSON path (defaults to eval/baseline.json)."),
    ] = None,
    from_results: Annotated[
        Path | None,
        typer.Option(
            "--from-results",
            help="Build baseline from an existing dev retrieval JSON instead of running DB.",
        ),
    ] = None,
    reason: Annotated[
        str | None,
        typer.Option("--reason", help="Short reason recorded inside the baseline JSON."),
    ] = None,
    smoke: Annotated[
        bool,
        typer.Option("--smoke", help="Build a SYNTHETIC smoke baseline (never allowed for eval/baseline.json)."),
    ] = False,
    queries: Annotated[
        Path | None,
        typer.Option("--queries", help="Path to eval queries YAML (defaults to eval/queries.yaml)."),
    ] = None,
    qrels: Annotated[
        Path | None,
        typer.Option("--qrels", help="Path to eval qrels CSV (defaults to eval/qrels.csv)."),
    ] = None,
    snapshot: Annotated[
        Path | None,
        typer.Option("--snapshot", help="Path to snapshot Parquet (defaults to eval/private/corpus.parquet)."),
    ] = None,
    manifest: Annotated[
        Path | None,
        typer.Option("--manifest", help="Path to snapshot manifest (defaults to eval/snapshot_manifest.json)."),
    ] = None,
    database_url: Annotated[
        str | None,
        typer.Option("--database-url", help="Postgres server URL used only to create an isolated temporary eval DB."),
    ] = None,
    require_no_llm: Annotated[
        bool,
        typer.Option("--require-no-llm", help="Fail if any LLM or agent module is present in sys.modules."),
    ] = False,
) -> None:
    """Write a dev-split retrieval baseline JSON for the CI gate (author helper)."""
    _ensure_project_root_on_path()
    import json
    import tempfile

    from eval.gate import DEFAULT_BASELINE_PATH, build_baseline_from_result, write_baseline_file
    from eval.pool import (
        DEFAULT_QRELS_PATH,
        DEFAULT_QUERIES_PATH,
        RETRIEVAL_SYSTEMS,
        MissingQrelsError,
        MissingQueriesError,
    )
    from eval.retrieval import RetrievalEvalResult, assert_no_llm_imported, run_retrieval_eval
    from eval.snapshot import (
        DEFAULT_SNAPSHOT_MANIFEST_PATH,
        DEFAULT_SNAPSHOT_PARQUET_PATH,
        SnapshotIntegrityError,
    )

    if require_no_llm:
        assert_no_llm_imported()
    out_path = DEFAULT_BASELINE_PATH if out is None else out
    if smoke and out_path.resolve() == DEFAULT_BASELINE_PATH.resolve():
        typer.echo("Error: --smoke cannot overwrite eval/baseline.json.", err=True)
        raise typer.Exit(code=2)
    if smoke and from_results is not None:
        typer.echo("Error: --smoke cannot be combined with --from-results.", err=True)
        raise typer.Exit(code=2)

    cfg = load_config()
    configure_logging(cfg.settings.log_level)

    try:
        if from_results is not None:
            if not from_results.is_file():
                raise FileNotFoundError(f"Results file not found: {from_results}")
            eval_result = RetrievalEvalResult.model_validate(json.loads(from_results.read_text(encoding="utf-8")))
        else:
            resolved_db_url = database_url if database_url is not None else cfg.settings.database_url
            if not resolved_db_url:
                raise ValueError("DATABASE_URL (or --database-url) is required to host the temporary eval database.")
            if smoke:
                from tests.fixtures.eval_smoke.generate import SMOKE_DIR, build_smoke_snapshot

                with tempfile.TemporaryDirectory(prefix="jm-smoke-baseline-") as tmp_dir_str:
                    parquet_path, manifest_path, _ = build_smoke_snapshot(Path(tmp_dir_str) / "snap")
                    eval_result = run_retrieval_eval(
                        server_database_url=resolved_db_url,
                        queries_path=SMOKE_DIR / "queries.yaml" if queries is None else queries,
                        qrels_path=SMOKE_DIR / "qrels.csv" if qrels is None else qrels,
                        parquet_path=parquet_path,
                        manifest_path=manifest_path,
                        split="dev",
                        systems=RETRIEVAL_SYSTEMS,
                        block_network=True,
                        enforce_no_llm=require_no_llm,
                    )
            else:
                eval_result = run_retrieval_eval(
                    server_database_url=resolved_db_url,
                    queries_path=DEFAULT_QUERIES_PATH if queries is None else queries,
                    qrels_path=DEFAULT_QRELS_PATH if qrels is None else qrels,
                    parquet_path=DEFAULT_SNAPSHOT_PARQUET_PATH if snapshot is None else snapshot,
                    manifest_path=DEFAULT_SNAPSHOT_MANIFEST_PATH if manifest is None else manifest,
                    split="dev",
                    systems=RETRIEVAL_SYSTEMS,
                    block_network=True,
                    enforce_no_llm=require_no_llm,
                )

        baseline = build_baseline_from_result(eval_result, reason=reason, limits=cfg.limits)
        write_baseline_file(baseline, out_path)
    except (
        MissingQueriesError,
        MissingQrelsError,
        FileNotFoundError,
        SnapshotIntegrityError,
        psycopg.Error,
        ValueError,
    ) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    prefix = "[SYNTHETIC] " if baseline.is_synthetic else ""
    typer.echo(
        f"{prefix}Baseline written: path={out_path} split={baseline.split} "
        f"queries={baseline.query_count} prod={baseline.production_system} "
        f"first_stage={baseline.first_stage_system}"
    )


@eval_app.command("gate")
def eval_gate(
    smoke: Annotated[
        bool,
        typer.Option("--smoke", help="Run the smoke gate against tests/fixtures/eval_smoke/baseline.json."),
    ] = False,
    baseline: Annotated[
        Path | None,
        typer.Option("--baseline", help="Baseline JSON path."),
    ] = None,
    queries: Annotated[
        Path | None,
        typer.Option("--queries", help="Path to eval queries YAML."),
    ] = None,
    qrels: Annotated[
        Path | None,
        typer.Option("--qrels", help="Path to eval qrels CSV."),
    ] = None,
    snapshot: Annotated[
        Path | None,
        typer.Option("--snapshot", help="Path to snapshot Parquet."),
    ] = None,
    manifest: Annotated[
        Path | None,
        typer.Option("--manifest", help="Path to snapshot manifest JSON."),
    ] = None,
    results_in: Annotated[
        Path | None,
        typer.Option("--results-in", help="Optional precomputed dev retrieval results JSON."),
    ] = None,
    out: Annotated[
        Path | None,
        typer.Option("--out", help="Optional path to write GateResult JSON."),
    ] = None,
    database_url: Annotated[
        str | None,
        typer.Option("--database-url", help="Postgres server URL used only to create an isolated temporary eval DB."),
    ] = None,
    require_no_llm: Annotated[
        bool,
        typer.Option("--require-no-llm", help="Fail if any LLM or agent module is present in sys.modules."),
    ] = False,
) -> None:
    """Run the dev-split retrieval CI gate (smoke or full)."""
    _ensure_project_root_on_path()
    from eval.gate import main as gate_main

    argv: list[str] = []
    if require_no_llm:
        argv.append("--require-no-llm")
    if smoke:
        argv.append("--smoke")
    if baseline is not None:
        argv.extend(["--baseline", str(baseline)])
    if queries is not None:
        argv.extend(["--queries", str(queries)])
    if qrels is not None:
        argv.extend(["--qrels", str(qrels)])
    if snapshot is not None:
        argv.extend(["--snapshot", str(snapshot)])
    if manifest is not None:
        argv.extend(["--manifest", str(manifest)])
    if results_in is not None:
        argv.extend(["--results-in", str(results_in)])
    if out is not None:
        argv.extend(["--out", str(out)])
    if database_url is not None:
        argv.extend(["--database-url", database_url])

    code = gate_main(argv)
    if code != 0:
        raise typer.Exit(code=code)


@eval_app.command("extraction")
def eval_extraction(
    labels: Annotated[
        Path | None,
        typer.Option(
            "--labels",
            help="Path to hand-labelled extraction JSONL (defaults to eval/labels/extraction.jsonl).",
        ),
    ] = None,
    snapshot: Annotated[
        Path | None,
        typer.Option("--snapshot", help="Path to snapshot Parquet (defaults to eval/private/corpus.parquet)."),
    ] = None,
    manifest: Annotated[
        Path | None,
        typer.Option("--manifest", help="Path to snapshot manifest (defaults to eval/snapshot_manifest.json)."),
    ] = None,
    postings: Annotated[
        Path | None,
        typer.Option("--postings", help="Optional JSONL postings file instead of corpus snapshot."),
    ] = None,
    out: Annotated[
        Path | None,
        typer.Option("--out", help="Output JSON path (defaults to eval/results/extraction.json)."),
    ] = None,
    database_url: Annotated[
        str | None,
        typer.Option("--database-url", help="Postgres URL hosting llm_cache."),
    ] = None,
    model: Annotated[
        str | None,
        typer.Option("--model", help="Override LLM model name from config/limits.yaml."),
    ] = None,
    cache_only: Annotated[
        bool,
        typer.Option("--cache-only", help="Require all LLM results to come from cached output."),
    ] = False,
) -> None:
    """Run extraction eval comparing rules, LLM (1/req), and LLM (8/req)."""
    _ensure_project_root_on_path()
    from eval.extraction import main as extraction_main

    argv: list[str] = []
    if labels is not None:
        argv.extend(["--labels", str(labels)])
    if snapshot is not None:
        argv.extend(["--snapshot", str(snapshot)])
    if manifest is not None:
        argv.extend(["--manifest", str(manifest)])
    if postings is not None:
        argv.extend(["--postings", str(postings)])
    if out is not None:
        argv.extend(["--out", str(out)])
    if database_url is not None:
        argv.extend(["--database-url", database_url])
    if model is not None:
        argv.extend(["--model", model])
    if cache_only:
        argv.append("--cache-only")

    code = extraction_main(argv)
    if code != 0:
        raise typer.Exit(code=code)
