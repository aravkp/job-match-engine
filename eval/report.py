"""Ablation table formatting, JSON reporting, `make eval`, `make eval-smoke`, and `make eval-test` runner."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

from eval.pool import (
    DEFAULT_QRELS_PATH,
    DEFAULT_QUERIES_PATH,
    MissingQrelsError,
    MissingQueriesError,
    load_qrels,
    load_queries,
)
from eval.retrieval import (
    RECALL_TABLE_NOTE,
    RetrievalEvalResult,
    assert_no_llm_imported,
    run_retrieval_eval,
)
from eval.snapshot import (
    DEFAULT_SNAPSHOT_MANIFEST_PATH,
    DEFAULT_SNAPSHOT_PARQUET_PATH,
    current_git_commit,
)
from eval.stats import DEFAULT_ALPHA, DEFAULT_N_RESAMPLES, DEFAULT_STATS_SEED, ComparisonStats
from jobmatch.config import PROJECT_ROOT, load_config

DEFAULT_RESULTS_DIR = PROJECT_ROOT / "eval" / "results"
DEFAULT_DEV_REPORT_PATH = DEFAULT_RESULTS_DIR / "retrieval_dev.json"
DEFAULT_TEST_REPORT_PATH = DEFAULT_RESULTS_DIR / "retrieval_test.json"
DEFAULT_TEST_RUNS_LOG_PATH = DEFAULT_RESULTS_DIR / "test_runs.jsonl"


def _find_comparison(
    comparisons: Sequence[ComparisonStats],
    *,
    baseline: str,
    system: str,
) -> ComparisonStats | None:
    for item in comparisons:
        if item.baseline == baseline and item.system == system:
            return item
    return None


def _total_latency_cell(latencies: Sequence[tuple[str, float, float]]) -> str:
    for stage, p50, p95 in latencies:
        if stage == "total":
            return f"{p50:.1f} / {p95:.1f}"
    return "n/a"


def _format_table(headers: Sequence[str], rows: Sequence[Sequence[str]], right_align: set[int]) -> list[str]:
    widths = [len(h) for h in headers]
    for row in rows:
        for idx, cell in enumerate(row):
            widths[idx] = max(widths[idx], len(cell))

    def fmt_row(cells: Sequence[str]) -> str:
        parts = [
            cell.rjust(widths[idx]) if idx in right_align else cell.ljust(widths[idx]) for idx, cell in enumerate(cells)
        ]
        return "| " + " | ".join(parts) + " |"

    sep = "|-" + "-|-".join("-" * w for w in widths) + "-|"
    lines = [fmt_row(headers), sep]
    lines.extend(fmt_row(row) for row in rows)
    return lines


def format_ablation_report(result: RetrievalEvalResult) -> str:
    """Format the retrieval ablation table, per-stage latencies, and planned comparisons."""
    lines: list[str] = []
    if result.is_synthetic:
        lines.append("MADE-UP SMOKE CORPUS - NOT A REAL EVALUATION RESULT")

    lines.append(
        f"Retrieval eval | corpus={result.corpus_label} | split={result.split} | "
        f"queries={result.query_count} | postings={result.posting_count} | "
        f"bootstrap={result.n_resamples} (seed={result.stats_seed}) | snapshot={result.snapshot_sha256[:12]}"
    )

    main_headers = [
        "System",
        "nDCG@10",
        "Delta nDCG@10 (95% CI)",
        "MRR@10",
        "P@10",
        "Recall@100*",
        "Judged@10",
        "Total p50/p95 ms",
    ]
    main_rows: list[list[str]] = []
    for sys_res in result.systems:
        if sys_res.system == result.baseline_system:
            delta_str = "baseline"
        else:
            comp = _find_comparison(
                result.comparisons,
                baseline=result.baseline_system,
                system=sys_res.system,
            )
            delta_str = f"{comp.diff:+.4f} [{comp.ci_low:+.4f}, {comp.ci_high:+.4f}]" if comp is not None else "n/a"
        lat_tuples = [(s.stage, s.p50_ms, s.p95_ms) for s in sys_res.stage_latencies]
        main_rows.append(
            [
                sys_res.display_name,
                f"{sys_res.ndcg_at_10:.4f}",
                delta_str,
                f"{sys_res.mrr_at_10:.4f}",
                f"{sys_res.p_at_10:.4f}",
                f"{sys_res.recall_at_100:.4f}",
                f"{sys_res.judged_at_10:.4f}",
                _total_latency_cell(lat_tuples),
            ]
        )
    lines.extend(_format_table(main_headers, main_rows, right_align={1, 3, 4, 5, 6, 7}))

    lines.append("Stage latency (ms, p50 / p95):")
    lat_headers = ["System", "Stages"]
    lat_rows: list[list[str]] = []
    for sys_res in result.systems:
        parts = [f"{s.stage}={s.p50_ms:.1f}/{s.p95_ms:.1f}" for s in sys_res.stage_latencies]
        lat_rows.append([sys_res.display_name, ", ".join(parts) if parts else "n/a"])
    lines.extend(_format_table(lat_headers, lat_rows, right_align=set()))

    if result.comparisons:
        lines.append("Paired comparisons on nDCG@10 (randomisation p, Holm-corrected for planned):")
        comp_headers = ["Comparison", "Kind", "Delta (95% CI)", "p (rand)", "p (Holm)", "Interpretation"]
        comp_rows: list[list[str]] = []
        display_map = {s.system: s.display_name for s in result.systems}
        for comp in result.comparisons:
            base_label = display_map.get(comp.baseline, comp.baseline)
            sys_label = display_map.get(comp.system, comp.system)
            comp_rows.append(
                [
                    f"{sys_label} vs {base_label}",
                    "planned" if comp.planned else "exploratory",
                    f"{comp.diff:+.4f} [{comp.ci_low:+.4f}, {comp.ci_high:+.4f}]",
                    f"{comp.p_value:.4f}",
                    f"{comp.p_holm:.4f}" if comp.p_holm is not None else "-",
                    comp.summary,
                ]
            )
        lines.extend(_format_table(comp_headers, comp_rows, right_align={3, 4}))

    if result.filter_eval is not None:
        fe = result.filter_eval
        lines.append(
            f"Hard-constraint filter eval | queries={fe.query_count} ({', '.join(fe.query_ids)}) | "
            f"base={fe.base_system} | llm_source={fe.llm_source}"
        )
        fe_headers = [
            "Filter mode",
            "nDCG@10",
            "Delta nDCG@10 (95% CI)",
            "MRR@10",
            "P@10",
            "Recall@100*",
            "Judged@10",
            "Total p50/p95 ms",
        ]
        fe_rows: list[list[str]] = []
        for sys_res in fe.systems:
            if sys_res.system == "no_filter":
                delta_str = "baseline"
            else:
                comp = _find_comparison(fe.comparisons, baseline="no_filter", system=sys_res.system)
                delta_str = f"{comp.diff:+.4f} [{comp.ci_low:+.4f}, {comp.ci_high:+.4f}]" if comp is not None else "n/a"
            lat_tuples = [(s.stage, s.p50_ms, s.p95_ms) for s in sys_res.stage_latencies]
            fe_rows.append(
                [
                    sys_res.display_name,
                    f"{sys_res.ndcg_at_10:.4f}",
                    delta_str,
                    f"{sys_res.mrr_at_10:.4f}",
                    f"{sys_res.p_at_10:.4f}",
                    f"{sys_res.recall_at_100:.4f}",
                    f"{sys_res.judged_at_10:.4f}",
                    _total_latency_cell(lat_tuples),
                ]
            )
        lines.extend(_format_table(fe_headers, fe_rows, right_align={1, 3, 4, 5, 6, 7}))
        if fe.note:
            lines.append(f"Filter eval note: {fe.note}")

    if result.cold_start_slices:
        lines.append("Cold-start slices:")
        cs_headers = [
            "Slice",
            "Queries",
            "Scope",
            "nDCG@10",
            "MRR@10",
            "P@10",
            "Recall@100*",
            "Judged@10",
        ]
        cs_rows = [
            [
                sl.display_name,
                str(sl.query_count),
                sl.evaluation_scope,
                f"{sl.ndcg_at_10:.4f}",
                f"{sl.mrr_at_10:.4f}",
                f"{sl.p_at_10:.4f}",
                f"{sl.recall_at_100:.4f}",
                f"{sl.judged_at_10:.4f}",
            ]
            for sl in result.cold_start_slices
        ]
        lines.extend(_format_table(cs_headers, cs_rows, right_align={1, 3, 4, 5, 6, 7}))

    if result.simulated_feedback is not None:
        sf = result.simulated_feedback
        lines.append(
            f"Simulated-feedback personalisation eval (SIMULATION) | "
            f"queries={sf.query_count} ({', '.join(sf.query_ids)}) | "
            f"base={sf.base_system} | saved={sf.total_saved_events} dismissed={sf.total_dismissed_events} "
            f"shown_removed={sf.total_shown_removed}"
        )
        sf_headers = [
            "Arm (simulation)",
            "nDCG@10",
            "Delta nDCG@10 (95% CI)",
            "MRR@10",
            "P@10",
            "Recall@100*",
            "Judged@10",
            "Total p50/p95 ms",
        ]
        sf_rows: list[list[str]] = []
        for sys_res in sf.systems:
            if sys_res.system == "without_shift":
                delta_str = "baseline"
            else:
                comp = _find_comparison(sf.comparisons, baseline="without_shift", system=sys_res.system)
                delta_str = f"{comp.diff:+.4f} [{comp.ci_low:+.4f}, {comp.ci_high:+.4f}]" if comp is not None else "n/a"
            lat_tuples = [(s.stage, s.p50_ms, s.p95_ms) for s in sys_res.stage_latencies]
            sf_rows.append(
                [
                    sys_res.display_name,
                    f"{sys_res.ndcg_at_10:.4f}",
                    delta_str,
                    f"{sys_res.mrr_at_10:.4f}",
                    f"{sys_res.p_at_10:.4f}",
                    f"{sys_res.recall_at_100:.4f}",
                    f"{sys_res.judged_at_10:.4f}",
                    _total_latency_cell(lat_tuples),
                ]
            )
        lines.extend(_format_table(sf_headers, sf_rows, right_align={1, 3, 4, 5, 6, 7}))
        lines.append(f"Simulation note: {sf.note}")

    if result.regrade_agreement is not None:
        lines.append(f"Self-agreement (round 1 vs round 2): {result.regrade_agreement.message}")

    lines.append(f"* {result.recall_note or RECALL_TABLE_NOTE}")
    if result.reranker_label:
        lines.append(f"Hybrid + cross-encoder row uses: {result.reranker_label}.")
    lines.append(
        "Metrics: nDCG@10 uses gains 0/1/3/7 (grades 0-3); MRR@10 and P@10 use grade >= 2; "
        "Postgres full-text uses ts_rank_cd (OR terms), not BM25."
    )
    if result.is_synthetic:
        lines.append("MADE-UP SMOKE CORPUS - NOT A REAL EVALUATION RESULT")
        return "\n".join(f"[SYNTHETIC] {line}" for line in lines if line)

    return "\n".join(lines)


def write_eval_result_json(result: RetrievalEvalResult, out_path: Path) -> Path:
    """Write `RetrievalEvalResult` to `out_path` as formatted JSON."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result.model_dump(mode="json"), indent=2) + "\n", encoding="utf-8")
    return out_path


def append_test_run_log(
    *,
    reason: str,
    log_path: Path = DEFAULT_TEST_RUNS_LOG_PATH,
    results_path: Path | None = None,
    git_commit: str | None = None,
    recorded_at: datetime | None = None,
) -> dict[str, str]:
    """Append exactly one JSONL entry recording date, commit, and reason for a `make eval-test` run."""
    cleaned_reason = reason.strip()
    if not cleaned_reason:
        raise ValueError("REASON is required for `make eval-test`")

    ts = (recorded_at or datetime.now(UTC)).astimezone(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z")
    commit = git_commit if git_commit is not None else current_git_commit()
    record: dict[str, str] = {
        "date": ts,
        "commit": commit,
        "reason": cleaned_reason,
        "split": "test",
    }
    if results_path is not None:
        record["results_file"] = str(results_path)

    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, separators=(",", ":")) + "\n")
    return record


def run_smoke_eval(
    *,
    server_database_url: str,
    out_path: Path | None = None,
    n_resamples: int = DEFAULT_N_RESAMPLES,
    alpha: float = DEFAULT_ALPHA,
    stats_seed: int = DEFAULT_STATS_SEED,
    enforce_no_llm: bool = False,
) -> tuple[RetrievalEvalResult, Path, str]:
    """Run retrieval eval on `tests/fixtures/eval_smoke/` (dev split only, sockets blocked, no LLM)."""
    from tests.fixtures.eval_smoke.generate import SMOKE_DIR, build_smoke_snapshot

    with tempfile.TemporaryDirectory(prefix="jm-smoke-eval-") as tmp_dir_str:
        tmp_dir = Path(tmp_dir_str)
        parquet_path, manifest_path, _ = build_smoke_snapshot(tmp_dir / "snap")
        result = run_retrieval_eval(
            server_database_url=server_database_url,
            queries_path=SMOKE_DIR / "queries.yaml",
            qrels_path=SMOKE_DIR / "qrels.csv",
            parquet_path=parquet_path,
            manifest_path=manifest_path,
            split="dev",
            n_resamples=n_resamples,
            alpha=alpha,
            stats_seed=stats_seed,
            block_network=True,
            enforce_no_llm=enforce_no_llm,
        )

    resolved_out = (
        out_path
        if out_path is not None
        else Path(tempfile.gettempdir()) / "jobmatch-eval-smoke" / "retrieval_smoke.json"
    )
    write_eval_result_json(result, resolved_out)
    table = format_ablation_report(result)
    return result, resolved_out, table


def _resolve_database_url(explicit: str | None) -> str:
    if explicit is not None and explicit.strip():
        return explicit.strip()
    cfg = load_config()
    if cfg.settings.database_url:
        return cfg.settings.database_url
    raise ValueError("DATABASE_URL (or --database-url) is required to host the temporary eval database.")


def _validate_eval_inputs_exist(
    *,
    queries_path: Path,
    qrels_path: Path,
    parquet_path: Path,
    manifest_path: Path,
    split: str,
) -> None:
    load_queries(queries_path, split="dev" if split == "dev" else "test")
    load_qrels(qrels_path)
    if not parquet_path.is_file():
        raise FileNotFoundError(
            f"Corpus snapshot {parquet_path} is missing: run `jobmatch eval snapshot` after writing queries."
        )
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Snapshot manifest {manifest_path} is missing: run `jobmatch eval snapshot` after writing queries."
        )


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for `make eval`, `make eval-smoke`, and `make eval-test`."""
    parser = argparse.ArgumentParser(description="Run retrieval evaluation and print the ablation table.")
    parser.add_argument("--smoke", action="store_true", help="Run on SYNTHETIC smoke corpus (dev split only).")
    parser.add_argument("--split", choices=("dev", "test"), default="dev", help="Eval split (default: dev).")
    parser.add_argument("--reason", default=None, help="Required reason when --split test is used.")
    parser.add_argument("--queries", type=Path, default=DEFAULT_QUERIES_PATH)
    parser.add_argument("--qrels", type=Path, default=DEFAULT_QRELS_PATH)
    parser.add_argument("--snapshot", type=Path, default=DEFAULT_SNAPSHOT_PARQUET_PATH)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_SNAPSHOT_MANIFEST_PATH)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--test-runs-log", type=Path, default=DEFAULT_TEST_RUNS_LOG_PATH)
    parser.add_argument("--database-url", default=None)
    parser.add_argument("--n-resamples", type=int, default=DEFAULT_N_RESAMPLES)
    parser.add_argument("--seed", type=int, default=DEFAULT_STATS_SEED)
    parser.add_argument(
        "--require-no-llm",
        action="store_true",
        help="Fail if any LLM or agent module is present in sys.modules.",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.require_no_llm:
        assert_no_llm_imported()

    if args.smoke:
        if args.split != "dev":
            print("Error: --smoke only supports --split dev.", file=sys.stderr)
            return 2
        try:
            db_url = _resolve_database_url(args.database_url)
            _, out_path, table = run_smoke_eval(
                server_database_url=db_url,
                out_path=args.out,
                n_resamples=args.n_resamples,
                stats_seed=args.seed,
                enforce_no_llm=args.require_no_llm,
            )
        except Exception as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1
        print(table)
        print(f"[SYNTHETIC] JSON written to {out_path}")
        return 0

    if args.split == "test" and (args.reason is None or not args.reason.strip()):
        print(
            'Error: REASON is required for `make eval-test` (e.g. `make eval-test REASON="Phase 3 milestone"`).',
            file=sys.stderr,
        )
        return 2

    try:
        _validate_eval_inputs_exist(
            queries_path=args.queries,
            qrels_path=args.qrels,
            parquet_path=args.snapshot,
            manifest_path=args.manifest,
            split=args.split,
        )
        db_url = _resolve_database_url(args.database_url)
        result = run_retrieval_eval(
            server_database_url=db_url,
            queries_path=args.queries,
            qrels_path=args.qrels,
            parquet_path=args.snapshot,
            manifest_path=args.manifest,
            split=args.split,
            n_resamples=args.n_resamples,
            stats_seed=args.seed,
            block_network=True,
            enforce_no_llm=args.require_no_llm,
        )
    except (MissingQueriesError, MissingQrelsError, FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    out_path = (
        args.out
        if args.out is not None
        else (DEFAULT_TEST_REPORT_PATH if args.split == "test" else DEFAULT_DEV_REPORT_PATH)
    )
    write_eval_result_json(result, out_path)
    if args.split == "test":
        append_test_run_log(
            reason=str(args.reason),
            log_path=args.test_runs_log,
            results_path=out_path,
            git_commit=result.git_commit,
        )

    print(format_ablation_report(result))
    print(f"JSON written to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
