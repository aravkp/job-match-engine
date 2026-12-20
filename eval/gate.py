"""CI evaluation gate and baseline helper for dev-split retrieval quality checks."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from collections.abc import Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from eval.pool import (
    DEFAULT_QRELS_PATH,
    DEFAULT_QUERIES_PATH,
    RETRIEVAL_SYSTEMS,
    MissingQrelsError,
    MissingQueriesError,
    canonicalize_system_name,
)
from eval.retrieval import (
    RetrievalEvalResult,
    SystemEvalResult,
    TimedSystemRanker,
    assert_no_llm_imported,
    run_retrieval_eval,
)
from eval.snapshot import DEFAULT_SNAPSHOT_MANIFEST_PATH, DEFAULT_SNAPSHOT_PARQUET_PATH
from jobmatch.config import PROJECT_ROOT, EvalGateConfig, LimitsConfig, load_config, load_limits
from jobmatch.embed.onnx_encoder import TextEncoder
from jobmatch.search.rerank import Reranker

DEFAULT_BASELINE_PATH = PROJECT_ROOT / "eval" / "baseline.json"
DEFAULT_SMOKE_BASELINE_PATH = PROJECT_ROOT / "tests" / "fixtures" / "eval_smoke" / "baseline.json"
NO_BASELINE_MESSAGE = "not checked: no baseline yet, the author writes it"
_EPS = 1e-12


class MissingBaselineError(FileNotFoundError):
    """Raised when a baseline JSON file is missing."""


class BaselineSystemMetrics(BaseModel):
    """Snapshot of quality metrics (no latency) for one system in a gate baseline."""

    model_config = ConfigDict(extra="forbid")

    system: str
    display_name: str
    ndcg_at_10: float = Field(ge=0.0, le=1.0)
    mrr_at_10: float = Field(ge=0.0, le=1.0)
    p_at_10: float = Field(ge=0.0, le=1.0)
    recall_at_100: float = Field(ge=0.0, le=1.0)
    judged_at_10: float = Field(ge=0.0, le=1.0)


class EvalBaseline(BaseModel):
    """Pinned dev-split retrieval baseline used by the CI eval gate."""

    model_config = ConfigDict(extra="forbid")

    schema_version: int = 1
    created_at: datetime
    git_commit: str
    reason: str | None = None
    split: Literal["dev"] = "dev"
    is_synthetic: bool
    corpus_label: str
    snapshot_sha256: str
    posting_count: int = Field(ge=0)
    query_count: int = Field(ge=1)
    query_ids: list[str]
    production_system: str
    first_stage_system: str
    note: str | None = None
    systems: list[BaselineSystemMetrics]


class GateCheckDetail(BaseModel):
    """Outcome of a single blocking gate threshold check."""

    model_config = ConfigDict(extra="forbid")

    name: str
    system: str
    passed: bool
    current: float
    baseline: float | None = None
    threshold: float
    delta: float | None = None
    detail: str


class GateLatencySummary(BaseModel):
    """Non-blocking latency summary reported alongside gate checks."""

    model_config = ConfigDict(extra="forbid")

    system: str
    display_name: str
    stages: list[str]
    total_p50_ms: float | None = None
    total_p95_ms: float | None = None


class GateResult(BaseModel):
    """Full structured outcome of running the smoke or full CI eval gate."""

    model_config = ConfigDict(extra="forbid")

    schema_version: int = 1
    mode: Literal["smoke", "full"]
    status: Literal["passed", "failed", "not_checked"]
    passed: bool
    is_synthetic: bool
    baseline_path: str
    message: str
    checks: list[GateCheckDetail] = Field(default_factory=list)
    failures: list[str] = Field(default_factory=list)
    unjudged_pairs: list[tuple[str, int]] = Field(default_factory=list)
    latencies: list[GateLatencySummary] = Field(default_factory=list)


def _index_eval_systems(systems: Sequence[SystemEvalResult]) -> dict[str, SystemEvalResult]:
    return {canonicalize_system_name(s.system): s for s in systems}


def _index_baseline_systems(systems: Sequence[BaselineSystemMetrics]) -> dict[str, BaselineSystemMetrics]:
    return {canonicalize_system_name(s.system): s for s in systems}


def build_baseline_from_result(
    result: RetrievalEvalResult,
    *,
    reason: str | None = None,
    limits: LimitsConfig | None = None,
    note: str | None = None,
) -> EvalBaseline:
    """Convert a dev-split `RetrievalEvalResult` into a baseline object."""
    if result.split != "dev":
        raise ValueError(f"Baselines may only be created from the 'dev' split (got {result.split!r})")

    active_limits = limits if limits is not None else load_limits()
    gate_cfg = active_limits.eval_gate
    prod_name = canonicalize_system_name(gate_cfg.production_system)
    stage1_name = canonicalize_system_name(gate_cfg.first_stage_system)
    by_sys = _index_eval_systems(result.systems)

    for required in (prod_name, stage1_name):
        if required not in by_sys:
            raise ValueError(f"Eval result is missing gated system {required!r}")
        sys_res = by_sys[required]
        if sys_res.judged_at_10 < gate_cfg.min_judged_at_10 - _EPS:
            missing_desc = _format_unjudged_ids(sys_res.unjudged_top10_ids)
            raise ValueError(
                f"Cannot write baseline: label these postings for {required} "
                f"(judged@10={sys_res.judged_at_10:.4f} < {gate_cfg.min_judged_at_10:.2f}): {missing_desc}"
            )

    baseline_note = note
    if result.is_synthetic and baseline_note is None:
        baseline_note = "SYNTHETIC made-up smoke baseline generated from tests/fixtures/eval_smoke/ - not real data."

    return EvalBaseline(
        created_at=result.created_at,
        git_commit=result.git_commit,
        reason=reason.strip() if reason and reason.strip() else None,
        split="dev",
        is_synthetic=result.is_synthetic,
        corpus_label=result.corpus_label,
        snapshot_sha256=result.snapshot_sha256,
        posting_count=result.posting_count,
        query_count=result.query_count,
        query_ids=list(result.query_ids),
        production_system=prod_name,
        first_stage_system=stage1_name,
        note=baseline_note,
        systems=[
            BaselineSystemMetrics(
                system=s.system,
                display_name=s.display_name,
                ndcg_at_10=s.ndcg_at_10,
                mrr_at_10=s.mrr_at_10,
                p_at_10=s.p_at_10,
                recall_at_100=s.recall_at_100,
                judged_at_10=s.judged_at_10,
            )
            for s in result.systems
        ],
    )


def write_baseline_file(baseline: EvalBaseline, out_path: Path) -> Path:
    """Write `EvalBaseline` to `out_path` as formatted JSON."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(baseline.model_dump(mode="json"), indent=2) + "\n", encoding="utf-8")
    return out_path


def load_baseline(path: Path) -> EvalBaseline:
    """Load and validate an `EvalBaseline` JSON file, raising `MissingBaselineError` if absent."""
    if not path.is_file():
        raise MissingBaselineError(f"{NO_BASELINE_MESSAGE} ({path})")
    raw = json.loads(path.read_text(encoding="utf-8"))
    return EvalBaseline.model_validate(raw)


def _format_unjudged_ids(unjudged_by_query: Mapping[str, Sequence[int]]) -> str:
    parts: list[str] = []
    for qid, pids in unjudged_by_query.items():
        for pid in pids:
            parts.append(f"{qid}:{pid}")
    return ", ".join(parts) if parts else "(no unjudged ids recorded)"


def _collect_unjudged_pairs(unjudged_by_query: Mapping[str, Sequence[int]]) -> list[tuple[str, int]]:
    pairs: list[tuple[str, int]] = []
    for qid, pids in unjudged_by_query.items():
        for pid in pids:
            pairs.append((qid, int(pid)))
    return pairs


def _extract_latencies(systems: Sequence[SystemEvalResult]) -> list[GateLatencySummary]:
    summaries: list[GateLatencySummary] = []
    for sys_res in systems:
        total_p50: float | None = None
        total_p95: float | None = None
        parts: list[str] = []
        for stage in sys_res.stage_latencies:
            parts.append(f"{stage.stage}={stage.p50_ms:.1f}/{stage.p95_ms:.1f}")
            if stage.stage == "total":
                total_p50 = stage.p50_ms
                total_p95 = stage.p95_ms
        summaries.append(
            GateLatencySummary(
                system=sys_res.system,
                display_name=sys_res.display_name,
                stages=parts,
                total_p50_ms=total_p50,
                total_p95_ms=total_p95,
            )
        )
    return summaries


def evaluate_gate(
    current: RetrievalEvalResult,
    baseline: EvalBaseline,
    *,
    gate_config: EvalGateConfig | None = None,
    mode: Literal["smoke", "full"] = "full",
    baseline_path: Path | None = None,
) -> GateResult:
    """Compare current dev results against `baseline` using thresholds from `config/limits.yaml`."""
    if current.split != "dev":
        raise ValueError(f"CI gate only checks the 'dev' split (got {current.split!r})")
    if current.is_synthetic != baseline.is_synthetic:
        raise ValueError(
            f"Cannot compare synthetic={current.is_synthetic} eval results against "
            f"synthetic={baseline.is_synthetic} baseline"
        )

    cfg = gate_config if gate_config is not None else load_limits().eval_gate
    prod_name = canonicalize_system_name(cfg.production_system)
    stage1_name = canonicalize_system_name(cfg.first_stage_system)

    cur_by_sys = _index_eval_systems(current.systems)
    base_by_sys = _index_baseline_systems(baseline.systems)

    checks: list[GateCheckDetail] = []
    failures: list[str] = []
    unjudged_pairs: list[tuple[str, int]] = []

    # 1. Production system nDCG@10 drop check.
    cur_prod = cur_by_sys.get(prod_name)
    base_prod = base_by_sys.get(prod_name)
    if cur_prod is None or base_prod is None:
        msg = f"Missing production system {prod_name!r} in {'current results' if cur_prod is None else 'baseline'}"
        failures.append(msg)
        checks.append(
            GateCheckDetail(
                name="ndcg_at_10",
                system=prod_name,
                passed=False,
                current=0.0,
                baseline=base_prod.ndcg_at_10 if base_prod else None,
                threshold=cfg.max_ndcg_drop,
                delta=None,
                detail=msg,
            )
        )
    else:
        ndcg_delta = cur_prod.ndcg_at_10 - base_prod.ndcg_at_10
        ndcg_drop = base_prod.ndcg_at_10 - cur_prod.ndcg_at_10
        ndcg_ok = ndcg_drop <= cfg.max_ndcg_drop + _EPS
        detail = (
            f"nDCG@10 ({prod_name}): current={cur_prod.ndcg_at_10:.4f}, baseline={base_prod.ndcg_at_10:.4f}, "
            f"delta={ndcg_delta:+.4f}, max_drop={cfg.max_ndcg_drop:.4f}"
        )
        if not ndcg_ok:
            detail = f"nDCG@10 regression for {prod_name}: {detail} (drop={ndcg_drop:.4f} > {cfg.max_ndcg_drop:.4f})"
            failures.append(detail)
        checks.append(
            GateCheckDetail(
                name="ndcg_at_10",
                system=prod_name,
                passed=ndcg_ok,
                current=cur_prod.ndcg_at_10,
                baseline=base_prod.ndcg_at_10,
                threshold=cfg.max_ndcg_drop,
                delta=ndcg_delta,
                detail=detail,
            )
        )

    # 2. First-stage Recall@100 drop check.
    cur_stage1 = cur_by_sys.get(stage1_name)
    base_stage1 = base_by_sys.get(stage1_name)
    if cur_stage1 is None or base_stage1 is None:
        msg = f"Missing first-stage system {stage1_name!r} in {'current results' if cur_stage1 is None else 'baseline'}"
        failures.append(msg)
        checks.append(
            GateCheckDetail(
                name="recall_at_100",
                system=stage1_name,
                passed=False,
                current=0.0,
                baseline=base_stage1.recall_at_100 if base_stage1 else None,
                threshold=cfg.max_recall_drop,
                delta=None,
                detail=msg,
            )
        )
    else:
        recall_delta = cur_stage1.recall_at_100 - base_stage1.recall_at_100
        recall_drop = base_stage1.recall_at_100 - cur_stage1.recall_at_100
        recall_ok = recall_drop <= cfg.max_recall_drop + _EPS
        detail = (
            f"Recall@100 ({stage1_name}): current={cur_stage1.recall_at_100:.4f}, "
            f"baseline={base_stage1.recall_at_100:.4f}, delta={recall_delta:+.4f}, "
            f"max_drop={cfg.max_recall_drop:.4f}"
        )
        if not recall_ok:
            detail = (
                f"Recall@100 regression for {stage1_name}: {detail} "
                f"(drop={recall_drop:.4f} > {cfg.max_recall_drop:.4f})"
            )
            failures.append(detail)
        checks.append(
            GateCheckDetail(
                name="recall_at_100",
                system=stage1_name,
                passed=recall_ok,
                current=cur_stage1.recall_at_100,
                baseline=base_stage1.recall_at_100,
                threshold=cfg.max_recall_drop,
                delta=recall_delta,
                detail=detail,
            )
        )

    # 3. Judged@10 coverage check on gated systems.
    seen_gated: list[str] = []
    for sys_name in (prod_name, stage1_name):
        if sys_name not in seen_gated:
            seen_gated.append(sys_name)

    seen_unjudged_set: set[tuple[str, int]] = set()
    for sys_name in seen_gated:
        sys_res = cur_by_sys.get(sys_name)
        if sys_res is None:
            continue
        judged_ok = sys_res.judged_at_10 >= cfg.min_judged_at_10 - _EPS
        if judged_ok:
            detail = f"Judged@10 ({sys_name}): current={sys_res.judged_at_10:.4f} >= min={cfg.min_judged_at_10:.4f}"
        else:
            ids_str = _format_unjudged_ids(sys_res.unjudged_top10_ids)
            detail = (
                f"label these postings ({sys_name} judged@10={sys_res.judged_at_10:.4f} < "
                f"{cfg.min_judged_at_10:.4f}): {ids_str}"
            )
            failures.append(detail)
            for pair in _collect_unjudged_pairs(sys_res.unjudged_top10_ids):
                if pair not in seen_unjudged_set:
                    seen_unjudged_set.add(pair)
                    unjudged_pairs.append(pair)
        base_sys = base_by_sys.get(sys_name)
        checks.append(
            GateCheckDetail(
                name="judged_at_10",
                system=sys_name,
                passed=judged_ok,
                current=sys_res.judged_at_10,
                baseline=base_sys.judged_at_10 if base_sys else None,
                threshold=cfg.min_judged_at_10,
                delta=(sys_res.judged_at_10 - base_sys.judged_at_10) if base_sys else None,
                detail=detail,
            )
        )

    all_passed = len(failures) == 0
    resolved_baseline = str(baseline_path) if baseline_path is not None else ""
    summary_msg = "gate passed" if all_passed else "; ".join(failures)
    return GateResult(
        mode=mode,
        status="passed" if all_passed else "failed",
        passed=all_passed,
        is_synthetic=current.is_synthetic,
        baseline_path=resolved_baseline,
        message=summary_msg,
        checks=checks,
        failures=failures,
        unjudged_pairs=unjudged_pairs,
        latencies=_extract_latencies(current.systems),
    )


def format_gate_report(result: GateResult) -> str:
    """Format a human-readable gate report (latency is reported and never blocks)."""
    if result.status == "not_checked":
        return result.message

    lines: list[str] = []
    if result.is_synthetic:
        lines.append("MADE-UP SMOKE CORPUS - NOT A REAL EVALUATION RESULT")

    status_label = "PASSED" if result.passed else "FAILED"
    lines.append(f"Eval gate ({result.mode}): {status_label} | baseline={result.baseline_path}")
    for check in result.checks:
        tag = "OK" if check.passed else "FAIL"
        lines.append(f"  [{tag}] {check.detail}")

    if result.latencies:
        lines.append("Latency (ms, p50 / p95; reported only, never blocks):")
        for lat in result.latencies:
            stages_str = ", ".join(lat.stages) if lat.stages else "n/a"
            lines.append(f"  - {lat.display_name}: {stages_str}")

    if result.failures:
        lines.append("Failures:")
        for failure in result.failures:
            lines.append(f"  - {failure}")

    if result.is_synthetic:
        lines.append("MADE-UP SMOKE CORPUS - NOT A REAL EVALUATION RESULT")
        return "\n".join(f"[SYNTHETIC] {line}" for line in lines if line)

    return "\n".join(lines)


def run_smoke_gate(
    *,
    server_database_url: str,
    baseline_path: Path = DEFAULT_SMOKE_BASELINE_PATH,
    queries_path: Path | None = None,
    qrels_path: Path | None = None,
    extra_systems: Mapping[str, TimedSystemRanker] | None = None,
    encoder: TextEncoder | None = None,
    reranker: Reranker | None = None,
    gate_config: EvalGateConfig | None = None,
    n_resamples: int = 1_000,
    stats_seed: int = 42,
    enforce_no_llm: bool = False,
) -> tuple[GateResult, RetrievalEvalResult]:
    """Run the dev-split smoke gate against `tests/fixtures/eval_smoke/baseline.json`."""
    if enforce_no_llm:
        assert_no_llm_imported()

    from tests.fixtures.eval_smoke.generate import SMOKE_DIR, build_smoke_snapshot

    baseline = load_baseline(baseline_path)
    active_queries = SMOKE_DIR / "queries.yaml" if queries_path is None else queries_path
    active_qrels = SMOKE_DIR / "qrels.csv" if qrels_path is None else qrels_path

    with tempfile.TemporaryDirectory(prefix="jm-smoke-gate-") as tmp_dir_str:
        parquet_path, manifest_path, _ = build_smoke_snapshot(Path(tmp_dir_str) / "snap", encoder=encoder)
        eval_result = run_retrieval_eval(
            server_database_url=server_database_url,
            queries_path=active_queries,
            qrels_path=active_qrels,
            parquet_path=parquet_path,
            manifest_path=manifest_path,
            split="dev",
            systems=RETRIEVAL_SYSTEMS,
            extra_systems=extra_systems,
            encoder=encoder,
            reranker=reranker,
            n_resamples=n_resamples,
            stats_seed=stats_seed,
            block_network=True,
            enforce_no_llm=enforce_no_llm,
        )

    gate_result = evaluate_gate(
        eval_result,
        baseline,
        gate_config=gate_config,
        mode="smoke",
        baseline_path=baseline_path,
    )
    return gate_result, eval_result


def run_full_gate(
    *,
    server_database_url: str | None = None,
    baseline_path: Path = DEFAULT_BASELINE_PATH,
    queries_path: Path = DEFAULT_QUERIES_PATH,
    qrels_path: Path = DEFAULT_QRELS_PATH,
    parquet_path: Path = DEFAULT_SNAPSHOT_PARQUET_PATH,
    manifest_path: Path = DEFAULT_SNAPSHOT_MANIFEST_PATH,
    results_in: Path | None = None,
    gate_config: EvalGateConfig | None = None,
    n_resamples: int = 10_000,
    stats_seed: int = 42,
    enforce_no_llm: bool = False,
) -> tuple[GateResult, RetrievalEvalResult | None]:
    """Run the dev-split full CI gate against `eval/baseline.json`.

    When `eval/baseline.json` is missing, returns `status='not_checked'` and `passed=False`
    with `NO_BASELINE_MESSAGE`, never reporting the gate as passed.
    """
    if enforce_no_llm:
        assert_no_llm_imported()

    if not baseline_path.is_file():
        return (
            GateResult(
                mode="full",
                status="not_checked",
                passed=False,
                is_synthetic=False,
                baseline_path=str(baseline_path),
                message=NO_BASELINE_MESSAGE,
            ),
            None,
        )

    baseline = load_baseline(baseline_path)

    if results_in is not None:
        raw_result = json.loads(results_in.read_text(encoding="utf-8"))
        eval_result = RetrievalEvalResult.model_validate(raw_result)
    else:
        resolved_db_url = _resolve_database_url(server_database_url)
        eval_result = run_retrieval_eval(
            server_database_url=resolved_db_url,
            queries_path=queries_path,
            qrels_path=qrels_path,
            parquet_path=parquet_path,
            manifest_path=manifest_path,
            split="dev",
            systems=RETRIEVAL_SYSTEMS,
            n_resamples=n_resamples,
            stats_seed=stats_seed,
            block_network=True,
            enforce_no_llm=enforce_no_llm,
        )

    gate_result = evaluate_gate(
        eval_result,
        baseline,
        gate_config=gate_config,
        mode="full",
        baseline_path=baseline_path,
    )
    return gate_result, eval_result


def _resolve_database_url(explicit: str | None) -> str:
    if explicit is not None and explicit.strip():
        return explicit.strip()
    cfg = load_config()
    if cfg.settings.database_url:
        return cfg.settings.database_url
    raise ValueError("DATABASE_URL (or --database-url) is required to host the temporary eval database.")


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for `eval/gate.py` (smoke and full CI gates)."""
    parser = argparse.ArgumentParser(description="Run the dev-split retrieval CI gate.")
    parser.add_argument("--smoke", action="store_true", help="Run smoke gate against synthetic baseline.")
    parser.add_argument("--mode", choices=("smoke", "full"), default=None, help="Explicit gate mode.")
    parser.add_argument("--baseline", type=Path, default=None, help="Baseline JSON path.")
    parser.add_argument("--queries", type=Path, default=None)
    parser.add_argument("--qrels", type=Path, default=None)
    parser.add_argument("--snapshot", type=Path, default=DEFAULT_SNAPSHOT_PARQUET_PATH)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_SNAPSHOT_MANIFEST_PATH)
    parser.add_argument("--results-in", type=Path, default=None, help="Compare an existing dev results JSON.")
    parser.add_argument("--out", type=Path, default=None, help="Optional path to write GateResult JSON.")
    parser.add_argument("--database-url", default=None)
    parser.add_argument("--n-resamples", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--require-no-llm",
        action="store_true",
        help="Fail if any LLM or agent module is present in sys.modules.",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.require_no_llm:
        assert_no_llm_imported()

    mode: Literal["smoke", "full"] = "smoke" if (args.smoke or args.mode == "smoke") else "full"

    try:
        if mode == "smoke":
            db_url = _resolve_database_url(args.database_url)
            baseline_path = DEFAULT_SMOKE_BASELINE_PATH if args.baseline is None else args.baseline
            gate_result, _ = run_smoke_gate(
                server_database_url=db_url,
                baseline_path=baseline_path,
                queries_path=args.queries,
                qrels_path=args.qrels,
                n_resamples=args.n_resamples,
                stats_seed=args.seed,
                enforce_no_llm=args.require_no_llm,
            )
        else:
            baseline_path = DEFAULT_BASELINE_PATH if args.baseline is None else args.baseline
            gate_result, _ = run_full_gate(
                server_database_url=args.database_url,
                baseline_path=baseline_path,
                queries_path=DEFAULT_QUERIES_PATH if args.queries is None else args.queries,
                qrels_path=DEFAULT_QRELS_PATH if args.qrels is None else args.qrels,
                parquet_path=args.snapshot,
                manifest_path=args.manifest,
                results_in=args.results_in,
                n_resamples=args.n_resamples,
                stats_seed=args.seed,
                enforce_no_llm=args.require_no_llm,
            )
    except (MissingBaselineError, MissingQueriesError, MissingQrelsError, FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(gate_result.model_dump(mode="json"), indent=2) + "\n", encoding="utf-8")

    print(format_gate_report(gate_result))
    return 0 if gate_result.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
