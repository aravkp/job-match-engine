"""LLM-judge calibration and bias-corrected pass rate evaluation (docs/EVAL.md, LLM judge)."""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from psycopg import Connection
from psycopg.rows import TupleRow
from psycopg_pool import ConnectionPool
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from eval.snapshot import current_git_commit
from jobmatch.config import PROJECT_ROOT, LimitsConfig, load_config, load_limits
from jobmatch.db.pool import create_pool
from jobmatch.llm.base import LLMClient
from jobmatch.llm.cache import LlmCache, compute_content_hash
from jobmatch.llm.gemini import build_llm_client
from jobmatch.privacy.redact import redact_text

DEFAULT_JUDGE_LABELS_PATH = PROJECT_ROOT / "eval" / "labels" / "judge.jsonl"
DEFAULT_JUDGE_RESULTS_PATH = PROJECT_ROOT / "eval" / "results" / "judge.json"
JUDGE_PROMPT_VERSION = "judge-v1"
MIN_TPR_PLUS_TNR = 1.5

_FAMILY_PREFIX_RE = re.compile(r"^([a-z]+)")


class MissingJudgeLabelsError(FileNotFoundError):
    """Raised when eval/labels/judge.jsonl is missing or empty."""


class JudgeConfigurationError(ValueError):
    """Raised when judge_model is missing or invalid."""


class SameModelFamilyError(JudgeConfigurationError):
    """Raised when the configured judge model belongs to the same family as the writer model."""


class MissingCachedJudgeError(RuntimeError):
    """Raised when cached judge outputs are missing and no live/fake LLM is available."""


class JudgeLabelIntegrityError(ValueError):
    """Raised when eval/labels/judge.jsonl contains malformed rows or duplicate IDs."""


class JudgeVerdict(BaseModel):
    """Three yes/no judge questions on an explanation (docs/EVAL.md)."""

    model_config = ConfigDict(extra="forbid")

    relevant_to_profile: bool
    mentions_main_gap: bool
    clear: bool

    @property
    def overall_pass(self) -> bool:
        return self.relevant_to_profile and self.mentions_main_gap and self.clear


class JudgeLabel(BaseModel):
    """One hand-labelled explanation in eval/labels/judge.jsonl (40 dev + 80 test)."""

    model_config = ConfigDict(extra="forbid")

    example_id: str = Field(min_length=1)
    split: Literal["dev", "test"] = "test"
    profile_summary: str = Field(min_length=1)
    posting_summary: str = Field(min_length=1)
    explanation: str = Field(min_length=1)
    relevant_to_profile: bool
    mentions_main_gap: bool
    clear: bool
    overall_pass: bool | None = None
    labelled_at: str = ""
    grader: str = ""
    is_synthetic: bool = False

    def expected_overall(self) -> bool:
        if self.overall_pass is not None:
            return self.overall_pass
        return self.relevant_to_profile and self.mentions_main_gap and self.clear


class JudgeCandidate(BaseModel):
    """Optional unlabelled explanation to score using the calibrated judge."""

    model_config = ConfigDict(extra="forbid")

    example_id: str = Field(min_length=1)
    profile_summary: str = Field(min_length=1)
    posting_summary: str = Field(min_length=1)
    explanation: str = Field(min_length=1)


class BinaryJudgeMetrics(BaseModel):
    """TPR, TNR, kappa, and Rogan-Gladen corrected pass rate for one binary check."""

    model_config = ConfigDict(extra="forbid")

    n: int = Field(ge=1)
    tp: int = Field(ge=0)
    fp: int = Field(ge=0)
    tn: int = Field(ge=0)
    fn: int = Field(ge=0)
    tpr: float | None = Field(default=None, ge=0.0, le=1.0)
    tnr: float | None = Field(default=None, ge=0.0, le=1.0)
    tpr_plus_tnr: float | None = Field(default=None, ge=0.0, le=2.0)
    kappa: float = Field(ge=-1.0, le=1.0)
    hand_pass_rate: float = Field(ge=0.0, le=1.0)
    observed_pass_rate: float = Field(ge=0.0, le=1.0)
    corrected_pass_rate: float | None = None
    usable: bool
    reported_source: Literal["corrected_judge", "hand_labels_only"]
    reported_pass_rate: float


class JudgeEvalResult(BaseModel):
    """Full output of `eval/judge.py`."""

    model_config = ConfigDict(extra="forbid")

    schema_version: int = 1
    created_at: datetime
    git_commit: str
    writer_model: str
    writer_family: str
    judge_model: str
    judge_family: str
    prompt_version: str
    is_synthetic: bool = False
    total_labels: int = Field(ge=1)
    dev_label_count: int = Field(ge=0)
    test_label_count: int = Field(ge=1)
    requests_made: int = Field(ge=0)
    cache_hits: int = Field(ge=0)
    overall: BinaryJudgeMetrics
    per_question: dict[str, BinaryJudgeMetrics]
    candidate_count: int = Field(default=0, ge=0)
    candidate_observed_pass_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    candidate_corrected_pass_rate: float | None = None
    reported_summary: str


def extract_model_family(model_name: str) -> str:
    """Extract the normalised family token from a model identifier (e.g. 'gemini-3.5-flash-lite' -> 'gemini')."""
    cleaned = model_name.strip().lower()
    if not cleaned:
        raise JudgeConfigurationError("Model name must not be empty")
    leaf = cleaned.rsplit("/", 1)[-1].split(":", 1)[0]
    match = _FAMILY_PREFIX_RE.match(leaf)
    if match is None:
        raise JudgeConfigurationError(f"Could not determine model family from {model_name!r}")
    return match.group(1)


def assert_different_model_family(*, writer_model: str, judge_model: str | None) -> str:
    """Validate that `judge_model` is configured and belongs to a different family than `writer_model`."""
    if judge_model is None or not judge_model.strip():
        raise JudgeConfigurationError(
            "llm.judge_model is not set in config/limits.yaml; configure a judge model from a different "
            f"model family than writer model {writer_model!r}."
        )
    cleaned_judge = judge_model.strip()
    writer_family = extract_model_family(writer_model)
    judge_family = extract_model_family(cleaned_judge)
    if writer_family == judge_family:
        raise SameModelFamilyError(
            f"Refusing judge model {cleaned_judge!r} (family={judge_family!r}): it must be a different "
            f"model family from writer model {writer_model!r} (family={writer_family!r})."
        )
    return cleaned_judge


def correct_pass_rate(
    observed: float,
    *,
    tpr: float,
    tnr: float,
    min_tpr_plus_tnr: float = MIN_TPR_PLUS_TNR,
) -> float | None:
    """Compute `(observed + TNR - 1) / (TPR + TNR - 1)`, or None when `TPR + TNR < 1.5`."""
    total = tpr + tnr
    denom = total - 1.0
    if total < min_tpr_plus_tnr or denom <= 1e-12:
        return None
    return (observed + tnr - 1.0) / denom


def compute_binary_kappa(gold: Sequence[bool], pred: Sequence[bool]) -> float:
    """Compute unweighted Cohen's kappa on paired boolean decisions."""
    if len(gold) != len(pred):
        raise ValueError(f"Paired sequences must have equal length ({len(gold)} != {len(pred)})")
    if not gold:
        raise ValueError("At least one item is required to compute Cohen's kappa")

    n = float(len(gold))
    tp = sum(1 for g, p in zip(gold, pred, strict=True) if g and p)
    fp = sum(1 for g, p in zip(gold, pred, strict=True) if not g and p)
    tn = sum(1 for g, p in zip(gold, pred, strict=True) if not g and not p)
    fn = sum(1 for g, p in zip(gold, pred, strict=True) if g and not p)

    p_o = (tp + tn) / n
    p_yes = ((tp + fn) / n) * ((tp + fp) / n)
    p_no = ((tn + fp) / n) * ((tn + fn) / n)
    p_e = p_yes + p_no
    if 1.0 - p_e <= 1e-12:
        return 1.0 if p_o >= 1.0 - 1e-12 else 0.0
    kappa = (p_o - p_e) / (1.0 - p_e)
    return max(-1.0, min(1.0, float(kappa)))


def compute_binary_judge_metrics(
    gold: Sequence[bool],
    pred: Sequence[bool],
    *,
    observed_override: float | None = None,
    min_tpr_plus_tnr: float = MIN_TPR_PLUS_TNR,
) -> BinaryJudgeMetrics:
    """Compute TPR, TNR, kappa, and bias-corrected pass rate (or hand-only when TPR + TNR < 1.5)."""
    if len(gold) != len(pred):
        raise ValueError(f"Paired sequences must have equal length ({len(gold)} != {len(pred)})")
    if not gold:
        raise ValueError("At least one item is required to compute judge metrics")

    n = len(gold)
    tp = sum(1 for g, p in zip(gold, pred, strict=True) if g and p)
    fp = sum(1 for g, p in zip(gold, pred, strict=True) if not g and p)
    tn = sum(1 for g, p in zip(gold, pred, strict=True) if not g and not p)
    fn = sum(1 for g, p in zip(gold, pred, strict=True) if g and not p)

    tpr = (tp / (tp + fn)) if (tp + fn) > 0 else None
    tnr = (tn / (tn + fp)) if (tn + fp) > 0 else None
    tpr_plus_tnr = (tpr + tnr) if (tpr is not None and tnr is not None) else None
    kappa = compute_binary_kappa(gold, pred)

    hand_rate = (tp + fn) / n
    observed_rate = ((tp + fp) / n) if observed_override is None else float(observed_override)

    corrected: float | None = None
    if tpr is not None and tnr is not None:
        corrected = correct_pass_rate(observed_rate, tpr=tpr, tnr=tnr, min_tpr_plus_tnr=min_tpr_plus_tnr)

    usable = corrected is not None
    reported_source: Literal["corrected_judge", "hand_labels_only"] = (
        "corrected_judge" if usable else "hand_labels_only"
    )
    reported_rate = corrected if corrected is not None else hand_rate

    return BinaryJudgeMetrics(
        n=n,
        tp=tp,
        fp=fp,
        tn=tn,
        fn=fn,
        tpr=tpr,
        tnr=tnr,
        tpr_plus_tnr=tpr_plus_tnr,
        kappa=kappa,
        hand_pass_rate=hand_rate,
        observed_pass_rate=observed_rate,
        corrected_pass_rate=corrected,
        usable=usable,
        reported_source=reported_source,
        reported_pass_rate=reported_rate,
    )


def load_judge_labels(labels_path: Path = DEFAULT_JUDGE_LABELS_PATH) -> list[JudgeLabel]:
    """Load hand-labelled judge calibration items from `eval/labels/judge.jsonl`."""
    if not labels_path.is_file():
        raise MissingJudgeLabelsError(
            f"Judge labels file not found ({labels_path}): the author labels 120 explanations "
            "(40 dev, 80 test) in eval/labels/judge.jsonl."
        )

    labels: list[JudgeLabel] = []
    seen_ids: set[str] = set()
    for line_no, raw_line in enumerate(labels_path.read_text(encoding="utf-8").splitlines(), start=1):
        stripped = raw_line.strip()
        if not stripped:
            continue
        try:
            label = JudgeLabel.model_validate_json(stripped)
        except ValidationError as exc:
            raise JudgeLabelIntegrityError(f"Invalid judge label in {labels_path} line {line_no}: {exc}") from exc
        if label.example_id in seen_ids:
            raise JudgeLabelIntegrityError(f"Duplicate example_id {label.example_id!r} in {labels_path}")
        seen_ids.add(label.example_id)
        labels.append(label)

    if not labels:
        raise MissingJudgeLabelsError(
            f"Judge labels file is empty ({labels_path}): the author labels 120 explanations "
            "(40 dev, 80 test) in eval/labels/judge.jsonl."
        )
    return labels


def load_judge_candidates(candidates_path: Path) -> list[JudgeCandidate]:
    """Load optional unlabelled candidate explanations from JSONL."""
    if not candidates_path.is_file():
        raise FileNotFoundError(f"Judge candidates file not found: {candidates_path}")
    items: list[JudgeCandidate] = []
    for line_no, raw_line in enumerate(candidates_path.read_text(encoding="utf-8").splitlines(), start=1):
        stripped = raw_line.strip()
        if not stripped:
            continue
        try:
            items.append(JudgeCandidate.model_validate_json(stripped))
        except ValidationError as exc:
            raise JudgeLabelIntegrityError(f"Invalid candidate row in {candidates_path} line {line_no}: {exc}") from exc
    return items


def build_judge_prompt(
    *,
    profile_summary: str,
    posting_summary: str,
    explanation: str,
) -> str:
    """Build the redacted structured prompt asking the 3 yes/no judge questions."""
    clean_profile = redact_text(profile_summary)
    clean_posting = redact_text(posting_summary)
    clean_explanation = redact_text(explanation)
    return "\n".join(
        [
            "Evaluate the job match explanation below. Answer each question strictly as true or false.",
            "1. relevant_to_profile: Is the explanation relevant to this profile?",
            "2. mentions_main_gap: Does it mention the main gap between the profile and the job?",
            "3. clear: Is the explanation clear and easy to follow?",
            "",
            f"<<<PROFILE>>>\n{clean_profile}\n<<<END_PROFILE>>>",
            f"<<<POSTING>>>\n{clean_posting}\n<<<END_POSTING>>>",
            f"<<<EXPLANATION>>>\n{clean_explanation}\n<<<END_EXPLANATION>>>",
        ]
    )


def _judge_one(
    *,
    prompt: str,
    judge_model: str,
    prompt_version: str,
    cache: LlmCache | None,
    client: LLMClient | None,
    cache_only: bool,
) -> tuple[JudgeVerdict, bool]:
    content_hash = compute_content_hash(prompt)
    if cache is not None:
        cached = cache.get(
            JudgeVerdict,
            model=judge_model,
            prompt_version=prompt_version,
            purpose="judge",
            content_hash=content_hash,
            contains_user_text=False,
        )
        if cached is not None:
            return cached, True

    if cache_only:
        raise MissingCachedJudgeError(
            f"Missing cached judge output for model={judge_model!r}, prompt_version={prompt_version!r} "
            "(--cache-only set)."
        )
    if client is None or not client.is_available:
        raise MissingCachedJudgeError(
            f"Missing cached judge output for model={judge_model!r} and GEMINI_API_KEY is not set."
        )

    result = client.generate_structured(
        JudgeVerdict,
        prompt,
        "judge",
        prompt_version=prompt_version,
        content_hash=content_hash,
        model=judge_model,
        contains_user_text=False,
        is_private=False,
    )
    if cache is not None and not result.from_cache:
        cache.put(
            result.data,
            model=judge_model,
            prompt_version=prompt_version,
            purpose="judge",
            content_hash=content_hash,
            contains_user_text=False,
        )
    return result.data, result.from_cache


def evaluate_judge(
    *,
    labels: Sequence[JudgeLabel],
    candidates: Sequence[JudgeCandidate] = (),
    limits: LimitsConfig | None = None,
    writer_model: str | None = None,
    judge_model: str | None = None,
    client: LLMClient | None = None,
    cache: LlmCache | None = None,
    prompt_version: str = JUDGE_PROMPT_VERSION,
    cache_only: bool = False,
    is_synthetic: bool | None = None,
) -> JudgeEvalResult:
    """Validate different model family, run judge on test calibration labels, and compute metrics."""
    if not labels:
        raise ValueError("At least one judge label is required")

    active_limits = load_limits() if limits is None else limits
    resolved_writer = active_limits.llm.default_model if writer_model is None else writer_model.strip()
    raw_judge = active_limits.llm.judge_model if judge_model is None else judge_model
    resolved_judge = assert_different_model_family(writer_model=resolved_writer, judge_model=raw_judge)
    active_limits.llm.get_model_limits(resolved_judge)

    dev_labels = [lbl for lbl in labels if lbl.split == "dev"]
    test_labels = [lbl for lbl in labels if lbl.split == "test"]
    if not test_labels:
        raise JudgeLabelIntegrityError(
            "No split='test' labels found in judge labels (expected 80 test labels for calibration)."
        )

    requests_made = 0
    cache_hits = 0
    verdicts: list[JudgeVerdict] = []

    for lbl in test_labels:
        prompt = build_judge_prompt(
            profile_summary=lbl.profile_summary,
            posting_summary=lbl.posting_summary,
            explanation=lbl.explanation,
        )
        verdict, from_cache = _judge_one(
            prompt=prompt,
            judge_model=resolved_judge,
            prompt_version=prompt_version,
            cache=cache,
            client=client,
            cache_only=cache_only,
        )
        if from_cache:
            cache_hits += 1
        else:
            requests_made += 1
        verdicts.append(verdict)

    overall_gold = [lbl.expected_overall() for lbl in test_labels]
    overall_pred = [v.overall_pass for v in verdicts]
    overall_metrics = compute_binary_judge_metrics(overall_gold, overall_pred)

    per_question: dict[str, BinaryJudgeMetrics] = {}
    for q_name in ("relevant_to_profile", "mentions_main_gap", "clear"):
        q_gold = [bool(getattr(lbl, q_name)) for lbl in test_labels]
        q_pred = [bool(getattr(v, q_name)) for v in verdicts]
        per_question[q_name] = compute_binary_judge_metrics(q_gold, q_pred)

    cand_observed: float | None = None
    cand_corrected: float | None = None
    if candidates and overall_metrics.usable and overall_metrics.tpr is not None and overall_metrics.tnr is not None:
        cand_passes = 0
        for cand in candidates:
            prompt = build_judge_prompt(
                profile_summary=cand.profile_summary,
                posting_summary=cand.posting_summary,
                explanation=cand.explanation,
            )
            verdict, from_cache = _judge_one(
                prompt=prompt,
                judge_model=resolved_judge,
                prompt_version=prompt_version,
                cache=cache,
                client=client,
                cache_only=cache_only,
            )
            if from_cache:
                cache_hits += 1
            else:
                requests_made += 1
            if verdict.overall_pass:
                cand_passes += 1
        cand_observed = cand_passes / len(candidates)
        cand_corrected = correct_pass_rate(
            cand_observed,
            tpr=overall_metrics.tpr,
            tnr=overall_metrics.tnr,
        )

    if overall_metrics.usable and overall_metrics.corrected_pass_rate is not None:
        summary = (
            f"Judge usable (TPR+TNR={overall_metrics.tpr_plus_tnr:.4f} >= {MIN_TPR_PLUS_TNR:.1f}): "
            f"corrected pass rate = {overall_metrics.corrected_pass_rate:.4f} "
            f"(observed={overall_metrics.observed_pass_rate:.4f}, hand={overall_metrics.hand_pass_rate:.4f})."
        )
    else:
        sum_str = f"{overall_metrics.tpr_plus_tnr:.4f}" if overall_metrics.tpr_plus_tnr is not None else "n/a"
        summary = (
            f"Judge too weak (TPR+TNR={sum_str} < {MIN_TPR_PLUS_TNR:.1f}): "
            f"reporting hand labels only (hand pass rate = {overall_metrics.hand_pass_rate:.4f}; "
            "no corrected pass rate)."
        )

    effective_synthetic = any(lbl.is_synthetic for lbl in labels) if is_synthetic is None else is_synthetic

    return JudgeEvalResult(
        created_at=datetime.now(UTC),
        git_commit=current_git_commit(),
        writer_model=resolved_writer,
        writer_family=extract_model_family(resolved_writer),
        judge_model=resolved_judge,
        judge_family=extract_model_family(resolved_judge),
        prompt_version=prompt_version,
        is_synthetic=effective_synthetic,
        total_labels=len(labels),
        dev_label_count=len(dev_labels),
        test_label_count=len(test_labels),
        requests_made=requests_made,
        cache_hits=cache_hits,
        overall=overall_metrics,
        per_question=per_question,
        candidate_count=len(candidates),
        candidate_observed_pass_rate=cand_observed,
        candidate_corrected_pass_rate=cand_corrected,
        reported_summary=summary,
    )


def run_judge_eval(
    *,
    labels_path: Path = DEFAULT_JUDGE_LABELS_PATH,
    candidates_path: Path | None = None,
    database_url: str | None = None,
    cache: LlmCache | None = None,
    client: LLMClient | None = None,
    limits: LimitsConfig | None = None,
    writer_model: str | None = None,
    judge_model: str | None = None,
    prompt_version: str = JUDGE_PROMPT_VERSION,
    cache_only: bool = False,
) -> JudgeEvalResult:
    """Load judge labels, validate different model family, and run judge evaluation."""
    labels = load_judge_labels(labels_path)
    candidates = load_judge_candidates(candidates_path) if candidates_path is not None else []
    cfg = load_config()
    active_limits = cfg.limits if limits is None else limits
    resolved_db_url = database_url if database_url is not None else cfg.settings.database_url

    pool: ConnectionPool[Connection[TupleRow]] | None = None
    active_cache = cache
    active_client = client
    try:
        if active_cache is None and resolved_db_url:
            pool = create_pool(resolved_db_url, min_size=1, max_size=2, timeout=5.0)
            active_cache = LlmCache(pool)
        if active_client is None:
            active_client = build_llm_client(limits=active_limits, settings=cfg.settings, db=pool)

        return evaluate_judge(
            labels=labels,
            candidates=candidates,
            limits=active_limits,
            writer_model=writer_model,
            judge_model=judge_model,
            client=active_client,
            cache=active_cache,
            prompt_version=prompt_version,
            cache_only=cache_only,
        )
    finally:
        if pool is not None:
            pool.close(timeout=2.0)


def format_judge_report(result: JudgeEvalResult) -> str:
    """Format judge TPR, TNR, kappa, and corrected pass rate (or hand-labels-only fallback)."""
    lines: list[str] = []
    if result.is_synthetic:
        lines.append("MADE-UP SMOKE DATA - NOT A REAL JUDGE EVALUATION")

    ov = result.overall
    lines.append(
        f"LLM judge eval | writer={result.writer_model} ({result.writer_family}) | "
        f"judge={result.judge_model} ({result.judge_family}) | "
        f"labels(dev={result.dev_label_count}, test={result.test_label_count}) | "
        f"cache_hits={result.cache_hits} | requests={result.requests_made}"
    )
    tpr_str = f"{ov.tpr:.4f}" if ov.tpr is not None else "n/a"
    tnr_str = f"{ov.tnr:.4f}" if ov.tnr is not None else "n/a"
    sum_str = f"{ov.tpr_plus_tnr:.4f}" if ov.tpr_plus_tnr is not None else "n/a"
    lines.append(f"- Overall TPR: {tpr_str} | TNR: {tnr_str} | TPR+TNR: {sum_str} | kappa: {ov.kappa:.4f}")
    lines.append(f"- Hand-labelled pass rate: {ov.hand_pass_rate:.4f}")
    if ov.usable and ov.corrected_pass_rate is not None:
        lines.append(f"- Observed judge pass rate: {ov.observed_pass_rate:.4f}")
        lines.append(f"- Corrected pass rate:      {ov.corrected_pass_rate:.4f}")
        if result.candidate_count > 0 and result.candidate_corrected_pass_rate is not None:
            lines.append(
                f"- Candidates ({result.candidate_count}): observed={result.candidate_observed_pass_rate:.4f} | "
                f"corrected={result.candidate_corrected_pass_rate:.4f}"
            )
    else:
        lines.append(f"- {result.reported_summary}")

    if result.is_synthetic:
        lines.append("MADE-UP SMOKE DATA - NOT A REAL JUDGE EVALUATION")
        return "\n".join(f"[SYNTHETIC] {line}" for line in lines)
    return "\n".join(lines)


def write_judge_result_json(result: JudgeEvalResult, out_path: Path) -> Path:
    """Write `JudgeEvalResult` JSON to `out_path`."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result.model_dump(mode="json"), indent=2) + "\n", encoding="utf-8")
    return out_path


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for `eval/judge.py` (invoked by `make eval-llm`)."""
    parser = argparse.ArgumentParser(description="Calibrate and evaluate the LLM judge against hand labels.")
    parser.add_argument("--labels", type=Path, default=DEFAULT_JUDGE_LABELS_PATH)
    parser.add_argument("--candidates", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=DEFAULT_JUDGE_RESULTS_PATH)
    parser.add_argument("--database-url", default=None)
    parser.add_argument("--writer-model", default=None)
    parser.add_argument("--judge-model", default=None)
    parser.add_argument("--prompt-version", default=JUDGE_PROMPT_VERSION)
    parser.add_argument(
        "--cache-only",
        action="store_true",
        help="Require all judge calls to hit llm_cache without calling the LLM.",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    try:
        result = run_judge_eval(
            labels_path=args.labels,
            candidates_path=args.candidates,
            database_url=args.database_url,
            writer_model=args.writer_model,
            judge_model=args.judge_model,
            prompt_version=args.prompt_version,
            cache_only=args.cache_only,
        )
    except (
        MissingJudgeLabelsError,
        JudgeConfigurationError,
        MissingCachedJudgeError,
        JudgeLabelIntegrityError,
        FileNotFoundError,
        ValueError,
        RuntimeError,
    ) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    write_judge_result_json(result, args.out)
    print(format_judge_report(result))
    print(f"JSON written to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
