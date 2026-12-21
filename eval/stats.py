"""Statistical uncertainty tools for retrieval evaluation: paired bootstrap, randomisation test, and Holm correction."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

DEFAULT_N_RESAMPLES = 10_000
DEFAULT_ALPHA = 0.05
DEFAULT_STATS_SEED = 42

V0_PLANNED_COMPARISONS: tuple[tuple[str, str], ...] = (
    ("postgres_fulltext", "bm25"),
    ("postgres_fulltext", "vector"),
    ("postgres_fulltext", "hybrid"),
    ("bm25", "hybrid"),
    ("vector", "hybrid"),
)

DEFAULT_PLANNED_COMPARISONS: tuple[tuple[str, str], ...] = (
    *V0_PLANNED_COMPARISONS,
    ("postgres_fulltext", "hybrid_cross_encoder"),
    ("hybrid", "hybrid_cross_encoder"),
)


class BootstrapCI(BaseModel):
    """Paired bootstrap confidence interval for `mean(system - baseline)` over queries."""

    model_config = ConfigDict(extra="forbid")

    diff: float
    ci_low: float
    ci_high: float
    n_resamples: int = Field(ge=1)
    alpha: float = Field(gt=0.0, lt=1.0)
    seed: int


class ComparisonStats(BaseModel):
    """Statistical comparison between a baseline and a candidate system on one metric."""

    model_config = ConfigDict(extra="forbid")

    baseline: str
    system: str
    metric: str
    planned: bool
    n_queries: int = Field(ge=1)
    diff: float
    ci_low: float
    ci_high: float
    p_value: float = Field(ge=0.0, le=1.0)
    p_holm: float | None = Field(default=None, ge=0.0, le=1.0)
    significant: bool
    summary: str


def _validate_paired_scores(
    baseline_scores: Sequence[float],
    system_scores: Sequence[float],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if len(baseline_scores) != len(system_scores):
        raise ValueError(
            f"Paired score sequences must have identical length ({len(baseline_scores)} != {len(system_scores)})"
        )
    if not baseline_scores:
        raise ValueError("At least one query score is required")

    base_arr = np.asarray(baseline_scores, dtype=np.float64)
    sys_arr = np.asarray(system_scores, dtype=np.float64)
    if not (np.all(np.isfinite(base_arr)) and np.all(np.isfinite(sys_arr))):
        raise ValueError("Paired scores must be finite numbers")
    return base_arr, sys_arr, sys_arr - base_arr


def paired_bootstrap_ci(
    baseline_scores: Sequence[float],
    system_scores: Sequence[float],
    *,
    n_resamples: int = DEFAULT_N_RESAMPLES,
    alpha: float = DEFAULT_ALPHA,
    seed: int = DEFAULT_STATS_SEED,
) -> BootstrapCI:
    """Compute a seeded paired bootstrap CI over queries for `mean(system - baseline)`."""
    if n_resamples < 1:
        raise ValueError("n_resamples must be >= 1")
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must be strictly between 0 and 1")

    _, _, diffs = _validate_paired_scores(baseline_scores, system_scores)
    n = len(diffs)
    observed = float(np.mean(diffs))

    rng = np.random.default_rng(seed)
    chunk_size = min(n_resamples, max(1, 2_000_000 // max(1, n)))
    boot_means = np.empty(n_resamples, dtype=np.float64)
    offset = 0
    while offset < n_resamples:
        take = min(chunk_size, n_resamples - offset)
        indices = rng.integers(0, n, size=(take, n))
        boot_means[offset : offset + take] = np.mean(diffs[indices], axis=1)
        offset += take

    ci_low = float(np.quantile(boot_means, alpha / 2.0))
    ci_high = float(np.quantile(boot_means, 1.0 - alpha / 2.0))
    return BootstrapCI(
        diff=observed,
        ci_low=ci_low,
        ci_high=ci_high,
        n_resamples=n_resamples,
        alpha=alpha,
        seed=seed,
    )


def paired_randomisation_test(
    baseline_scores: Sequence[float],
    system_scores: Sequence[float],
    *,
    n_resamples: int = DEFAULT_N_RESAMPLES,
    seed: int = DEFAULT_STATS_SEED,
) -> float:
    """Two-sided paired sign-flip randomisation test over queries, returning a seeded p-value."""
    if n_resamples < 1:
        raise ValueError("n_resamples must be >= 1")

    _, _, diffs = _validate_paired_scores(baseline_scores, system_scores)
    n = len(diffs)
    abs_obs = abs(float(np.mean(diffs)))

    rng = np.random.default_rng(seed)
    chunk_size = min(n_resamples, max(1, 2_000_000 // max(1, n)))
    hits = 0
    offset = 0
    while offset < n_resamples:
        take = min(chunk_size, n_resamples - offset)
        signs = rng.integers(0, 2, size=(take, n), dtype=np.int8) * 2.0 - 1.0
        perm_means = np.mean(diffs[None, :] * signs, axis=1)
        hits += int(np.sum(np.abs(perm_means) >= abs_obs - 1e-12))
        offset += take

    return float((hits + 1) / (n_resamples + 1))


def holm_correction(p_values: Sequence[float]) -> list[float]:
    """Apply Holm-Bonferroni step-down multiplicity correction preserving input order."""
    m = len(p_values)
    if m == 0:
        return []
    for p in p_values:
        if math.isnan(p) or p < 0.0 or p > 1.0:
            raise ValueError(f"p-value must be in [0, 1], got {p!r}")

    order = sorted(range(m), key=lambda idx: p_values[idx])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank_idx, orig_idx in enumerate(order):
        candidate = (m - rank_idx) * float(p_values[orig_idx])
        running_max = min(1.0, max(running_max, candidate))
        adjusted[orig_idx] = running_max
    return adjusted


def compare_systems(
    per_query_scores: Mapping[str, Mapping[str, float]],
    *,
    query_ids: Sequence[str],
    planned_comparisons: Sequence[tuple[str, str]],
    exploratory_comparisons: Sequence[tuple[str, str]] = (),
    metric: str = "nDCG@10",
    n_resamples: int = DEFAULT_N_RESAMPLES,
    alpha: float = DEFAULT_ALPHA,
    seed: int = DEFAULT_STATS_SEED,
) -> list[ComparisonStats]:
    """Run paired bootstrap CI, randomisation p-values, and Holm correction on planned comparisons."""
    if not query_ids:
        raise ValueError("query_ids must be non-empty")

    planned_raw: list[tuple[str, str, BootstrapCI, float]] = []
    for baseline, system in planned_comparisons:
        base_vec = [float(per_query_scores[baseline][qid]) for qid in query_ids]
        sys_vec = [float(per_query_scores[system][qid]) for qid in query_ids]
        ci = paired_bootstrap_ci(base_vec, sys_vec, n_resamples=n_resamples, alpha=alpha, seed=seed)
        p_val = paired_randomisation_test(base_vec, sys_vec, n_resamples=n_resamples, seed=seed)
        planned_raw.append((baseline, system, ci, p_val))

    adjusted_p = holm_correction([item[3] for item in planned_raw])

    results: list[ComparisonStats] = []
    for (baseline, system, ci, p_val), p_holm in zip(planned_raw, adjusted_p, strict=True):
        is_sig = p_holm < alpha
        summary = f"detectable difference (Holm p={p_holm:.4f} < {alpha})" if is_sig else "no detectable difference"
        results.append(
            ComparisonStats(
                baseline=baseline,
                system=system,
                metric=metric,
                planned=True,
                n_queries=len(query_ids),
                diff=ci.diff,
                ci_low=ci.ci_low,
                ci_high=ci.ci_high,
                p_value=p_val,
                p_holm=p_holm,
                significant=is_sig,
                summary=summary,
            )
        )

    for baseline, system in exploratory_comparisons:
        base_vec = [float(per_query_scores[baseline][qid]) for qid in query_ids]
        sys_vec = [float(per_query_scores[system][qid]) for qid in query_ids]
        ci = paired_bootstrap_ci(base_vec, sys_vec, n_resamples=n_resamples, alpha=alpha, seed=seed)
        p_val = paired_randomisation_test(base_vec, sys_vec, n_resamples=n_resamples, seed=seed)
        summary = (
            f"exploratory (unadjusted p={p_val:.4f})" if p_val < alpha else "no detectable difference (exploratory)"
        )
        results.append(
            ComparisonStats(
                baseline=baseline,
                system=system,
                metric=metric,
                planned=False,
                n_queries=len(query_ids),
                diff=ci.diff,
                ci_low=ci.ci_low,
                ci_high=ci.ci_high,
                p_value=p_val,
                p_holm=None,
                significant=False,
                summary=summary,
            )
        )

    return results


NO_ROUND_2_MESSAGE = (
    "No round 2 grades found: after at least 10 days, the author regrades a random 10% blind "
    "(python -m eval.label_app --mode regrade)."
)


class RoundAgreementResult(BaseModel):
    """Self-agreement (linear-weighted Cohen's kappa) between round 1 and round 2 grades."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["computed", "no_round_2"]
    kappa: float | None = Field(default=None, ge=-1.0, le=1.0)
    paired_count: int = Field(ge=0)
    round1_count: int = Field(ge=0)
    round2_count: int = Field(ge=0)
    interpretation: str
    message: str


def linear_weighted_kappa(
    round1_grades: Sequence[int],
    round2_grades: Sequence[int],
    *,
    min_grade: int = 0,
    max_grade: int = 3,
) -> float:
    """Compute linear-weighted Cohen's kappa between paired ordinal grades in `[min_grade, max_grade]`."""
    if max_grade <= min_grade:
        raise ValueError(f"max_grade ({max_grade}) must be > min_grade ({min_grade})")
    if len(round1_grades) != len(round2_grades):
        raise ValueError(
            f"Paired grade sequences must have identical length ({len(round1_grades)} != {len(round2_grades)})"
        )
    if not round1_grades:
        raise ValueError("At least one paired item is required to compute weighted kappa")

    k = max_grade - min_grade + 1
    observed = np.zeros((k, k), dtype=np.float64)
    for g1, g2 in zip(round1_grades, round2_grades, strict=True):
        if isinstance(g1, bool) or isinstance(g2, bool) or not isinstance(g1, int) or not isinstance(g2, int):
            raise TypeError("Grades must be integers")
        if g1 < min_grade or g1 > max_grade or g2 < min_grade or g2 > max_grade:
            raise ValueError(f"Grades must lie in [{min_grade}, {max_grade}], got ({g1}, {g2})")
        observed[g1 - min_grade, g2 - min_grade] += 1.0

    n = float(len(round1_grades))
    row_marginals = np.sum(observed, axis=1)
    col_marginals = np.sum(observed, axis=0)
    expected = np.outer(row_marginals, col_marginals) / n

    indices = np.arange(k, dtype=np.float64)
    weights = np.abs(indices[:, None] - indices[None, :]) / float(k - 1)

    d_obs = float(np.sum(weights * observed)) / n
    d_exp = float(np.sum(weights * expected)) / n
    if d_exp <= 1e-12:
        return 1.0 if d_obs <= 1e-12 else 0.0
    kappa = 1.0 - (d_obs / d_exp)
    return max(-1.0, min(1.0, float(kappa)))


def _qrel_field(entry: Any, key: str) -> Any:
    if isinstance(entry, Mapping):
        return entry[key]
    return getattr(entry, key)


def compute_regrade_kappa(
    qrels: Sequence[Any],
    *,
    query_ids: set[str] | None = None,
) -> RoundAgreementResult:
    """Compute linear-weighted kappa between round 1 and round 2 grades from qrels entries."""
    round1_by_pair: dict[tuple[str, int], int] = {}
    round2_by_pair: dict[tuple[str, int], int] = {}

    for entry in qrels:
        qid = str(_qrel_field(entry, "query_id"))
        if query_ids is not None and qid not in query_ids:
            continue
        pid = int(_qrel_field(entry, "posting_id"))
        grade = int(_qrel_field(entry, "grade"))
        rnd = int(_qrel_field(entry, "round"))
        pair = (qid, pid)
        if rnd == 1:
            round1_by_pair[pair] = grade
        elif rnd == 2:
            round2_by_pair[pair] = grade

    paired_keys = sorted(set(round1_by_pair) & set(round2_by_pair))
    if not round2_by_pair or not paired_keys:
        return RoundAgreementResult(
            status="no_round_2",
            kappa=None,
            paired_count=0,
            round1_count=len(round1_by_pair),
            round2_count=len(round2_by_pair),
            interpretation="not computed",
            message=NO_ROUND_2_MESSAGE,
        )

    r1 = [round1_by_pair[k] for k in paired_keys]
    r2 = [round2_by_pair[k] for k in paired_keys]
    kappa = linear_weighted_kappa(r1, r2)
    if kappa >= 0.6:
        interp = "acceptable (>= 0.60 target)"
    elif kappa >= 0.5:
        interp = "moderate (0.50-0.60; consider tightening labelling rules)"
    else:
        interp = "low (< 0.50; tighten labelling rules and regrade before trusting metrics)"

    return RoundAgreementResult(
        status="computed",
        kappa=kappa,
        paired_count=len(paired_keys),
        round1_count=len(round1_by_pair),
        round2_count=len(round2_by_pair),
        interpretation=interp,
        message=f"Linear-weighted kappa = {kappa:.4f} over {len(paired_keys)} paired regrades ({interp}).",
    )
