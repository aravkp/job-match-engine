"""Offline extraction evaluation comparing rules, LLM (1/request), and LLM (8/request)."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from psycopg import Connection
from psycopg.rows import TupleRow
from psycopg_pool import ConnectionPool
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from eval.snapshot import (
    DEFAULT_SNAPSHOT_MANIFEST_PATH,
    DEFAULT_SNAPSHOT_PARQUET_PATH,
    SnapshotIntegrityError,
    SnapshotPosting,
    current_git_commit,
    load_snapshot,
)
from jobmatch.config import PROJECT_ROOT, ExtractionConfig, FxConfig, LimitsConfig, load_config, load_fx, load_limits
from jobmatch.db.pool import create_pool
from jobmatch.extraction.batching import LlmBatchInput, extract_batch_with_llm
from jobmatch.extraction.llm import (
    PROMPT_VERSION,
    LlmPostingExtraction,
    SalaryPeriod,
    verify_and_convert_extraction,
)
from jobmatch.extraction.rules import convert_salary_bounds_to_inr, extract_rules_from_posting
from jobmatch.extraction.skills import canonicalize_skill
from jobmatch.ingest.normalize import normalize_company
from jobmatch.llm.base import LLMClient
from jobmatch.llm.cache import LlmCache
from jobmatch.llm.gemini import build_llm_client
from jobmatch.models.extraction import (
    ExtractedFields,
    Seniority,
    VisaSponsorship,
    _clean_country_list,
    _clean_optional_str,
    _clean_text_list,
)
from jobmatch.models.posting import NormalizedPosting, RemoteType, SourceKind

DEFAULT_EXTRACTION_LABELS_PATH = PROJECT_ROOT / "eval" / "labels" / "extraction.jsonl"
DEFAULT_EXTRACTION_RESULTS_PATH = PROJECT_ROOT / "eval" / "results" / "extraction.json"

ExtractorSystem = Literal["rules", "llm_batch_1", "llm_batch_8"]
EXTRACTOR_SYSTEM_DISPLAY_NAMES: dict[str, str] = {
    "rules": "Rules",
    "llm_batch_1": "LLM (1/req)",
    "llm_batch_8": "LLM (8/req)",
}

SENIORITY_CLASSES: tuple[str, ...] = ("intern", "entry", "mid", "senior", "staff_plus", "manager", "unknown")
REMOTE_TYPE_CLASSES: tuple[str, ...] = ("remote", "hybrid", "onsite", "unknown")
VISA_CLASSES: tuple[str, ...] = ("yes", "no", "unknown")

SALARY_TOLERANCE = 0.05
BATCH_1_PROMPT_SUFFIX = "-batch1"
BATCH_8_PROMPT_SUFFIX = ""


class MissingExtractionLabelsError(FileNotFoundError):
    """Raised when eval/labels/extraction.jsonl (or an overridden labels file) is missing."""


class MissingCachedExtractionError(RuntimeError):
    """Raised when cached LLM extraction outputs are missing and cannot be generated."""


class ExtractionLabelIntegrityError(ValueError):
    """Raised when an extraction label mismatches its posting or has invalid structure."""


def batch_prompt_version(base_prompt_version: str = PROMPT_VERSION, *, batch_size: int) -> str:
    """Return the prompt_version tag used to keep 1-per-request and 8-per-request caches separate."""
    if batch_size == 1:
        return f"{base_prompt_version}{BATCH_1_PROMPT_SUFFIX}"
    return f"{base_prompt_version}{BATCH_8_PROMPT_SUFFIX}"


def normalize_skill_set(skills: Sequence[str]) -> set[str]:
    """Map raw or canonical skill strings through alias normalization into a lowercase set."""
    out: set[str] = set()
    for raw in skills:
        cleaned = " ".join(raw.strip().split())
        if not cleaned:
            continue
        mapped = canonicalize_skill(cleaned)
        slug = mapped if mapped is not None else cleaned.casefold()
        if slug:
            out.add(slug)
    return out


class ExtractionLabel(BaseModel):
    """One hand-labelled posting record from eval/labels/extraction.jsonl (no posting text)."""

    model_config = ConfigDict(extra="forbid")

    posting_id: int = Field(gt=0)
    content_hash: str | None = None
    source_kind: str | None = None
    title_norm: str | None = None
    role_family: str | None = None
    seniority: Seniority | None = None
    min_years: int | None = Field(default=None, ge=0, le=50)
    remote_type: RemoteType | None = None
    countries: list[str] | None = None
    cities: list[str] | None = None
    eligible_countries: list[str] | None = None
    salary_min_inr: int | None = Field(default=None, ge=0)
    salary_max_inr: int | None = Field(default=None, ge=0)
    salary_min_amount: float | None = Field(default=None, ge=0.0)
    salary_max_amount: float | None = Field(default=None, ge=0.0)
    salary_currency: str | None = None
    salary_period: SalaryPeriod | None = None
    visa_sponsorship: VisaSponsorship | None = None
    skills: list[str] = Field(default_factory=list)
    labelled_at: str = ""
    grader: str = ""

    @field_validator("content_hash", "source_kind", "title_norm", "role_family", "salary_currency", mode="before")
    @classmethod
    def _clean_strings(cls, value: object) -> object:
        return _clean_optional_str(value)

    @field_validator("salary_currency")
    @classmethod
    def _upper_currency(cls, value: str | None) -> str | None:
        return value.upper() if value is not None else None

    @field_validator("countries")
    @classmethod
    def _validate_countries(cls, value: list[str] | None) -> list[str] | None:
        return _clean_country_list(value, allow_wildcard=False)

    @field_validator("eligible_countries")
    @classmethod
    def _validate_eligible_countries(cls, value: list[str] | None) -> list[str] | None:
        return _clean_country_list(value, allow_wildcard=True)

    @field_validator("cities")
    @classmethod
    def _validate_cities(cls, value: list[str] | None) -> list[str] | None:
        return _clean_text_list(value)

    @field_validator("skills")
    @classmethod
    def _validate_skills(cls, value: list[str]) -> list[str]:
        return sorted(normalize_skill_set(value))

    @model_validator(mode="after")
    def _validate_bounds(self) -> ExtractionLabel:
        if (
            self.salary_min_inr is not None
            and self.salary_max_inr is not None
            and self.salary_min_inr > self.salary_max_inr
        ):
            raise ValueError("salary_min_inr must be <= salary_max_inr")
        if (
            self.salary_min_amount is not None
            and self.salary_max_amount is not None
            and self.salary_min_amount > self.salary_max_amount
        ):
            raise ValueError("salary_min_amount must be <= salary_max_amount")
        return self

    def resolved_salary_inr(
        self,
        *,
        fx: FxConfig | None = None,
        extraction_config: ExtractionConfig | None = None,
    ) -> tuple[int | None, int | None]:
        """Return annual INR salary bounds, converting raw amount/currency/period if INR bounds are unset."""
        if self.salary_min_inr is not None or self.salary_max_inr is not None:
            return self.salary_min_inr, self.salary_max_inr
        if self.salary_min_amount is None and self.salary_max_amount is None:
            return None, None
        converted = convert_salary_bounds_to_inr(
            self.salary_min_amount,
            self.salary_max_amount,
            currency=self.salary_currency,
            period=self.salary_period,
            original_text=None,
            fx=fx,
            extraction_config=extraction_config,
        )
        return converted.min_inr, converted.max_inr

    def to_extracted_fields(
        self,
        *,
        fx: FxConfig | None = None,
        extraction_config: ExtractionConfig | None = None,
    ) -> ExtractedFields:
        """Convert this ground-truth label into `ExtractedFields` after FX/period conversion."""
        sal_min, sal_max = self.resolved_salary_inr(fx=fx, extraction_config=extraction_config)
        return ExtractedFields(
            title_norm=self.title_norm.casefold() if self.title_norm is not None else None,
            role_family=self.role_family.casefold() if self.role_family is not None else None,
            seniority=self.seniority,
            min_years=self.min_years,
            remote_type=self.remote_type,
            countries=self.countries,
            cities=self.cities,
            eligible_countries=self.eligible_countries,
            salary_min_inr=sal_min,
            salary_max_inr=sal_max,
            salary_currency=self.salary_currency,
            salary_period=self.salary_period,
            visa_sponsorship=self.visa_sponsorship,
            skills=list(self.skills),
        )


class SetFieldMetrics(BaseModel):
    """Micro-averaged set precision, recall, F1, and invented count for a set-valued field."""

    model_config = ConfigDict(extra="forbid")

    precision: float = Field(ge=0.0, le=1.0)
    recall: float = Field(ge=0.0, le=1.0)
    f1: float = Field(ge=0.0, le=1.0)
    tp: int = Field(ge=0)
    fp: int = Field(ge=0)
    fn: int = Field(ge=0)
    invented: int = Field(ge=0)
    unknown_gold_count: int = Field(ge=0)


class ClassMetrics(BaseModel):
    """Precision, recall, F1, and support for one class (including 'unknown')."""

    model_config = ConfigDict(extra="forbid")

    precision: float = Field(ge=0.0, le=1.0)
    recall: float = Field(ge=0.0, le=1.0)
    f1: float = Field(ge=0.0, le=1.0)
    support: int = Field(ge=0)
    predicted: int = Field(ge=0)


class ClassificationFieldMetrics(BaseModel):
    """Accuracy, macro F1, per-class F1 (including 'unknown'), and invented count."""

    model_config = ConfigDict(extra="forbid")

    accuracy: float = Field(ge=0.0, le=1.0)
    macro_f1: float = Field(ge=0.0, le=1.0)
    total: int = Field(ge=0)
    correct: int = Field(ge=0)
    invented: int = Field(ge=0)
    unknown_gold_count: int = Field(ge=0)
    per_class: dict[str, ClassMetrics]


class ScalarFieldMetrics(BaseModel):
    """Exact-match precision/recall/F1 on stated values, overall accuracy, and invented count."""

    model_config = ConfigDict(extra="forbid")

    precision: float = Field(ge=0.0, le=1.0)
    recall: float = Field(ge=0.0, le=1.0)
    f1: float = Field(ge=0.0, le=1.0)
    accuracy: float = Field(ge=0.0, le=1.0)
    tp: int = Field(ge=0)
    fp: int = Field(ge=0)
    fn: int = Field(ge=0)
    invented: int = Field(ge=0)
    unknown_gold_count: int = Field(ge=0)


class SalaryMetrics(BaseModel):
    """Annual INR salary evaluation within 5% tolerance after FX/period conversion."""

    model_config = ConfigDict(extra="forbid")

    within_5pct_rate: float = Field(ge=0.0, le=1.0)
    precision: float = Field(ge=0.0, le=1.0)
    recall: float = Field(ge=0.0, le=1.0)
    f1: float = Field(ge=0.0, le=1.0)
    accuracy: float = Field(ge=0.0, le=1.0)
    gold_has_salary: int = Field(ge=0)
    pred_has_salary: int = Field(ge=0)
    within_5pct_count: int = Field(ge=0)
    both_unknown_count: int = Field(ge=0)
    invented: int = Field(ge=0)
    unknown_gold_count: int = Field(ge=0)


class InventedValuesBreakdown(BaseModel):
    """Counts of postings where gold is unknown/absent and the extractor output a value."""

    model_config = ConfigDict(extra="forbid")

    total_invented: int = Field(ge=0)
    by_field: dict[str, int] = Field(default_factory=dict)


class ExtractorEvalMetrics(BaseModel):
    """All per-field extraction metrics for one extractor system."""

    model_config = ConfigDict(extra="forbid")

    system: ExtractorSystem
    display_name: str
    posting_count: int = Field(ge=0)
    requests_made: int = Field(default=0, ge=0)
    cache_hits: int = Field(default=0, ge=0)
    skills: SetFieldMetrics
    seniority: ClassificationFieldMetrics
    remote_type: ClassificationFieldMetrics
    visa_sponsorship: ClassificationFieldMetrics
    countries: SetFieldMetrics
    eligible_countries: SetFieldMetrics
    cities: SetFieldMetrics
    salary: SalaryMetrics
    title_norm: ScalarFieldMetrics
    role_family: ScalarFieldMetrics
    min_years: ScalarFieldMetrics
    invented_values: InventedValuesBreakdown


class ExtractionEvalResult(BaseModel):
    """Full structured output of an extraction evaluation run."""

    model_config = ConfigDict(extra="forbid")

    schema_version: int = 1
    created_at: datetime
    git_commit: str
    model: str
    prompt_version_batch_1: str
    prompt_version_batch_8: str
    snapshot_sha256: str | None = None
    is_synthetic: bool = False
    posting_count: int = Field(ge=1)
    by_source: dict[str, int] = Field(default_factory=dict)
    systems: list[ExtractorEvalMetrics]


def _f1(precision: float, recall: float) -> float:
    denom = precision + recall
    return (2.0 * precision * recall / denom) if denom > 0.0 else 0.0


def compute_set_metrics(
    gold_sets: Sequence[set[str]],
    pred_sets: Sequence[set[str]],
) -> SetFieldMetrics:
    """Compute micro-averaged set precision, recall, F1, and invented count across postings."""
    if len(gold_sets) != len(pred_sets):
        raise ValueError("gold_sets and pred_sets must have the same length")
    tp = 0
    fp = 0
    fn = 0
    invented = 0
    unknown_gold_count = 0
    for gold, pred in zip(gold_sets, pred_sets, strict=True):
        tp += len(gold & pred)
        fp += len(pred - gold)
        fn += len(gold - pred)
        if not gold:
            unknown_gold_count += 1
            if pred:
                invented += 1
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    return SetFieldMetrics(
        precision=precision,
        recall=recall,
        f1=_f1(precision, recall),
        tp=tp,
        fp=fp,
        fn=fn,
        invented=invented,
        unknown_gold_count=unknown_gold_count,
    )


def compute_classification_metrics(
    gold_values: Sequence[str | None],
    pred_values: Sequence[str | None],
    *,
    classes: Sequence[str],
    unknown_label: str = "unknown",
) -> ClassificationFieldMetrics:
    """Compute accuracy, per-class P/R/F1 with 'unknown' as a class, and invented count."""
    if len(gold_values) != len(pred_values):
        raise ValueError("gold_values and pred_values must have the same length")
    allowed = set(classes)
    if unknown_label not in allowed:
        raise ValueError(f"classes must include {unknown_label!r}")

    norm_gold = [unknown_label if g is None else g for g in gold_values]
    norm_pred = [unknown_label if p is None else p for p in pred_values]
    for val in [*norm_gold, *norm_pred]:
        if val not in allowed:
            raise ValueError(f"Unexpected class label {val!r}; expected one of {sorted(allowed)}")

    total = len(norm_gold)
    correct = sum(1 for g, p in zip(norm_gold, norm_pred, strict=True) if g == p)
    accuracy = (correct / total) if total > 0 else 0.0

    unknown_gold_count = sum(1 for g in norm_gold if g == unknown_label)
    invented = sum(1 for g, p in zip(norm_gold, norm_pred, strict=True) if g == unknown_label and p != unknown_label)

    per_class: dict[str, ClassMetrics] = {}
    active_f1s: list[float] = []
    for cls_name in classes:
        tp = sum(1 for g, p in zip(norm_gold, norm_pred, strict=True) if g == cls_name and p == cls_name)
        fp = sum(1 for g, p in zip(norm_gold, norm_pred, strict=True) if g != cls_name and p == cls_name)
        fn = sum(1 for g, p in zip(norm_gold, norm_pred, strict=True) if g == cls_name and p != cls_name)
        support = tp + fn
        predicted = tp + fp
        prec = (tp / predicted) if predicted > 0 else 0.0
        rec = (tp / support) if support > 0 else 0.0
        cls_f1 = _f1(prec, rec)
        per_class[cls_name] = ClassMetrics(
            precision=prec,
            recall=rec,
            f1=cls_f1,
            support=support,
            predicted=predicted,
        )
        if support > 0 or predicted > 0:
            active_f1s.append(cls_f1)

    macro_f1 = (sum(active_f1s) / len(active_f1s)) if active_f1s else 0.0
    return ClassificationFieldMetrics(
        accuracy=accuracy,
        macro_f1=macro_f1,
        total=total,
        correct=correct,
        invented=invented,
        unknown_gold_count=unknown_gold_count,
        per_class=per_class,
    )


def compute_scalar_metrics(
    gold_values: Sequence[str | int | None],
    pred_values: Sequence[str | int | None],
) -> ScalarFieldMetrics:
    """Compute exact-match P/R/F1 on non-null values, overall accuracy, and invented count."""
    if len(gold_values) != len(pred_values):
        raise ValueError("gold_values and pred_values must have the same length")
    tp = 0
    fp = 0
    fn = 0
    tn = 0
    invented = 0
    unknown_gold_count = 0
    for gold, pred in zip(gold_values, pred_values, strict=True):
        if gold is None and pred is None:
            tn += 1
            unknown_gold_count += 1
        elif gold is None and pred is not None:
            fp += 1
            invented += 1
            unknown_gold_count += 1
        elif gold is not None and pred is None:
            fn += 1
        elif gold == pred:
            tp += 1
        else:
            fp += 1
            fn += 1

    total = len(gold_values)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    accuracy = (tp + tn) / total if total > 0 else 0.0
    return ScalarFieldMetrics(
        precision=precision,
        recall=recall,
        f1=_f1(precision, recall),
        accuracy=accuracy,
        tp=tp,
        fp=fp,
        fn=fn,
        invented=invented,
        unknown_gold_count=unknown_gold_count,
    )


def _bound_within_tolerance(gold_val: int | None, pred_val: int | None, *, tolerance: float = SALARY_TOLERANCE) -> bool:
    if gold_val is None and pred_val is None:
        return True
    if gold_val is None or pred_val is None:
        return False
    if gold_val == 0:
        return pred_val == 0
    return abs(pred_val - gold_val) / gold_val <= tolerance + 1e-12


def salary_within_5pct(
    gold_min: int | None,
    gold_max: int | None,
    pred_min: int | None,
    pred_max: int | None,
) -> bool:
    """Return True when both gold and predicted salaries are present and within 5% in annual INR."""
    gold_has = gold_min is not None or gold_max is not None
    pred_has = pred_min is not None or pred_max is not None
    if not gold_has or not pred_has:
        return False

    eff_g_min, eff_g_max = gold_min, gold_max
    eff_p_min, eff_p_max = pred_min, pred_max
    # Treat single-point salary (v, None) and (v, v) symmetrically so LLM single values match rules.
    if (
        eff_g_min is not None
        and eff_g_max is not None
        and eff_g_min == eff_g_max
        and eff_p_min is not None
        and eff_p_max is None
    ):
        eff_p_max = eff_p_min
    elif (
        eff_g_min is not None
        and eff_g_max is None
        and eff_p_min is not None
        and eff_p_max is not None
        and eff_p_min == eff_p_max
    ):
        eff_g_max = eff_g_min

    return _bound_within_tolerance(eff_g_min, eff_p_min) and _bound_within_tolerance(eff_g_max, eff_p_max)


def compute_salary_metrics(
    gold_bounds: Sequence[tuple[int | None, int | None]],
    pred_bounds: Sequence[tuple[int | None, int | None]],
) -> SalaryMetrics:
    """Compute within-5% salary precision, recall, F1, overall accuracy, and invented count."""
    if len(gold_bounds) != len(pred_bounds):
        raise ValueError("gold_bounds and pred_bounds must have the same length")

    gold_has_salary = 0
    pred_has_salary = 0
    within_5pct_count = 0
    both_unknown_count = 0
    invented = 0
    unknown_gold_count = 0

    for (g_min, g_max), (p_min, p_max) in zip(gold_bounds, pred_bounds, strict=True):
        g_has = g_min is not None or g_max is not None
        p_has = p_min is not None or p_max is not None
        if g_has:
            gold_has_salary += 1
        else:
            unknown_gold_count += 1
            if p_has:
                invented += 1
            else:
                both_unknown_count += 1
        if p_has:
            pred_has_salary += 1
        if g_has and p_has and salary_within_5pct(g_min, g_max, p_min, p_max):
            within_5pct_count += 1

    total = len(gold_bounds)
    recall = (within_5pct_count / gold_has_salary) if gold_has_salary > 0 else 0.0
    precision = (within_5pct_count / pred_has_salary) if pred_has_salary > 0 else 0.0
    accuracy = ((within_5pct_count + both_unknown_count) / total) if total > 0 else 0.0
    return SalaryMetrics(
        within_5pct_rate=recall,
        precision=precision,
        recall=recall,
        f1=_f1(precision, recall),
        accuracy=accuracy,
        gold_has_salary=gold_has_salary,
        pred_has_salary=pred_has_salary,
        within_5pct_count=within_5pct_count,
        both_unknown_count=both_unknown_count,
        invented=invented,
        unknown_gold_count=unknown_gold_count,
    )


def score_extracted_fields(
    *,
    system: ExtractorSystem,
    gold_fields: Sequence[ExtractedFields],
    pred_fields: Sequence[ExtractedFields],
    requests_made: int = 0,
    cache_hits: int = 0,
) -> ExtractorEvalMetrics:
    """Compute all extraction eval metrics for one system given aligned gold and predicted `ExtractedFields`."""
    if len(gold_fields) != len(pred_fields):
        raise ValueError("gold_fields and pred_fields must have the same length")

    skills = compute_set_metrics(
        [normalize_skill_set(g.skills) for g in gold_fields],
        [normalize_skill_set(p.skills) for p in pred_fields],
    )
    seniority = compute_classification_metrics(
        [g.seniority for g in gold_fields],
        [p.seniority for p in pred_fields],
        classes=SENIORITY_CLASSES,
    )
    remote_type = compute_classification_metrics(
        [g.remote_type for g in gold_fields],
        [p.remote_type for p in pred_fields],
        classes=REMOTE_TYPE_CLASSES,
    )
    visa_sponsorship = compute_classification_metrics(
        [g.visa_sponsorship for g in gold_fields],
        [p.visa_sponsorship for p in pred_fields],
        classes=VISA_CLASSES,
    )
    countries = compute_set_metrics(
        [set(g.countries or ()) for g in gold_fields],
        [set(p.countries or ()) for p in pred_fields],
    )
    eligible_countries = compute_set_metrics(
        [set(g.eligible_countries or ()) for g in gold_fields],
        [set(p.eligible_countries or ()) for p in pred_fields],
    )
    cities = compute_set_metrics(
        [{c.casefold() for c in (g.cities or ())} for g in gold_fields],
        [{c.casefold() for c in (p.cities or ())} for p in pred_fields],
    )
    salary = compute_salary_metrics(
        [(g.salary_min_inr, g.salary_max_inr) for g in gold_fields],
        [(p.salary_min_inr, p.salary_max_inr) for p in pred_fields],
    )
    title_norm = compute_scalar_metrics(
        [g.title_norm.casefold() if g.title_norm is not None else None for g in gold_fields],
        [p.title_norm.casefold() if p.title_norm is not None else None for p in pred_fields],
    )
    role_family = compute_scalar_metrics(
        [g.role_family.casefold() if g.role_family is not None else None for g in gold_fields],
        [p.role_family.casefold() if p.role_family is not None else None for p in pred_fields],
    )
    min_years = compute_scalar_metrics(
        [g.min_years for g in gold_fields],
        [p.min_years for p in pred_fields],
    )

    by_field = {
        "skills": skills.invented,
        "seniority": seniority.invented,
        "remote_type": remote_type.invented,
        "visa_sponsorship": visa_sponsorship.invented,
        "countries": countries.invented,
        "eligible_countries": eligible_countries.invented,
        "cities": cities.invented,
        "salary": salary.invented,
        "title_norm": title_norm.invented,
        "role_family": role_family.invented,
        "min_years": min_years.invented,
    }
    invented_values = InventedValuesBreakdown(
        total_invented=sum(by_field.values()),
        by_field=by_field,
    )

    return ExtractorEvalMetrics(
        system=system,
        display_name=EXTRACTOR_SYSTEM_DISPLAY_NAMES.get(system, system),
        posting_count=len(gold_fields),
        requests_made=requests_made,
        cache_hits=cache_hits,
        skills=skills,
        seniority=seniority,
        remote_type=remote_type,
        visa_sponsorship=visa_sponsorship,
        countries=countries,
        eligible_countries=eligible_countries,
        cities=cities,
        salary=salary,
        title_norm=title_norm,
        role_family=role_family,
        min_years=min_years,
        invented_values=invented_values,
    )


def load_extraction_labels(labels_path: Path = DEFAULT_EXTRACTION_LABELS_PATH) -> list[ExtractionLabel]:
    """Load hand-labelled extraction ground truth from JSONL, or stop clearly when missing."""
    if not labels_path.is_file():
        raise MissingExtractionLabelsError(
            f"Extraction labels file not found: {labels_path}. "
            "The author labels 80-150 postings by hand (for example with "
            "`streamlit run eval/label_app.py -- --mode extraction`) before running extraction eval."
        )

    labels: list[ExtractionLabel] = []
    seen_ids: set[int] = set()
    for line_no, raw_line in enumerate(labels_path.read_text(encoding="utf-8").splitlines(), start=1):
        stripped = raw_line.strip()
        if not stripped:
            continue
        try:
            raw_obj = json.loads(stripped)
            label = ExtractionLabel.model_validate(raw_obj)
        except (json.JSONDecodeError, ValidationError) as exc:
            raise ExtractionLabelIntegrityError(f"Invalid extraction label at {labels_path}:{line_no}: {exc}") from exc
        if label.posting_id in seen_ids:
            raise ExtractionLabelIntegrityError(
                f"Duplicate posting_id={label.posting_id} in extraction labels ({labels_path}:{line_no})"
            )
        seen_ids.add(label.posting_id)
        labels.append(label)

    if not labels:
        raise ExtractionLabelIntegrityError(
            f"Extraction labels file {labels_path} is empty. The author labels 80-150 postings by hand."
        )
    return labels


def _as_source_kind(value: object) -> SourceKind | None:
    if value == "greenhouse":
        return "greenhouse"
    if value == "ashby":
        return "ashby"
    if value == "lever":
        return "lever"
    if value == "hn":
        return "hn"
    return None


def snapshot_posting_to_normalized(posting: SnapshotPosting, *, pay: str | None = None) -> NormalizedPosting:
    """Convert a `SnapshotPosting` to a `NormalizedPosting` for rules/LLM extraction."""
    return NormalizedPosting(
        external_id=posting.external_id,
        url=posting.url,
        apply_url=posting.apply_url,
        title=posting.title,
        company=posting.company,
        company_norm=posting.company_norm,
        location_raw=posting.location_raw,
        description=posting.description,
        pay=pay,
        posted_at=posting.posted_at,
        source_kind=_as_source_kind(posting.source_kind),
        remote_type=posting.remote_type,
        content_hash=posting.content_hash,
    )


def load_postings_for_extraction_eval(
    *,
    snapshot_path: Path = DEFAULT_SNAPSHOT_PARQUET_PATH,
    manifest_path: Path = DEFAULT_SNAPSHOT_MANIFEST_PATH,
    postings_path: Path | None = None,
) -> tuple[dict[int, NormalizedPosting], dict[int, str], str | None, bool]:
    """Load postings keyed by posting_id from a JSONL smoke file or verified corpus snapshot."""
    if postings_path is not None:
        if not postings_path.is_file():
            raise FileNotFoundError(f"Postings file not found: {postings_path}")
        by_id: dict[int, NormalizedPosting] = {}
        sources_by_id: dict[int, str] = {}
        is_synthetic = False
        for raw_line in postings_path.read_text(encoding="utf-8").splitlines():
            stripped = raw_line.strip()
            if not stripped:
                continue
            raw = json.loads(stripped)
            pid = int(raw["posting_id"])
            source_kind = str(raw.get("source_kind") or "synthetic")
            if source_kind == "synthetic":
                is_synthetic = True
            title = str(raw["title"])
            company = str(raw["company"])
            location_raw = str(raw["location_raw"]) if raw.get("location_raw") is not None else None
            description = str(raw["description"])
            pay = str(raw["pay"]) if raw.get("pay") is not None else None
            raw_hash = raw.get("content_hash")
            if isinstance(raw_hash, str) and raw_hash.strip():
                chash = bytes.fromhex(raw_hash.strip())
            else:
                chash = hashlib.sha256(
                    f"{title}|{company}|{location_raw or ''}|{description}|{pay or ''}".encode()
                ).digest()
            by_id[pid] = NormalizedPosting(
                external_id=str(raw.get("external_id") or f"p-{pid}"),
                url=str(raw.get("url") or f"https://example.invalid/jobs/{pid}"),
                apply_url=str(raw["apply_url"]) if raw.get("apply_url") is not None else None,
                title=title,
                company=company,
                company_norm=str(raw.get("company_norm") or normalize_company(company)),
                location_raw=location_raw,
                description=description,
                pay=pay,
                source_kind=_as_source_kind(source_kind),
                remote_type=raw.get("remote_type"),
                content_hash=chash,
            )
            sources_by_id[pid] = source_kind
        return by_id, sources_by_id, None, is_synthetic

    snapshot = load_snapshot(parquet_path=snapshot_path, manifest_path=manifest_path)
    by_id = {p.posting_id: snapshot_posting_to_normalized(p) for p in snapshot.postings}
    sources_by_id = {p.posting_id: p.source_kind for p in snapshot.postings}
    return by_id, sources_by_id, snapshot.manifest.parquet_sha256, snapshot.manifest.is_synthetic


def _resolve_llm_mode_fields(
    items: Sequence[LlmBatchInput],
    *,
    cache: LlmCache | None,
    client: LLMClient | None,
    model: str,
    prompt_version: str,
    batch_size: int,
    fx: FxConfig,
    limits: LimitsConfig,
    cache_only: bool,
) -> tuple[list[ExtractedFields], int, int]:
    """Resolve `ExtractedFields` for each item from cache, or via `client` when allowed."""
    ext_cfg = limits.extraction
    cached_by_id: dict[str, LlmPostingExtraction] = {}
    missing_items: list[LlmBatchInput] = []

    for item in items:
        cached = (
            cache.get(
                LlmPostingExtraction,
                model=model,
                prompt_version=prompt_version,
                purpose="extract",
                content_hash=item.posting.content_hash,
                contains_user_text=False,
            )
            if cache is not None
            else None
        )
        if cached is not None:
            cached_by_id[item.item_id] = cached
        else:
            missing_items.append(item)

    if missing_items and cache_only:
        has_key = client is not None and client.is_available
        key_note = "" if has_key else " and GEMINI_API_KEY is not set"
        raise MissingCachedExtractionError(
            f"Missing cached LLM extraction output for {len(missing_items)}/{len(items)} posting(s) "
            f"(batch_size={batch_size}, prompt_version={prompt_version!r}){key_note}."
        )

    if missing_items and (client is None or not client.is_available):
        raise MissingCachedExtractionError(
            f"Missing cached LLM extraction output for {len(missing_items)}/{len(items)} posting(s) "
            f"(batch_size={batch_size}, prompt_version={prompt_version!r}) and GEMINI_API_KEY is not set. "
            "Set GEMINI_API_KEY and run `make eval-llm` to populate llm_cache, or supply cached outputs."
        )

    requests_made = 0
    cache_hits = len(cached_by_id)
    fields_by_id: dict[str, ExtractedFields] = {}

    for item in items:
        if item.item_id in cached_by_id:
            fields_by_id[item.item_id] = verify_and_convert_extraction(
                cached_by_id[item.item_id],
                item.posting,
                fx=fx,
                extraction_config=ext_cfg,
            )

    if missing_items:
        if client is None:
            raise MissingCachedExtractionError("LLM client is missing for uncached extraction items.")
        summary = extract_batch_with_llm(
            missing_items,
            client,
            fx=fx,
            limits=limits,
            cache=cache,
            prompt_version=prompt_version,
            model=model,
            batch_size=batch_size,
        )
        requests_made = summary.requests_made
        cache_hits += summary.cache_hits
        failed = [
            f"{item.item_id}:{summary.outcomes[item.item_id].status}({summary.outcomes[item.item_id].error})"
            for item in missing_items
            if (
                summary.outcomes[item.item_id].status not in {"ok", "cached"}
                or summary.outcomes[item.item_id].fields is None
            )
        ]
        if failed:
            raise RuntimeError(
                f"LLM extraction failed for {len(failed)} item(s) at batch_size={batch_size}: {'; '.join(failed[:5])}"
            )
        for item in missing_items:
            outcome = summary.outcomes[item.item_id]
            if outcome.fields is None:
                raise RuntimeError(f"LLM extraction returned no fields for item_id={item.item_id!r}")
            fields_by_id[item.item_id] = outcome.fields

    ordered_fields = [fields_by_id[item.item_id] for item in items]
    return ordered_fields, requests_made, cache_hits


def evaluate_extraction(
    *,
    labels: Sequence[ExtractionLabel],
    postings_by_id: Mapping[int, NormalizedPosting],
    sources_by_id: Mapping[int, str] | None = None,
    cache: LlmCache | None = None,
    client: LLMClient | None = None,
    fx: FxConfig | None = None,
    limits: LimitsConfig | None = None,
    base_prompt_version: str = PROMPT_VERSION,
    model: str | None = None,
    cache_only: bool = False,
    snapshot_sha256: str | None = None,
    is_synthetic: bool = False,
) -> ExtractionEvalResult:
    """Evaluate rules, LLM (1/request), and LLM (8/request) against hand-labelled ground truth."""
    if not labels:
        raise ValueError("At least one extraction label is required")

    active_limits = load_limits() if limits is None else limits
    active_fx = load_fx() if fx is None else fx
    resolved_model = active_limits.llm.default_model if model is None else model.strip()
    active_limits.llm.get_model_limits(resolved_model)

    gold_fields: list[ExtractedFields] = []
    batch_items: list[LlmBatchInput] = []
    rules_preds: list[ExtractedFields] = []
    by_source: dict[str, int] = {}

    for label in labels:
        posting = postings_by_id.get(label.posting_id)
        if posting is None:
            raise ExtractionLabelIntegrityError(
                f"Label references posting_id={label.posting_id}, which is missing from the loaded corpus."
            )
        if label.content_hash is not None and label.content_hash.lower() != posting.content_hash.hex():
            raise ExtractionLabelIntegrityError(
                f"Content hash mismatch for posting_id={label.posting_id}: "
                f"label expects {label.content_hash}, corpus has {posting.content_hash.hex()}"
            )
        src_label = label.source_kind or (sources_by_id.get(label.posting_id) if sources_by_id else None) or "unknown"
        by_source[src_label] = by_source.get(src_label, 0) + 1

        gold_fields.append(label.to_extracted_fields(fx=active_fx, extraction_config=active_limits.extraction))
        batch_items.append(LlmBatchInput(item_id=str(label.posting_id), posting=posting, posting_id=label.posting_id))
        rules_preds.append(extract_rules_from_posting(posting, fx=active_fx))

    pv_b1 = batch_prompt_version(base_prompt_version, batch_size=1)
    pv_b8 = batch_prompt_version(base_prompt_version, batch_size=active_limits.extraction.batch_size)

    b1_preds, b1_reqs, b1_hits = _resolve_llm_mode_fields(
        batch_items,
        cache=cache,
        client=client,
        model=resolved_model,
        prompt_version=pv_b1,
        batch_size=1,
        fx=active_fx,
        limits=active_limits,
        cache_only=cache_only,
    )
    b8_preds, b8_reqs, b8_hits = _resolve_llm_mode_fields(
        batch_items,
        cache=cache,
        client=client,
        model=resolved_model,
        prompt_version=pv_b8,
        batch_size=active_limits.extraction.batch_size,
        fx=active_fx,
        limits=active_limits,
        cache_only=cache_only,
    )

    systems = [
        score_extracted_fields(system="rules", gold_fields=gold_fields, pred_fields=rules_preds),
        score_extracted_fields(
            system="llm_batch_1",
            gold_fields=gold_fields,
            pred_fields=b1_preds,
            requests_made=b1_reqs,
            cache_hits=b1_hits,
        ),
        score_extracted_fields(
            system="llm_batch_8",
            gold_fields=gold_fields,
            pred_fields=b8_preds,
            requests_made=b8_reqs,
            cache_hits=b8_hits,
        ),
    ]

    return ExtractionEvalResult(
        created_at=datetime.now(UTC),
        git_commit=current_git_commit(),
        model=resolved_model,
        prompt_version_batch_1=pv_b1,
        prompt_version_batch_8=pv_b8,
        snapshot_sha256=snapshot_sha256,
        is_synthetic=is_synthetic,
        posting_count=len(labels),
        by_source=dict(sorted(by_source.items())),
        systems=systems,
    )


def run_extraction_eval(
    *,
    labels_path: Path = DEFAULT_EXTRACTION_LABELS_PATH,
    snapshot_path: Path = DEFAULT_SNAPSHOT_PARQUET_PATH,
    manifest_path: Path = DEFAULT_SNAPSHOT_MANIFEST_PATH,
    postings_path: Path | None = None,
    database_url: str | None = None,
    cache: LlmCache | None = None,
    client: LLMClient | None = None,
    fx: FxConfig | None = None,
    limits: LimitsConfig | None = None,
    base_prompt_version: str = PROMPT_VERSION,
    model: str | None = None,
    cache_only: bool = False,
) -> ExtractionEvalResult:
    """Load labels & corpus, connect to `llm_cache` if available, and run extraction eval."""
    labels = load_extraction_labels(labels_path)
    postings_by_id, sources_by_id, snapshot_sha256, is_synthetic = load_postings_for_extraction_eval(
        snapshot_path=snapshot_path,
        manifest_path=manifest_path,
        postings_path=postings_path,
    )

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

        return evaluate_extraction(
            labels=labels,
            postings_by_id=postings_by_id,
            sources_by_id=sources_by_id,
            cache=active_cache,
            client=active_client,
            fx=fx,
            limits=active_limits,
            base_prompt_version=base_prompt_version,
            model=model,
            cache_only=cache_only,
            snapshot_sha256=snapshot_sha256,
            is_synthetic=is_synthetic,
        )
    finally:
        if pool is not None:
            pool.close(timeout=2.0)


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


def format_extraction_report(result: ExtractionEvalResult) -> str:
    """Format the per-field extraction metrics, per-class F1 (with unknown), and invented values."""
    lines: list[str] = []
    if result.is_synthetic:
        lines.append("MADE-UP SMOKE DATA - NOT A REAL EVALUATION RESULT")

    source_summary = ", ".join(f"{k}={v}" for k, v in result.by_source.items()) or "none"
    lines.append(
        f"Extraction eval | postings={result.posting_count} | model={result.model} | "
        f"sources=({source_summary}) | prompts=({result.prompt_version_batch_1}, {result.prompt_version_batch_8})"
    )

    headers = ["Field", "Metric", *(s.display_name for s in result.systems)]
    rows: list[list[str]] = [
        [
            "skills",
            "Precision / Recall / F1",
            *(f"{s.skills.precision:.4f} / {s.skills.recall:.4f} / {s.skills.f1:.4f}" for s in result.systems),
        ],
        [
            "seniority",
            "Accuracy / Macro-F1",
            *(f"{s.seniority.accuracy:.4f} / {s.seniority.macro_f1:.4f}" for s in result.systems),
        ],
        [
            "remote_type",
            "Accuracy / Macro-F1",
            *(f"{s.remote_type.accuracy:.4f} / {s.remote_type.macro_f1:.4f}" for s in result.systems),
        ],
        [
            "visa_sponsorship",
            "Accuracy / Macro-F1",
            *(f"{s.visa_sponsorship.accuracy:.4f} / {s.visa_sponsorship.macro_f1:.4f}" for s in result.systems),
        ],
        [
            "countries",
            "Set P / R / F1",
            *(f"{s.countries.precision:.4f} / {s.countries.recall:.4f} / {s.countries.f1:.4f}" for s in result.systems),
        ],
        [
            "eligible_countries",
            "Set P / R / F1",
            *(
                f"{s.eligible_countries.precision:.4f} / {s.eligible_countries.recall:.4f} / "
                f"{s.eligible_countries.f1:.4f}"
                for s in result.systems
            ),
        ],
        [
            "cities",
            "Set P / R / F1",
            *(f"{s.cities.precision:.4f} / {s.cities.recall:.4f} / {s.cities.f1:.4f}" for s in result.systems),
        ],
        [
            "salary",
            "Within 5% (R / P / F1)",
            *(
                f"{s.salary.within_5pct_rate:.4f} / {s.salary.precision:.4f} / {s.salary.f1:.4f}"
                for s in result.systems
            ),
        ],
        [
            "title_norm",
            "Exact P / R / F1",
            *(
                f"{s.title_norm.precision:.4f} / {s.title_norm.recall:.4f} / {s.title_norm.f1:.4f}"
                for s in result.systems
            ),
        ],
        [
            "role_family",
            "Exact P / R / F1",
            *(
                f"{s.role_family.precision:.4f} / {s.role_family.recall:.4f} / {s.role_family.f1:.4f}"
                for s in result.systems
            ),
        ],
        [
            "min_years",
            "Exact P / R / F1",
            *(f"{s.min_years.precision:.4f} / {s.min_years.recall:.4f} / {s.min_years.f1:.4f}" for s in result.systems),
        ],
    ]
    lines.extend(_format_table(headers, rows, right_align={2, 3, 4}))

    lines.append("Per-class F1 (including unknown):")
    for field_name, classes in (
        ("seniority", SENIORITY_CLASSES),
        ("remote_type", REMOTE_TYPE_CLASSES),
        ("visa_sponsorship", VISA_CLASSES),
    ):
        cls_headers = ["Class", *(s.display_name for s in result.systems)]
        cls_rows: list[list[str]] = []
        for cls_name in classes:
            cells: list[str] = []
            for sys_metrics in result.systems:
                field_obj: ClassificationFieldMetrics = getattr(sys_metrics, field_name)
                cm = field_obj.per_class[cls_name]
                cells.append(f"{cm.f1:.4f} (n={cm.support})")
            cls_rows.append([f"{field_name}:{cls_name}", *cells])
        lines.extend(_format_table(cls_headers, cls_rows, right_align={1, 2, 3}))

    for sys_metrics in result.systems:
        breakdown = ", ".join(f"{k}={v}" for k, v in sys_metrics.invented_values.by_field.items() if v > 0) or "none"
        lines.append(
            f"Invented values ({sys_metrics.display_name}): "
            f"total={sys_metrics.invented_values.total_invented} ({breakdown})"
        )

    if result.is_synthetic:
        lines.append("MADE-UP SMOKE DATA - NOT A REAL EVALUATION RESULT")
        return "\n".join(f"[SYNTHETIC] {line}" for line in lines if line)

    return "\n".join(lines)


def write_extraction_result_json(result: ExtractionEvalResult, out_path: Path) -> Path:
    """Write `ExtractionEvalResult` to `out_path` as formatted JSON."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result.model_dump(mode="json"), indent=2) + "\n", encoding="utf-8")
    return out_path


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for `make eval-llm` (extraction eval)."""
    parser = argparse.ArgumentParser(description="Run extraction evaluation (rules vs LLM 1/req vs LLM 8/req).")
    parser.add_argument("--labels", type=Path, default=DEFAULT_EXTRACTION_LABELS_PATH)
    parser.add_argument("--snapshot", type=Path, default=DEFAULT_SNAPSHOT_PARQUET_PATH)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_SNAPSHOT_MANIFEST_PATH)
    parser.add_argument("--postings", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=DEFAULT_EXTRACTION_RESULTS_PATH)
    parser.add_argument("--database-url", default=None)
    parser.add_argument("--model", default=None)
    parser.add_argument("--prompt-version", default=PROMPT_VERSION)
    parser.add_argument(
        "--cache-only",
        action="store_true",
        help="Never call the LLM; require all extraction results to come from cached output.",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    try:
        result = run_extraction_eval(
            labels_path=args.labels,
            snapshot_path=args.snapshot,
            manifest_path=args.manifest,
            postings_path=args.postings,
            database_url=args.database_url,
            base_prompt_version=args.prompt_version,
            model=args.model,
            cache_only=args.cache_only,
        )
    except (
        MissingExtractionLabelsError,
        MissingCachedExtractionError,
        ExtractionLabelIntegrityError,
        FileNotFoundError,
        SnapshotIntegrityError,
        ValueError,
        RuntimeError,
    ) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    write_extraction_result_json(result, args.out)
    print(format_extraction_report(result))
    print(f"JSON written to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
