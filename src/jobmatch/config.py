"""Central configuration loader for config/limits.yaml and environment variables."""

from __future__ import annotations

import math
import re
from datetime import date
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Literal
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import yaml
from pydantic import BaseModel, ConfigDict, Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

if TYPE_CHECKING:
    from jobmatch.ingest.adapters.base import BoardConfig

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_LIMITS_PATH = PROJECT_ROOT / "config" / "limits.yaml"
DEFAULT_BOARDS_PATH = PROJECT_ROOT / "config" / "boards.yaml"
DEFAULT_FX_PATH = PROJECT_ROOT / "config" / "fx.yaml"

LogLevel = Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]
GeminiTier = Literal["free", "paid"]
BudgetMode = Literal["backfill", "steady"]
OverBudgetAction = Literal["delay", "refuse"]
ThinkingLevelName = Literal["MINIMAL", "LOW", "MEDIUM", "HIGH", "XHIGH"]
PoolingMode = Literal["cls", "mean"]
_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")


class ModelLimits(BaseModel):
    """Per-model rate limits and pricing from config/limits.yaml."""

    model_config = ConfigDict(extra="forbid")

    rpm: int = Field(gt=0)
    rpd: int = Field(gt=0)
    input_tpm: int = Field(gt=0)
    checked_on: date | None
    paid_input_usd: float = Field(ge=0.0)
    paid_output_usd: float = Field(ge=0.0)


class PurposeBudgets(BaseModel):
    """Daily request budget split across purposes."""

    model_config = ConfigDict(extra="forbid")

    extract: int = Field(ge=0)
    agent: int = Field(ge=0)
    judge: int = Field(ge=0)


class BudgetsConfig(BaseModel):
    """Budget profiles for backfill vs steady-state operation."""

    model_config = ConfigDict(extra="forbid")

    backfill: PurposeBudgets
    steady: PurposeBudgets


class OverBudgetPolicy(BaseModel):
    """Configured action when a purpose hits rate or daily budget limits."""

    model_config = ConfigDict(extra="forbid")

    extract: OverBudgetAction = "delay"
    agent: OverBudgetAction = "refuse"
    judge: OverBudgetAction = "delay"
    rerank_eval: OverBudgetAction = "delay"
    probe: OverBudgetAction = "refuse"

    def for_purpose(self, purpose: str) -> OverBudgetAction:
        """Return the configured over-budget action for the given purpose."""
        value = getattr(self, purpose, None)
        if value not in {"delay", "refuse"}:
            raise KeyError(f"Unknown LLM purpose: {purpose!r}")
        return "delay" if value == "delay" else "refuse"


class LLMConfig(BaseModel):
    """LLM model selection, limits, and daily budgets."""

    model_config = ConfigDict(extra="forbid")

    default_model: str = Field(min_length=1)
    judge_model: str | None
    models: dict[str, ModelLimits] = Field(min_length=1)
    rpd_reset_timezone: str = Field(min_length=1)
    safety_margin: float = Field(gt=0.0, le=1.0)
    budget_mode: BudgetMode
    budgets: BudgetsConfig
    thinking_level: ThinkingLevelName = "LOW"
    over_budget: OverBudgetPolicy = Field(default_factory=OverBudgetPolicy)
    max_delay_seconds: float = Field(default=65.0, ge=0.0)

    @field_validator("rpd_reset_timezone")
    @classmethod
    def _validate_timezone(cls, value: str) -> str:
        try:
            ZoneInfo(value)
        except ZoneInfoNotFoundError as exc:
            raise ValueError(f"Unknown IANA timezone for llm.rpd_reset_timezone: {value!r}") from exc
        return value

    @model_validator(mode="after")
    def _validate_configured_models(self) -> LLMConfig:
        if self.default_model not in self.models:
            raise ValueError(f"llm.default_model '{self.default_model}' is missing from llm.models")
        if self.judge_model is not None and self.judge_model not in self.models:
            raise ValueError(f"llm.judge_model '{self.judge_model}' is missing from llm.models")
        return self

    @property
    def default_model_limits(self) -> ModelLimits:
        """Return limits for the configured default_model."""
        return self.models[self.default_model]

    def get_model_limits(self, model_name: str | None = None) -> ModelLimits:
        """Look up limits for the given model name, or default_model when omitted."""
        target = self.default_model if model_name is None else model_name
        if target not in self.models:
            raise KeyError(f"Model '{target}' not found in llm.models")
        return self.models[target]

    @property
    def active_budgets(self) -> PurposeBudgets:
        """Return the purpose budgets for the configured budget_mode."""
        return self.budgets.backfill if self.budget_mode == "backfill" else self.budgets.steady

    def purpose_budget(self, purpose: str) -> int | None:
        """Return the daily budget for a purpose in the active mode, or None if unallocated."""
        value = getattr(self.active_budgets, purpose, None)
        if isinstance(value, int) and not isinstance(value, bool):
            return value
        return None


class LlmFieldsEnabled(BaseModel):
    """Per-field feature flags controlling when LLM extraction overrides rules."""

    model_config = ConfigDict(extra="forbid")

    title_norm: bool = False
    role_family: bool = False
    seniority: bool = False
    min_years: bool = False
    remote_type: bool = False
    countries: bool = False
    cities: bool = False
    eligible_countries: bool = False
    salary: bool = False
    visa_sponsorship: bool = False
    skills: bool = False

    def any_enabled(self) -> bool:
        """Return whether LLM output is used for at least one field."""
        return any(getattr(self, name) is True for name in type(self).model_fields)

    def is_enabled(self, field_name: str) -> bool:
        """Return whether LLM output is enabled for a logical field or salary column name."""
        if field_name in {"salary", "salary_min_inr", "salary_max_inr"}:
            return self.salary
        value = getattr(self, field_name, None)
        if not isinstance(value, bool):
            raise KeyError(f"Unknown extraction field: {field_name!r}")
        return value


class ExtractionConfig(BaseModel):
    """Structured extraction parameters."""

    model_config = ConfigDict(extra="forbid")

    batch_size: int = Field(gt=0)
    max_chars_per_posting: int = Field(gt=0)
    max_attempts: int = Field(gt=0)
    min_plausible_raw_annual: float = Field(default=1000.0, gt=0.0)
    max_plausible_raw_annual: float = Field(default=10_000_000_000.0, gt=0.0)
    min_plausible_annual_inr: int = Field(default=10_000, ge=0)
    max_plausible_annual_inr: int = Field(default=1_000_000_000, gt=0)
    llm_fields_enabled: LlmFieldsEnabled = Field(default_factory=LlmFieldsEnabled)

    @model_validator(mode="after")
    def _validate_plausibility_bounds(self) -> ExtractionConfig:
        if self.min_plausible_raw_annual > self.max_plausible_raw_annual:
            raise ValueError("extraction.min_plausible_raw_annual must be <= max_plausible_raw_annual")
        if self.min_plausible_annual_inr > self.max_plausible_annual_inr:
            raise ValueError("extraction.min_plausible_annual_inr must be <= max_plausible_annual_inr")
        return self


class FxConfig(BaseModel):
    """Static currency-to-INR conversion rates and annual period multipliers from config/fx.yaml."""

    model_config = ConfigDict(extra="forbid")

    as_of: date | str | None = None
    source: str | None = None
    inr_per: dict[str, float | None]
    periods: dict[str, float]

    @field_validator("inr_per")
    @classmethod
    def _validate_inr_per(cls, value: dict[str, float | None]) -> dict[str, float | None]:
        cleaned: dict[str, float | None] = {}
        for code, rate in value.items():
            norm_code = code.strip().upper()
            if not norm_code:
                raise ValueError("Currency code in inr_per must not be empty")
            if rate is not None:
                if isinstance(rate, bool) or not math.isfinite(rate) or rate <= 0:
                    raise ValueError(f"FX rate for {norm_code} must be a positive finite number or null")
                cleaned[norm_code] = float(rate)
            else:
                cleaned[norm_code] = None
        return cleaned

    @field_validator("periods")
    @classmethod
    def _validate_periods(cls, value: dict[str, float]) -> dict[str, float]:
        cleaned: dict[str, float] = {}
        for period, multiplier in value.items():
            norm_period = period.strip().lower()
            if not norm_period:
                raise ValueError("Period name in periods must not be empty")
            if isinstance(multiplier, bool) or not math.isfinite(multiplier) or multiplier <= 0:
                raise ValueError(f"Period multiplier for {norm_period} must be a positive finite number")
            cleaned[norm_period] = float(multiplier)
        return cleaned

    def rate_for(self, currency: str) -> float | None:
        """Return the INR multiplier for a currency code, or None when unknown/null."""
        return self.inr_per.get(currency.strip().upper())

    def period_multiplier(self, period: str) -> float | None:
        """Return the annualization multiplier for a period name, or None when unknown."""
        return self.periods.get(period.strip().lower())


class AgentConfig(BaseModel):
    """Agent loop and daily turn limits."""

    model_config = ConfigDict(extra="forbid")

    max_model_calls_per_turn: int = Field(gt=0)
    max_parallel_tool_calls: int = Field(gt=0)
    history_turns: int = Field(ge=0)
    max_turns_per_user_per_day: int = Field(gt=0)
    max_user_message_chars: int = Field(gt=0)
    turn_timeout_seconds: float = Field(default=45.0, gt=0)
    search_max_k: int = Field(default=10, gt=0)
    snippet_chars: int = Field(default=300, gt=0)
    job_text_chars: int = Field(default=3000, gt=0)
    compare_min_jobs: int = Field(default=2, ge=2)
    compare_max_jobs: int = Field(default=4, ge=2)
    min_evidence_chars: int = Field(default=3, gt=0)


class IngestConfig(BaseModel):
    """Ingestion schedule, politeness, and expiry thresholds."""

    model_config = ConfigDict(extra="forbid")

    daily_cron_utc: str = Field(min_length=1)
    seconds_between_requests: float = Field(ge=0.0)
    expire_after_missing_runs: int = Field(gt=0)
    min_fetch_ratio_for_expiry: float = Field(gt=0.0, le=1.0)
    expired_embedding_retention_days: int = Field(default=14, gt=0)
    # Postings older than this, or with no stated date, are not loaded and are expired daily. None turns it off.
    max_posting_age_days: int | None = Field(default=None, gt=0)
    user_agent_contact: str = Field(min_length=1)


class RetrievalConfig(BaseModel):
    """Search, fusion, and reranking parameters."""

    model_config = ConfigDict(extra="forbid")

    candidates_per_retriever: int = Field(gt=0)
    rrf_k: int = Field(gt=0)
    ef_search: int = Field(gt=0)
    fts_max_df_ratio: float = Field(gt=0.0, le=1.0)
    rerank_depth: int = Field(gt=0)
    rerank_timeout_ms: int = Field(gt=0)
    rerank_doc_tokens: int = Field(gt=0)


class QueueConfig(BaseModel):
    """Work queue retry, lock timeout, and worker polling parameters."""

    model_config = ConfigDict(extra="forbid")

    max_attempts: int = Field(default=3, gt=0)
    lock_timeout_seconds: int = Field(default=900, gt=0)
    base_backoff_seconds: float = Field(default=30.0, ge=0.0)
    max_backoff_seconds: float = Field(default=3600.0, ge=0.0)
    poll_interval_seconds: float = Field(default=5.0, ge=0.0)
    batch_size: int = Field(default=10, gt=0)

    @model_validator(mode="after")
    def _validate_backoff_bounds(self) -> QueueConfig:
        if self.max_backoff_seconds < self.base_backoff_seconds:
            raise ValueError("queue.max_backoff_seconds must be >= queue.base_backoff_seconds")
        return self


class EmbeddingFileSpec(BaseModel):
    """Pinned file path and SHA-256 checksum inside a Hugging Face model repository."""

    model_config = ConfigDict(extra="forbid")

    path: str = Field(min_length=1)
    sha256: str = Field(min_length=64, max_length=64)

    @field_validator("path")
    @classmethod
    def _validate_relative_path(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned or cleaned.startswith("/") or "\\" in cleaned:
            raise ValueError(f"Embedding file path must be a relative POSIX path: {value!r}")
        posix = PurePosixPath(cleaned)
        if posix.is_absolute() or ".." in posix.parts or "." in posix.parts:
            raise ValueError(f"Embedding file path must not contain '.' or '..': {value!r}")
        return posix.as_posix()

    @field_validator("sha256")
    @classmethod
    def _validate_sha256(cls, value: str) -> str:
        normalized = value.strip().lower()
        if not _SHA256_HEX_RE.match(normalized):
            raise ValueError(f"Embedding file sha256 must be 64 lowercase hex characters: {value!r}")
        return normalized


class EmbeddingFilesConfig(BaseModel):
    """Pinned model weights and tokenizer files."""

    model_config = ConfigDict(extra="forbid")

    model: EmbeddingFileSpec
    tokenizer: EmbeddingFileSpec


class EmbeddingConfig(BaseModel):
    """Pinned local ONNX embedding model configuration."""

    model_config = ConfigDict(extra="forbid")

    model_id: int = Field(gt=0, le=32767)
    name: str = Field(min_length=1)
    repository: str = Field(min_length=1)
    revision: str = Field(min_length=1)
    local_dir: str = Field(min_length=1)
    dims: int = Field(gt=0, le=32767)
    max_seq_length: int = Field(gt=0)
    doc_max_description_tokens: int = Field(gt=0)
    pooling: PoolingMode
    normalize: bool
    query_prefix: str
    doc_template: str = Field(min_length=1)
    files: EmbeddingFilesConfig

    @field_validator("local_dir")
    @classmethod
    def _validate_local_dir(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned or ".." in Path(cleaned).parts:
            raise ValueError(f"embedding.local_dir must be a safe non-empty path: {value!r}")
        return cleaned


class RerankModelConfig(BaseModel):
    """Pinned local ONNX cross-encoder reranker configuration."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1)
    repository: str = Field(min_length=1)
    revision: str = Field(min_length=1)
    local_dir: str = Field(min_length=1)
    max_seq_length: int = Field(gt=0)
    batch_size: int = Field(default=8, gt=0)
    files: EmbeddingFilesConfig

    @field_validator("local_dir")
    @classmethod
    def _validate_local_dir(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned or ".." in Path(cleaned).parts:
            raise ValueError(f"rerank.local_dir must be a safe non-empty path: {value!r}")
        return cleaned


class DedupConfig(BaseModel):
    """Near-duplicate posting detection thresholds and MinHash parameters."""

    model_config = ConfigDict(extra="forbid")

    minhash_threshold: float = Field(default=0.8, gt=0.0, le=1.0)
    embedding_threshold: float = Field(default=0.9, gt=0.0, le=1.0)
    num_perm: int = Field(default=128, gt=0)
    shingle_size: int = Field(default=3, ge=1)
    seed: int = Field(default=1)


class ApiConfig(BaseModel):
    """HTTP API per-key rate limiting and readiness thresholds."""

    model_config = ConfigDict(extra="forbid")

    rate_limit_requests: int = Field(default=60, gt=0)
    anonymous_rate_limit_requests: int = Field(default=30, gt=0)
    rate_limit_window_seconds: float = Field(default=60.0, gt=0.0)
    readyz_max_ingest_age_hours: float = Field(default=48.0, gt=0.0)


class AccountsConfig(BaseModel):
    """Account retention (docs/PRIVACY.md, What we store)."""

    model_config = ConfigDict(extra="forbid")

    inactive_purge_days: int = Field(default=180, gt=0)
    purge_batch_size: int = Field(default=500, gt=0)


class ProfileConfig(BaseModel):
    """Resume upload limits. The resume is parsed in memory and never stored."""

    model_config = ConfigDict(extra="forbid")

    resume_max_bytes: int = Field(default=2_000_000, gt=0)
    resume_max_pages: int = Field(default=10, gt=0)
    resume_max_chars: int = Field(default=50_000, gt=0)


class FeedbackConfig(BaseModel):
    """Feedback embedding shift weights from config/limits.yaml (PRD 6.4)."""

    model_config = ConfigDict(extra="forbid")

    positive_weight: float = Field(default=0.75, ge=0.0)
    negative_weight: float = Field(default=0.15, ge=0.0)


class EvalGateConfig(BaseModel):
    """CI quality gate thresholds and gated system names from config/limits.yaml."""

    model_config = ConfigDict(extra="forbid")

    production_system: str = Field(default="hybrid_cross_encoder", min_length=1)
    first_stage_system: str = Field(default="hybrid", min_length=1)
    max_ndcg_drop: float = Field(default=0.02, ge=0.0, le=1.0)
    max_recall_drop: float = Field(default=0.03, ge=0.0, le=1.0)
    min_judged_at_10: float = Field(default=0.95, ge=0.0, le=1.0)


class LimitsConfig(BaseModel):
    """Typed representation of config/limits.yaml."""

    model_config = ConfigDict(extra="forbid")

    llm: LLMConfig
    extraction: ExtractionConfig
    agent: AgentConfig
    ingest: IngestConfig
    retrieval: RetrievalConfig
    queue: QueueConfig = Field(default_factory=QueueConfig)
    embedding: EmbeddingConfig
    rerank: RerankModelConfig | None = None
    dedup: DedupConfig = Field(default_factory=DedupConfig)
    api: ApiConfig = Field(default_factory=ApiConfig)
    accounts: AccountsConfig = Field(default_factory=AccountsConfig)
    profile: ProfileConfig = Field(default_factory=ProfileConfig)
    feedback: FeedbackConfig = Field(default_factory=FeedbackConfig)
    eval_gate: EvalGateConfig = Field(default_factory=EvalGateConfig)


class Settings(BaseSettings):
    """Environment-backed runtime settings."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    gemini_tier: GeminiTier = "free"
    gemini_api_key: SecretStr | None = None
    database_url: str | None = None
    admin_api_key: SecretStr | None = None
    public_base_url: str = "http://localhost:8000"
    log_level: LogLevel = "INFO"

    @field_validator("gemini_tier", mode="before")
    @classmethod
    def _normalize_gemini_tier(cls, value: object) -> object:
        if isinstance(value, str):
            return value.strip().lower()
        return value

    @field_validator("log_level", mode="before")
    @classmethod
    def _normalize_log_level(cls, value: object) -> object:
        if isinstance(value, str):
            return value.strip().upper()
        return value


class AppConfig(BaseModel):
    """Combined runtime settings and limits configuration."""

    model_config = ConfigDict(extra="forbid")

    settings: Settings
    limits: LimitsConfig


def load_limits(path: Path | None = None) -> LimitsConfig:
    """Load and validate limits configuration from YAML."""
    target = DEFAULT_LIMITS_PATH if path is None else path
    if not target.is_file():
        raise FileNotFoundError(f"Limits config file not found: {target}")
    with target.open("r", encoding="utf-8") as handle:
        raw: object = yaml.safe_load(handle)
    if not isinstance(raw, dict):
        raise ValueError(f"Expected mapping in limits config file: {target}")
    return LimitsConfig.model_validate(raw)


def load_config(limits_path: Path | None = None) -> AppConfig:
    """Load environment settings and limits configuration together."""
    return AppConfig(settings=Settings(), limits=load_limits(limits_path))


def load_fx(path: Path | None = None) -> FxConfig:
    """Load and validate static FX rates and period multipliers from config/fx.yaml."""
    target = DEFAULT_FX_PATH if path is None else path
    if not target.is_file():
        raise FileNotFoundError(f"FX config file not found: {target}")
    with target.open("r", encoding="utf-8") as handle:
        raw: object = yaml.safe_load(handle)
    if not isinstance(raw, dict):
        raise ValueError(f"Expected mapping in FX config file: {target}")
    return FxConfig.model_validate(raw)


def load_boards(path: Path | None = None) -> list[BoardConfig]:
    """Load and validate board configurations from config/boards.yaml."""
    from jobmatch.ingest.adapters.base import BoardConfig

    target = DEFAULT_BOARDS_PATH if path is None else path
    if not target.is_file():
        raise FileNotFoundError(
            f"Boards config file not found: {target}. Copy config/boards.example.yaml to {target} first."
        )
    with target.open("r", encoding="utf-8") as handle:
        raw: object = yaml.safe_load(handle)
    if raw is None:
        return []
    if not isinstance(raw, dict):
        raise ValueError(f"Expected mapping in boards config file: {target}")

    boards: list[BoardConfig] = []
    for kind_key, entries in raw.items():
        if not isinstance(kind_key, str) or not kind_key.strip():
            raise ValueError(f"Invalid source kind key in {target}: {kind_key!r}")
        if entries is None:
            continue
        if not isinstance(entries, list):
            raise ValueError(f"Expected list of boards for '{kind_key}' in {target}")
        for entry in entries:
            if not isinstance(entry, dict):
                raise ValueError(f"Expected mapping for board entry under '{kind_key}' in {target}")
            merged = dict(entry)
            merged.setdefault("kind", kind_key)
            boards.append(BoardConfig.model_validate(merged))
    return boards
