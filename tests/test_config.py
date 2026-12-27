"""Tests for jobmatch.config."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from jobmatch.config import DEFAULT_FX_PATH, DEFAULT_LIMITS_PATH, FxConfig, Settings, load_config, load_fx, load_limits


def test_load_limits_reads_config_file() -> None:
    limits = load_limits()

    assert limits.ingest.user_agent_contact == "https://github.com/aravkp/job-match-engine"
    assert limits.retrieval.rrf_k == 60
    assert limits.extraction.batch_size == 8
    assert limits.extraction.min_plausible_raw_annual == 1000.0
    assert limits.extraction.max_plausible_raw_annual == 10_000_000_000.0
    assert limits.extraction.min_plausible_annual_inr == 10_000
    assert limits.extraction.max_plausible_annual_inr == 1_000_000_000
    assert limits.agent.max_model_calls_per_turn == 4
    llm_flags = limits.extraction.llm_fields_enabled.model_dump()
    assert llm_flags == {
        "title_norm": False,
        "role_family": False,
        "seniority": False,
        "min_years": False,
        "remote_type": False,
        "countries": False,
        "cities": False,
        "eligible_countries": False,
        "salary": False,
        "visa_sponsorship": False,
        "skills": False,
    }

    model_limits = limits.llm.default_model_limits
    assert model_limits == limits.llm.models[limits.llm.default_model]
    assert limits.llm.get_model_limits() == model_limits
    assert model_limits.rpm > 0
    assert model_limits.rpd > 0
    assert limits.embedding.model_id == 1
    assert limits.embedding.dims == 384
    assert limits.embedding.pooling == "cls"
    assert limits.embedding.normalize is True
    assert limits.embedding.doc_max_description_tokens == 400
    assert len(limits.embedding.files.model.sha256) == 64
    assert len(limits.embedding.files.tokenizer.sha256) == 64
    assert limits.dedup.minhash_threshold == 0.8
    assert limits.dedup.embedding_threshold == 0.9
    assert limits.dedup.num_perm == 128
    assert limits.dedup.shingle_size == 3
    assert limits.dedup.seed == 1
    assert limits.api.rate_limit_requests == 60
    assert limits.api.anonymous_rate_limit_requests == 30
    assert limits.api.rate_limit_window_seconds == 60.0
    assert limits.api.readyz_max_ingest_age_hours == 48.0
    assert limits.eval_gate.production_system == "hybrid_cross_encoder"
    assert limits.eval_gate.first_stage_system == "hybrid"
    assert limits.eval_gate.max_ndcg_drop == 0.02
    assert limits.eval_gate.max_recall_drop == 0.03
    assert limits.eval_gate.min_judged_at_10 == 0.95


@pytest.mark.parametrize(
    ("section", "missing_key"),
    [
        ("llm", "default_model"),
        ("extraction", "batch_size"),
        ("agent", "max_model_calls_per_turn"),
        ("ingest", "user_agent_contact"),
        ("retrieval", "rrf_k"),
        ("embedding", "revision"),
    ],
)
def test_load_limits_rejects_missing_required_key(
    tmp_path: Path,
    section: str,
    missing_key: str,
) -> None:
    raw = yaml.safe_load(DEFAULT_LIMITS_PATH.read_text(encoding="utf-8"))
    assert isinstance(raw, dict)
    sub = raw[section]
    assert isinstance(sub, dict)
    del sub[missing_key]

    broken_path = tmp_path / "limits.yaml"
    broken_path.write_text(yaml.safe_dump(raw), encoding="utf-8")

    with pytest.raises(ValidationError) as exc_info:
        load_limits(broken_path)

    assert missing_key in str(exc_info.value)


def test_load_limits_rejects_unknown_default_model(tmp_path: Path) -> None:
    raw = yaml.safe_load(DEFAULT_LIMITS_PATH.read_text(encoding="utf-8"))
    assert isinstance(raw, dict)
    llm_section = raw["llm"]
    assert isinstance(llm_section, dict)
    llm_section["default_model"] = "missing-test-model"

    broken_path = tmp_path / "limits.yaml"
    broken_path.write_text(yaml.safe_dump(raw), encoding="utf-8")

    with pytest.raises(ValidationError) as exc_info:
        load_limits(broken_path)

    assert "missing-test-model" in str(exc_info.value)


def test_settings_reads_and_validates_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GEMINI_TIER", "paid")
    monkeypatch.setenv("DATABASE_URL", "postgresql://jobmatch:secret@localhost:5432/jobmatch")
    monkeypatch.setenv("ADMIN_API_KEY", "test-admin-key")
    monkeypatch.setenv("PUBLIC_BASE_URL", "https://jobs.example.com")
    monkeypatch.setenv("LOG_LEVEL", "debug")

    settings = Settings()
    assert settings.gemini_tier == "paid"
    assert settings.database_url == "postgresql://jobmatch:secret@localhost:5432/jobmatch"
    assert settings.admin_api_key is not None
    assert settings.admin_api_key.get_secret_value() == "test-admin-key"
    assert settings.public_base_url == "https://jobs.example.com"
    assert settings.log_level == "DEBUG"

    cfg = load_config()
    assert cfg.limits.llm.default_model in cfg.limits.llm.models


def test_settings_rejects_invalid_gemini_tier(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GEMINI_TIER", "enterprise")

    with pytest.raises(ValidationError) as exc_info:
        Settings()

    assert "gemini_tier" in str(exc_info.value)


def test_load_fx_reads_author_config_with_null_rates(tmp_path: Path) -> None:
    fx = load_fx()
    assert DEFAULT_FX_PATH.is_file()
    assert fx.rate_for("INR") == 1.0
    assert fx.rate_for("USD") is None
    assert fx.rate_for("EUR") is None
    assert fx.periods == {
        "hour": 2080.0,
        "day": 260.0,
        "week": 52.0,
        "month": 12.0,
        "year": 1.0,
    }

    custom_path = tmp_path / "fx.yaml"
    custom_path.write_text(
        yaml.safe_dump(
            {
                "as_of": "2026-12-16",
                "source": "synthetic",
                "inr_per": {"inr": 1, "usd": 85.5, "eur": None},
                "periods": {"hour": 2080, "day": 260, "week": 52, "month": 12, "year": 1},
            }
        ),
        encoding="utf-8",
    )
    custom_fx = load_fx(custom_path)
    assert isinstance(custom_fx, FxConfig)
    assert custom_fx.rate_for("USD") == 85.5
    assert custom_fx.rate_for("EUR") is None


def test_load_limits_validates_llm_policy_and_timezone(tmp_path: Path) -> None:
    limits = load_limits()
    assert limits.llm.thinking_level == "LOW"
    assert limits.llm.over_budget.for_purpose("extract") == "delay"
    assert limits.llm.over_budget.for_purpose("agent") == "refuse"
    assert limits.llm.max_delay_seconds == 65.0

    raw = yaml.safe_load(DEFAULT_LIMITS_PATH.read_text(encoding="utf-8"))
    assert isinstance(raw, dict)
    llm_section = raw["llm"]
    assert isinstance(llm_section, dict)
    llm_section["rpd_reset_timezone"] = "Mars/Olympus_Mons"

    broken_path = tmp_path / "limits_bad_tz.yaml"
    broken_path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(ValidationError, match="rpd_reset_timezone"):
        load_limits(broken_path)


def test_load_limits_validates_extraction_plausibility_bounds(tmp_path: Path) -> None:
    raw = yaml.safe_load(DEFAULT_LIMITS_PATH.read_text(encoding="utf-8"))
    assert isinstance(raw, dict)
    extraction_section = raw["extraction"]
    assert isinstance(extraction_section, dict)
    extraction_section["min_plausible_annual_inr"] = 2_000_000_000
    extraction_section["max_plausible_annual_inr"] = 1_000_000

    broken_path = tmp_path / "limits_bad_bounds.yaml"
    broken_path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(ValidationError, match="min_plausible_annual_inr"):
        load_limits(broken_path)
