"""Tests for jobmatch.config."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from jobmatch.config import DEFAULT_LIMITS_PATH, Settings, load_config, load_limits


def test_load_limits_reads_config_file() -> None:
    limits = load_limits()

    assert limits.ingest.user_agent_contact == "https://github.com/aravkp/job-match-engine"
    assert limits.retrieval.rrf_k == 60
    assert limits.extraction.batch_size == 8
    assert limits.agent.max_model_calls_per_turn == 4

    model_limits = limits.llm.default_model_limits
    assert model_limits == limits.llm.models[limits.llm.default_model]
    assert limits.llm.get_model_limits() == model_limits
    assert model_limits.rpm > 0
    assert model_limits.rpd > 0


@pytest.mark.parametrize(
    ("section", "missing_key"),
    [
        ("llm", "default_model"),
        ("extraction", "batch_size"),
        ("agent", "max_model_calls_per_turn"),
        ("ingest", "user_agent_contact"),
        ("retrieval", "rrf_k"),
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
