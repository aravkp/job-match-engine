"""Tests validating .github/workflows/ci.yml against T02 and docker-compose.yml."""

from __future__ import annotations

from pathlib import Path
from typing import cast

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CI_WORKFLOW_PATH = PROJECT_ROOT / ".github" / "workflows" / "ci.yml"
COMPOSE_PATH = PROJECT_ROOT / "docker-compose.yml"


def _load_yaml_mapping(path: Path) -> dict[object, object]:
    raw: object = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert isinstance(raw, dict), f"Expected YAML mapping in {path}"
    return cast(dict[object, object], raw)


def test_ci_workflow_triggers_image_steps_and_no_secrets() -> None:
    raw_text = CI_WORKFLOW_PATH.read_text(encoding="utf-8")
    assert "secrets." not in raw_text
    assert "${{ secrets" not in raw_text

    workflow = _load_yaml_mapping(CI_WORKFLOW_PATH)
    compose = _load_yaml_mapping(COMPOSE_PATH)

    # PyYAML 1.1 parses unquoted `on:` as boolean True.
    triggers = workflow.get("on") if "on" in workflow else workflow.get(True)
    assert isinstance(triggers, dict)
    assert "push" in triggers
    assert "pull_request" in triggers

    concurrency = workflow.get("concurrency")
    assert isinstance(concurrency, dict)
    assert concurrency.get("cancel-in-progress") is True

    compose_services = compose["services"]
    assert isinstance(compose_services, dict)
    compose_db = compose_services["db"]
    assert isinstance(compose_db, dict)
    expected_image = compose_db["image"]

    jobs = workflow["jobs"]
    assert isinstance(jobs, dict)
    check_job = jobs["check"]
    assert isinstance(check_job, dict)

    services = check_job["services"]
    assert isinstance(services, dict)
    pg_service = services["postgres"]
    assert isinstance(pg_service, dict)
    assert pg_service["image"] == expected_image

    job_env = check_job["env"]
    assert isinstance(job_env, dict)
    assert "DATABASE_URL" in job_env
    assert str(job_env.get("JOBMATCH_REQUIRE_DB")) == "1"

    steps = check_job["steps"]
    assert isinstance(steps, list)
    uses_list = [str(s["uses"]) for s in steps if isinstance(s, dict) and "uses" in s]
    runs_list = [str(s["run"]) for s in steps if isinstance(s, dict) and "run" in s]

    assert any(u.startswith("actions/checkout@v") for u in uses_list)
    assert any(u.startswith("astral-sh/setup-uv@v") for u in uses_list)
    assert any("uv sync --locked" in r for r in runs_list)
    assert any("make migrate" in r for r in runs_list)
    assert any("make check" in r for r in runs_list)
