"""Tests validating .github/workflows/ci.yml against T02, T20, and docker-compose.yml."""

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


def test_ci_workflow_runs_smoke_gate_without_secrets_and_full_gate_only_with_token() -> None:
    raw_text = CI_WORKFLOW_PATH.read_text(encoding="utf-8")
    assert "GEMINI_API_KEY" not in raw_text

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

    # 1. `check` job runs on every push and pull_request with zero secrets and runs the smoke gate.
    check_job = jobs["check"]
    assert isinstance(check_job, dict)
    check_yaml = yaml.safe_dump(check_job)
    assert "secrets." not in check_yaml
    assert "${{ secrets" not in check_yaml

    check_services = check_job["services"]
    assert isinstance(check_services, dict)
    pg_service = check_services["postgres"]
    assert isinstance(pg_service, dict)
    assert pg_service["image"] == expected_image

    check_env = check_job["env"]
    assert isinstance(check_env, dict)
    assert "DATABASE_URL" in check_env
    assert str(check_env.get("JOBMATCH_REQUIRE_DB")) == "1"

    check_steps = check_job["steps"]
    assert isinstance(check_steps, list)
    uses_list = [str(s["uses"]) for s in check_steps if isinstance(s, dict) and "uses" in s]
    runs_list = [str(s["run"]) for s in check_steps if isinstance(s, dict) and "run" in s]

    assert any(u.startswith("actions/checkout@v") for u in uses_list)
    assert any(u.startswith("astral-sh/setup-uv@v") for u in uses_list)
    assert any("uv sync --locked" in r for r in runs_list)
    assert any("make migrate" in r for r in runs_list)
    assert any("make check" in r for r in runs_list)
    assert any("make eval-gate-smoke" in r for r in runs_list)

    # 2. `full-gate` job runs frozen-corpus download and `make eval-gate` only when EVAL_DATA_TOKEN exists.
    full_job = jobs["full-gate"]
    assert isinstance(full_job, dict)

    full_services = full_job["services"]
    assert isinstance(full_services, dict)
    full_pg = full_services["postgres"]
    assert isinstance(full_pg, dict)
    assert full_pg["image"] == expected_image

    full_env = full_job["env"]
    assert isinstance(full_env, dict)
    assert full_env.get("EVAL_DATA_TOKEN") == "${{ secrets.EVAL_DATA_TOKEN }}"
    assert str(full_env.get("JOBMATCH_REQUIRE_DB")) == "1"

    full_steps = full_job["steps"]
    assert isinstance(full_steps, list)
    token_guarded_runs: list[str] = []
    for step in full_steps:
        assert isinstance(step, dict)
        run_cmd = str(step.get("run", ""))
        uses_act = str(step.get("uses", ""))
        if "make models" in run_cmd or "gh release download" in run_cmd or "make eval-gate" in run_cmd or uses_act:
            cond = str(step.get("if", ""))
            assert "env.EVAL_DATA_TOKEN != ''" in cond, f"Step must be gated on EVAL_DATA_TOKEN: {step}"
            if run_cmd:
                token_guarded_runs.append(run_cmd)

    assert any("make models" in r for r in token_guarded_runs)
    assert any("gh release download" in r and "eval/private" in r for r in token_guarded_runs)
    assert any("make eval-gate" in r for r in token_guarded_runs)
