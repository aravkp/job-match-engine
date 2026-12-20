"""Tests for Dockerfile, Caddyfile, and docker-compose.yml deployment configuration."""

from __future__ import annotations

import re
import tomllib
from pathlib import Path
from typing import cast

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DOCKERFILE_PATH = PROJECT_ROOT / "Dockerfile"
CADDYFILE_PATH = PROJECT_ROOT / "Caddyfile"
COMPOSE_PATH = PROJECT_ROOT / "docker-compose.yml"
PYPROJECT_PATH = PROJECT_ROOT / "pyproject.toml"
UV_LOCK_PATH = PROJECT_ROOT / "uv.lock"


def _pyproject_python_minor() -> str:
    data = tomllib.loads(PYPROJECT_PATH.read_text(encoding="utf-8"))
    project = data["project"]
    assert isinstance(project, dict)
    req = str(project["requires-python"])
    match = re.search(r"(\d+\.\d+)", req)
    assert match is not None, f"Could not extract Python version from requires-python={req!r}"
    return match.group(1)


def _pyproject_dependencies() -> list[str]:
    data = tomllib.loads(PYPROJECT_PATH.read_text(encoding="utf-8"))
    project = data["project"]
    assert isinstance(project, dict)
    deps = project["dependencies"]
    assert isinstance(deps, list)
    return [str(dep) for dep in deps]


def test_dockerfile_multistage_python_version_no_torch_and_non_root() -> None:
    assert DOCKERFILE_PATH.is_file(), "Dockerfile must exist"
    text = DOCKERFILE_PATH.read_text(encoding="utf-8")
    lines = [line.strip() for line in text.splitlines() if line.strip() and not line.strip().startswith("#")]

    py_minor = _pyproject_python_minor()
    from_lines = [line for line in lines if line.upper().startswith("FROM ")]
    assert len(from_lines) >= 2, "Dockerfile must be multi-stage"
    for from_line in from_lines:
        assert f"python:{py_minor}-slim" in from_line, f"Expected python:{py_minor}-slim in {from_line!r}"

    # Verify uv locked production install and no torch anywhere in Dockerfile or locked runtime deps.
    assert any("uv sync" in line and "--locked" in line and "--no-dev" in line for line in lines)
    assert "torch" not in text.lower(), "Dockerfile must not install torch"

    deps = [dep.lower() for dep in _pyproject_dependencies()]
    assert any(dep.startswith("onnxruntime") for dep in deps), "onnxruntime must be in pyproject.toml dependencies"
    assert not any(re.match(r"^(py)?torch([<>=!~\[; ]|$)", dep) for dep in deps)

    lock_packages = re.findall(r'^name = "([^"]+)"', UV_LOCK_PATH.read_text(encoding="utf-8"), flags=re.MULTILINE)
    assert "onnxruntime" in lock_packages
    assert "torch" not in lock_packages

    # Verify pinned model fetch via SHA-256-verifying CLI command.
    assert any("models fetch" in line for line in lines)

    # Verify non-root user creation and final USER directive before CMD.
    user_lines = [line for line in lines if line.upper().startswith("USER ")]
    assert user_lines, "Dockerfile must set a non-root USER"
    final_user = user_lines[-1].split(None, 1)[1].strip()
    assert final_user not in {"root", "0", "0:0"}, f"Final USER must be non-root, got {final_user!r}"
    assert any(("useradd" in line or "adduser" in line) and final_user in line for line in lines)

    # Verify bench/explain/capture.py is included in the image with non-root ownership.
    assert any("bench/explain/capture.py" in line for line in lines)
    assert any(f"--chown={final_user}:{final_user}" in line and "/app/bench" in line for line in lines)
    dockerignore_lines = [
        line.strip()
        for line in (PROJECT_ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    assert "!bench/explain/capture.py" in dockerignore_lines


def test_caddyfile_and_compose_wiring() -> None:
    assert CADDYFILE_PATH.is_file(), "Caddyfile must exist"
    caddy_text = CADDYFILE_PATH.read_text(encoding="utf-8")
    assert "{$" in caddy_text, "Caddyfile must read hostname from environment variable"
    assert "reverse_proxy api:8000" in caddy_text

    raw_compose: object = yaml.safe_load(COMPOSE_PATH.read_text(encoding="utf-8"))
    assert isinstance(raw_compose, dict)
    compose = cast(dict[str, object], raw_compose)
    services = compose["services"]
    assert isinstance(services, dict)

    for service_name in ("api", "worker"):
        svc = services[service_name]
        assert isinstance(svc, dict)
        assert svc.get("build") == "."

    caddy = services["caddy"]
    assert isinstance(caddy, dict)
    assert "env_file" not in caddy, "caddy should only receive JOBMATCH_HOSTNAME, not all .env secrets"
    caddy_env = caddy.get("environment")
    assert isinstance(caddy_env, dict) and "JOBMATCH_HOSTNAME" in caddy_env
    volumes = caddy.get("volumes")
    assert isinstance(volumes, list)
    assert "./Caddyfile:/etc/caddy/Caddyfile:ro" in volumes


def test_image_ships_the_bench_scripts_the_release_queue_runs_on_the_vm() -> None:
    # RELEASE-QUEUE.md Phase 4 runs `python -m bench.rerank_sweep` and `python -m bench.hnsw_recall` in the api container.
    dockerfile = (PROJECT_ROOT / "Dockerfile").read_text(encoding="utf-8")
    dockerignore = (PROJECT_ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines()
    for script in ("bench/_common.py", "bench/hnsw_recall.py", "bench/rerank_sweep.py"):
        assert script in dockerfile, script
        assert f"!{script}" in dockerignore, script
    assert "bench/results" not in dockerfile
