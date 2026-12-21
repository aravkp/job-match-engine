"""The docs describe the code that exists: make commands, the module list, and the release queue's shape."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
_PY_TOKEN_RE = re.compile(r"[A-Za-z0-9_./]*(?:\{[A-Za-z0-9_,]+\})?[A-Za-z0-9_./]*\.py\b")


def _makefile_targets() -> set[str]:
    text = (ROOT / "Makefile").read_text(encoding="utf-8")
    return {m.group(1) for m in re.finditer(r"^([A-Za-z0-9][A-Za-z0-9_-]*)\s*:(?!=)", text, re.MULTILINE)}


def _make_commands(text: str) -> set[str]:
    return set(re.findall(r"`make ([A-Za-z0-9][A-Za-z0-9_-]*)", text))


@pytest.mark.parametrize("doc", ["CLAUDE.md", "README.md"])
def test_every_make_command_in_the_docs_exists_in_the_makefile(doc: str) -> None:
    commands = _make_commands((ROOT / doc).read_text(encoding="utf-8"))
    assert commands, f"no make commands found in {doc}"
    missing = sorted(commands - _makefile_targets())
    assert not missing, f"{doc} names make commands the Makefile does not have: {missing}"


def test_claude_md_lists_the_commands_phase_0_was_asked_to_create() -> None:
    commands = _make_commands((ROOT / "CLAUDE.md").read_text(encoding="utf-8"))
    expected = {"up", "down", "migrate", "check", "eval", "eval-smoke", "eval-test", "eval-llm", "bench", "ingest"}
    assert expected <= commands


def _expand(token: str) -> list[str]:
    match = re.search(r"\{([A-Za-z0-9_,]+)\}", token)
    if not match:
        return [token]
    return [token[: match.start()] + part + token[match.end() :] for part in match.group(1).split(",")]


def _documented_modules() -> dict[str, set[str]]:
    """Files named in the ARCHITECTURE module block, keyed by top folder: src/jobmatch, eval, bench."""
    text = (ROOT / "docs" / "ARCHITECTURE.md").read_text(encoding="utf-8")
    block = text.split("## Modules", 1)[1].split("```", 2)[1]
    found: dict[str, set[str]] = {"src/jobmatch": set(), "eval": set(), "bench": set()}
    top, folder = "src/jobmatch", ""
    for line in block.splitlines():
        if not line.strip() or line.strip() == "src/jobmatch/":
            continue
        first = line.split()[0]
        if not line.startswith(" "):
            top, folder = first.rstrip("/"), ""
        elif line.startswith("  ") and not line.startswith("   "):
            folder = first if first.endswith("/") else ""
        for token in _PY_TOKEN_RE.findall(line):
            for name in _expand(token):
                found[top].add(folder + name if top == "src/jobmatch" else name)
    return found


def test_architecture_module_list_matches_src_jobmatch() -> None:
    documented = _documented_modules()["src/jobmatch"]
    src = ROOT / "src" / "jobmatch"
    actual = {
        str(path.relative_to(src))
        for path in src.rglob("*.py")
        if path.name != "__init__.py" and "__pycache__" not in path.parts
    }
    assert sorted(actual - documented) == [], "modules missing from docs/ARCHITECTURE.md"
    assert sorted(documented - actual) == [], "docs/ARCHITECTURE.md names modules that do not exist"


def test_architecture_eval_and_bench_files_exist() -> None:
    documented = _documented_modules()
    for top in ("eval", "bench"):
        assert documented[top], f"no {top}/ files listed"
        missing = sorted(name for name in documented[top] if not (ROOT / top / name).is_file())
        assert not missing, f"docs/ARCHITECTURE.md lists {top}/ files that do not exist: {missing}"


def test_release_queue_is_one_ordered_list_with_risk_and_rollback_for_each_step() -> None:
    text = (ROOT / "autopilot" / "RELEASE-QUEUE.md").read_text(encoding="utf-8")
    steps = re.split(r"^### ", text, flags=re.MULTILINE)[1:]
    assert len(steps) >= 10
    numbers = [int(re.match(r"(\d+)\.", step).group(1)) for step in steps]  # type: ignore[union-attr]
    assert numbers == list(range(1, len(steps) + 1)), "steps must be numbered 1..N once, in order"
    for number, step in zip(numbers, steps, strict=True):
        assert "**Risk:**" in step, f"step {number} has no risk"
        assert "**Rollback:**" in step, f"step {number} has no rollback"
    assert "file:///" not in text, "links must be relative to the repo, not to one machine"
