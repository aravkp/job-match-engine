"""scripts/check_readme.py: README results are TBD or link to a real results file (CLAUDE.md rule 4)."""

from __future__ import annotations

from pathlib import Path

import pytest

from scripts.check_readme import check_readme, main

ROOT = Path(__file__).resolve().parent.parent

TEMPLATE = """# Title

## Results

TBD test queries. Ranges are 95% intervals.

| System | nDCG@10 | Change from the row above | p95 latency |
|---|---|---|---|
| Postgres full-text | {cell} | | offline |
| Hybrid (RRF) | TBD | TBD | TBD |

<!-- a note to the author with 0.42 in it is not a result -->

### Scale

| | Live service | Local benchmark (100,000 postings) |
|---|---|---|
| HNSW recall@100 | TBD | TBD |

## How it works

| Not results | 0.99 |
|---|---|
| x | 12 ms |
"""


def _write(tmp_path: Path, cell: str, files: dict[str, str] | None = None) -> Path:
    for rel, content in (files or {}).items():
        path = tmp_path / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    readme = tmp_path / "README.md"
    readme.write_text(TEMPLATE.format(cell=cell), encoding="utf-8")
    return readme


def test_the_real_readme_passes() -> None:
    assert check_readme(ROOT / "README.md", ROOT) == []
    assert main(["--readme", str(ROOT / "README.md"), "--root", str(ROOT)]) == 0


def test_tbd_cells_pass_and_tables_outside_results_are_not_checked(tmp_path: Path) -> None:
    assert check_readme(_write(tmp_path, "TBD"), tmp_path) == []


@pytest.mark.parametrize("cell", ["0.412", "0.41 (0.38-0.45)", "TBD (0.41)", "+3%", "**0.5**"])
def test_a_planted_bare_number_fails(tmp_path: Path, cell: str) -> None:
    problems = check_readme(_write(tmp_path, cell), tmp_path)
    assert len(problems) == 1
    assert "has a number but no link" in problems[0].message and problems[0].line == 9
    assert main(["--readme", str(tmp_path / "README.md"), "--root", str(tmp_path)]) == 1


def test_a_number_linked_to_an_existing_real_results_file_passes(tmp_path: Path) -> None:
    files = {"eval/results/retrieval_test.json": '{"split": "test", "ndcg": 0.41}'}
    readme = _write(tmp_path, "[0.41](eval/results/retrieval_test.json)", files)
    assert check_readme(readme, tmp_path) == []
    readme = _write(tmp_path, "0.41 ([file](eval/results/retrieval_test.json#hybrid))", files)
    assert check_readme(readme, tmp_path) == []


@pytest.mark.parametrize(
    ("cell", "files", "expected"),
    [
        ("[0.41](eval/results/missing.json)", {}, "does not exist"),
        ("[0.41](bench/results/x.md)", {"bench/results/x.md": "Data: made-up data (SYNTHETIC)"}, "made-up or smoke"),
        ("[0.41](eval/results/smoke.json)", {"eval/results/smoke.json": "{}"}, "made-up or smoke"),
        ("[0.41](docs/EVAL.md)", {"docs/EVAL.md": "x"}, "has a number but no link"),
    ],
)
def test_links_to_missing_made_up_or_non_results_files_fail(
    tmp_path: Path, cell: str, files: dict[str, str], expected: str
) -> None:
    problems = check_readme(_write(tmp_path, cell, files), tmp_path)
    assert problems and any(expected in p.message for p in problems)


def test_the_committed_bench_results_are_made_up_so_they_cannot_be_quoted(tmp_path: Path) -> None:
    paths = sorted((ROOT / "bench" / "results").glob("*.*"))
    assert paths
    for path in paths:
        readme = _write(tmp_path, f"[1.0](bench/results/{path.name})")
        problems = check_readme(readme, ROOT)  # links resolve against the real repo
        assert any("made-up or smoke" in p.message for p in problems), path.name


def test_a_synthetic_smoke_line_in_results_fails(tmp_path: Path) -> None:
    readme = _write(tmp_path, "TBD")
    text = readme.read_text().replace("TBD test queries.", "[SYNTHETIC] nDCG 0.9 on the smoke corpus.")
    readme.write_text(text, encoding="utf-8")
    assert any("[SYNTHETIC]" in p.message for p in check_readme(readme, tmp_path))


def test_final_mode_also_fails_on_tbd_and_empty_cells(tmp_path: Path) -> None:
    files = {"eval/results/r.json": "{}"}
    readme = _write(tmp_path, "[0.41](eval/results/r.json)", files)
    assert check_readme(readme, tmp_path) == []
    final = check_readme(readme, tmp_path, final=True)
    assert final and all("still empty or TBD" in p.message for p in final)
    assert any(p.line == 9 for p in final)  # the empty "change" cell in the first row
    assert main(["--readme", str(ROOT / "README.md"), "--root", str(ROOT), "--final"]) == 1  # TBD today


def test_no_results_section_is_a_problem(tmp_path: Path) -> None:
    readme = tmp_path / "README.md"
    readme.write_text("# Title\n\n## How it works\n", encoding="utf-8")
    assert check_readme(readme, tmp_path)[0].message.startswith('no "## Results"')
