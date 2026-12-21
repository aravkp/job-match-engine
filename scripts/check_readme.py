"""Check that the README's results are honest (CLAUDE.md rule 4).

In the "## Results" section, every table cell that holds a number must link to an existing file in eval/results/ or
bench/results/, and that file must not be made-up or smoke data. A cell with no number apart from "TBD" passes. The
header row and the first column (row labels such as "nDCG@10" or "HNSW recall@100") are names, not results, and are
not checked. Any link in the section to a results file must exist and be real data, wherever it appears.

    uv run python scripts/check_readme.py            # exit 1 and one line per problem if the README breaks a rule
    uv run python scripts/check_readme.py --final    # before launch (PRD Phase 8): also no TBD and no empty cell
"""

from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass
from pathlib import Path

RESULTS_DIRS: tuple[str, ...] = ("eval/results/", "bench/results/")
_LINK_RE = re.compile(r"\[([^\]]*)\]\(([^)\s]+)\)")
_SYNTHETIC_RE = re.compile(r"synthetic|made-up|smoke", re.IGNORECASE)


@dataclass(frozen=True)
class Problem:
    line: int
    message: str

    def __str__(self) -> str:
        return f"README line {self.line}: {self.message}"


def results_section(text: str) -> list[tuple[int, str]]:
    """The lines (1-based number, text) from '## Results' up to the next level-2 heading."""
    lines = text.splitlines()
    out: list[tuple[int, str]] = []
    inside = False
    in_comment = False
    for number, line in enumerate(lines, start=1):
        if line.startswith("## "):
            if inside:
                break
            inside = line.strip() == "## Results"
            continue
        if not inside:
            continue
        # HTML comments are notes to the author, not results.
        if in_comment:
            if "-->" in line:
                in_comment = False
                line = line.split("-->", 1)[1]
            else:
                continue
        line = re.sub(r"<!--.*?-->", "", line)
        if "<!--" in line:
            line, in_comment = line.split("<!--", 1)[0], True
        out.append((number, line))
    return out


def _split_row(line: str) -> list[str]:
    cells = line.strip().strip("|").split("|")
    return [cell.strip() for cell in cells]


def _is_separator(cells: list[str]) -> bool:
    return all(re.fullmatch(r":?-{3,}:?", cell) for cell in cells if cell)


def _results_link_problem(target: str, root: Path) -> str | None:
    """None if the target is an existing, real results file; else what is wrong."""
    path = target.split("#", 1)[0]
    if not path.startswith(RESULTS_DIRS):
        return f"links to {target!r}, which is not in {' or '.join(RESULTS_DIRS)}"
    file = root / path
    if not file.is_file():
        return f"links to {path}, which does not exist"
    if _SYNTHETIC_RE.search(path) or _SYNTHETIC_RE.search(file.read_text(encoding="utf-8", errors="replace")):
        return f"links to {path}, which holds made-up or smoke data, not a result"
    return None


def check_readme(readme: Path, root: Path, *, final: bool = False) -> list[Problem]:
    problems: list[Problem] = []
    section = results_section(readme.read_text(encoding="utf-8"))
    if not section:
        return [Problem(1, 'no "## Results" section found')]

    for number, line in section:
        if "[SYNTHETIC]" in line:
            problems.append(Problem(number, "a [SYNTHETIC] smoke line is quoted as a result"))
        for _, target in _LINK_RE.findall(line):
            if target.split("#", 1)[0].startswith(RESULTS_DIRS):
                problem = _results_link_problem(target, root)
                if problem:
                    problems.append(Problem(number, problem))

    table: list[tuple[int, list[str]]] = []
    for number, line in [*section, (0, "")]:
        if line.lstrip().startswith("|"):
            table.append((number, _split_row(line)))
            continue
        if table:
            body = [(n, cells) for n, cells in table[1:] if not _is_separator(cells)]
            for row_number, cells in body:
                for cell in cells[1:]:
                    problems.extend(_check_cell(cell, row_number, root, final=final))
            table = []
    return problems


def _check_cell(cell: str, line: int, root: Path, *, final: bool = False) -> list[Problem]:
    if final and (not cell or "TBD" in cell):
        return [Problem(line, f"the cell {cell!r} is still empty or TBD (use a dash for a cell that does not apply)")]
    targets = [target for _, target in _LINK_RE.findall(cell)]
    bare = _LINK_RE.sub(lambda m: m.group(1), cell).replace("TBD", "")
    if not re.search(r"\d", bare):
        return []
    if any(_results_link_problem(target, root) is None for target in targets):
        return []
    return [
        Problem(line, f"the cell {cell!r} has a number but no link to a real file in eval/results/ or bench/results/")
    ]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    root_default = Path(__file__).resolve().parent.parent
    parser.add_argument("--readme", type=Path, default=root_default / "README.md")
    parser.add_argument("--root", type=Path, default=root_default, help="the repo root that links are relative to")
    parser.add_argument("--final", action="store_true", help="also fail on TBD and empty cells (the launch check)")
    args = parser.parse_args(argv)
    problems = check_readme(args.readme, args.root, final=args.final)
    for problem in problems:
        print(problem)
    if not problems:
        print("README results: every cell is TBD or links to a real results file.")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
