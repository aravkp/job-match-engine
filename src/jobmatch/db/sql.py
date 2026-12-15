"""Loader for `-- name: <query_name>` blocks in plain .sql files."""

from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

QUERIES_DIR = Path(__file__).resolve().parent / "queries"
_NAME_MARKER_RE = re.compile(r"^\s*--\s*name:\s*([A-Za-z_][A-Za-z0-9_]*)\s*$")


def _finalize_block(name: str, lines: list[str]) -> str:
    # Trim leading blank lines and trailing blank or comment-only lines (header comments for the next query).
    start = 0
    while start < len(lines) and not lines[start].strip():
        start += 1
    end = len(lines)
    while end > start:
        stripped = lines[end - 1].strip()
        if not stripped or stripped.startswith("--"):
            end -= 1
        else:
            break
    body = "\n".join(lines[start:end]).strip()
    if not body:
        raise ValueError(f"SQL query '{name}' has an empty body")
    return body


def parse_sql_queries(sql_text: str) -> dict[str, str]:
    """Parse named SQL query blocks delimited by `-- name: <identifier>` lines."""
    queries: dict[str, str] = {}
    current_name: str | None = None
    current_lines: list[str] = []

    for line in sql_text.splitlines():
        match = _NAME_MARKER_RE.match(line)
        if match:
            if current_name is not None:
                queries[current_name] = _finalize_block(current_name, current_lines)
            next_name = match.group(1)
            if next_name in queries:
                raise ValueError(f"Duplicate SQL query name: '{next_name}'")
            current_name = next_name
            current_lines = []
        elif current_name is not None:
            current_lines.append(line)

    if current_name is not None:
        queries[current_name] = _finalize_block(current_name, current_lines)

    return queries


@lru_cache(maxsize=16)
def _load_queries_cached(resolved_path: Path) -> dict[str, str]:
    if not resolved_path.is_file():
        raise FileNotFoundError(f"SQL query file not found: {resolved_path}")
    return parse_sql_queries(resolved_path.read_text(encoding="utf-8"))


def load_queries(filename: str = "key_queries.sql", *, queries_dir: Path | None = None) -> dict[str, str]:
    """Load all named queries from a .sql file inside src/jobmatch/db/queries/."""
    base_dir = QUERIES_DIR if queries_dir is None else queries_dir
    return dict(_load_queries_cached((base_dir / filename).resolve()))


def get_query(name: str, filename: str = "key_queries.sql", *, queries_dir: Path | None = None) -> str:
    """Return a single named SQL query from the given .sql file."""
    queries = load_queries(filename, queries_dir=queries_dir)
    if name not in queries:
        raise KeyError(f"SQL query '{name}' not found in '{filename}'")
    return queries[name]
