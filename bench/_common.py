"""Shared helpers for bench scripts: host and data descriptions, made-up query texts, result files."""

from __future__ import annotations

import json
import os
import platform
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from jobmatch.config import PROJECT_ROOT

DEFAULT_RESULTS_DIR = PROJECT_ROOT / "bench" / "results"

# Made-up job searches. Ordinary queries a seeker might type; no real person or posting.
BENCH_QUERIES: tuple[str, ...] = (
    "python backend engineer",
    "senior data engineer spark airflow",
    "frontend developer react typescript",
    "machine learning engineer pytorch",
    "devops engineer kubernetes terraform",
    "android developer kotlin",
    "ios engineer swift",
    "golang microservices developer",
    "java spring boot engineer",
    "c++ systems programmer linux",
    "c# .net developer azure",
    "site reliability engineer on call",
    "product designer figma",
    "data analyst sql dashboards",
    "remote full stack engineer node",
    "entry level software engineer bengaluru",
    "staff engineer distributed systems",
    "security engineer cloud",
    "qa automation engineer selenium",
    "rust developer embedded",
)


def host_description() -> dict[str, Any]:
    """Describe the machine without its hostname (a laptop's hostname often carries its owner's name)."""
    return {
        "os": f"{platform.system()} {platform.release()}",
        "machine": platform.machine(),
        "processor": platform.processor() or "unknown",
        "cpu_count": os.cpu_count(),
        "python": platform.python_version(),
        "label": f"local {platform.system()} {platform.machine()}, {os.cpu_count()} logical cores",
    }


def data_origin(is_synthetic: bool) -> str:
    return "made-up data (SYNTHETIC)" if is_synthetic else "real data"


def write_results(*, out_dir: Path, stem: str, payload: dict[str, Any], markdown: str) -> tuple[Path, Path]:
    """Write `<stem>-<UTC date>.json` and `.md` into `out_dir`; return both paths."""
    out_dir.mkdir(parents=True, exist_ok=True)
    date = datetime.now(UTC).strftime("%Y-%m-%d")
    json_path = out_dir / f"{stem}-{date}.json"
    md_path = out_dir / f"{stem}-{date}.md"
    json_path.write_text(json.dumps(payload, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    md_path.write_text(markdown.rstrip() + "\n", encoding="utf-8")
    return json_path, md_path
