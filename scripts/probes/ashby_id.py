"""Phase 0 probe 5: check whether Ashby job objects include an `id` field."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

import httpx

from jobmatch.config import LimitsConfig
from jobmatch.probes import (
    ProbeConfigError,
    ProbeOutcome,
    emit_outcome,
    load_probe_limits,
    require_board_token,
    run_ats_field_probe,
)

TABLE_PROBE = "Ashby job objects include `id`"
_ASHBY_URL_TEMPLATE = "https://api.ashbyhq.com/posting-api/job-board/{token}?includeCompensation=true"


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Probe an Ashby job board response for the `id` field; prints field names and counts only.",
    )
    parser.add_argument(
        "board_token",
        nargs="?",
        default=None,
        help="Ashby board token (required).",
    )
    parser.add_argument(
        "--limits-path",
        type=Path,
        default=None,
        help="Optional path to limits.yaml (defaults to config/limits.yaml).",
    )
    return parser


def run_probe(
    board_token: str,
    *,
    limits: LimitsConfig,
    http_client: httpx.Client | None = None,
) -> ProbeOutcome:
    """Fetch one Ashby job board response and summarize `id` presence without printing posting text."""
    return run_ats_field_probe(
        probe_name="ashby_id",
        table_probe=TABLE_PROBE,
        url=_ASHBY_URL_TEMPLATE.format(token=board_token),
        required_field="id",
        limits=limits,
        http_client=http_client,
    )


def main(
    argv: Sequence[str] | None = None,
    *,
    http_client: httpx.Client | None = None,
) -> int:
    """CLI entrypoint for the Ashby `id` probe."""
    args = _build_parser().parse_args(argv)
    try:
        token = require_board_token(args.board_token, "Ashby")
        limits = load_probe_limits(args.limits_path)
    except ProbeConfigError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    outcome = run_probe(token, limits=limits, http_client=http_client)
    return emit_outcome(outcome)


if __name__ == "__main__":
    raise SystemExit(main())
