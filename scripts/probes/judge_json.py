"""Phase 0 probe 4: verify the configured judge model returns valid JSON on 20 of 20 tries."""

from __future__ import annotations

import argparse
import sys
import time
from collections.abc import Sequence
from pathlib import Path

from google import genai
from google.genai import errors, types
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from jobmatch.probes import (
    GenAIClientProtocol,
    ProbeConfigError,
    ProbeOutcome,
    emit_outcome,
    load_probe_limits,
    require_gemini_api_key,
    resolve_probe_model,
)

TABLE_PROBE = "Judge model returns valid JSON on 20 of 20 tries"
_DEFAULT_TRIES = 20


class JudgeProbeOutput(BaseModel):
    """Schema used to verify reliable JSON output from the judge model."""

    model_config = ConfigDict(extra="forbid")

    relevant: bool
    score: int = Field(ge=0, le=3)
    reason: str = Field(min_length=1)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Probe whether the configured judge model returns valid JSON on 20 of 20 tries.",
    )
    parser.add_argument(
        "--limits-path",
        type=Path,
        default=None,
        help="Optional path to limits.yaml (defaults to config/limits.yaml).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Optional model override (defaults to llm.judge_model in config/limits.yaml).",
    )
    parser.add_argument(
        "--tries",
        type=int,
        default=_DEFAULT_TRIES,
        help="Number of trials to run (default: 20).",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=0.0,
        help="Optional seconds to sleep between requests for RPM pacing (default: 0.0).",
    )
    return parser


def run_probe(
    client: GenAIClientProtocol,
    *,
    model: str,
    tries: int = _DEFAULT_TRIES,
    delay_seconds: float = 0.0,
) -> ProbeOutcome:
    """Run repeated JSON-schema requests against the judge model and count valid outputs."""
    schema = JudgeProbeOutput.model_json_schema()
    valid_count = 0
    api_errors = 0
    parse_errors = 0

    for idx in range(tries):
        if idx > 0 and delay_seconds > 0.0:
            time.sleep(delay_seconds)
        prompt = (
            f"Trial {idx + 1}: Score (0-3) whether query 'Python backend intern Bengaluru' matches "
            "synthetic posting 'Entry-level Python API Engineer (Bengaluru)'. Respond with JSON only."
        )
        try:
            response = client.models.generate_content(
                model=model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_json_schema=schema,
                ),
            )
        except errors.APIError:
            api_errors += 1
            continue

        raw_text = (response.text or "").strip()
        if not raw_text:
            parse_errors += 1
            continue

        try:
            JudgeProbeOutput.model_validate_json(raw_text)
        except ValidationError:
            parse_errors += 1
            continue

        valid_count += 1

    passed = valid_count == tries
    return ProbeOutcome(
        passed=passed,
        summary=(
            f"judge_json (model={model}, valid={valid_count}/{tries}, "
            f"api_errors={api_errors}, parse_errors={parse_errors})"
        ),
        table_probe=TABLE_PROBE,
        table_result=f"{'PASS' if passed else 'FAIL'} ({model}, {valid_count}/{tries})",
    )


def main(
    argv: Sequence[str] | None = None,
    *,
    client: GenAIClientProtocol | None = None,
) -> int:
    """CLI entrypoint for the 20-trial judge JSON reliability probe."""
    args = _build_parser().parse_args(argv)
    if args.tries < 1:
        print("Error: --tries must be >= 1.", file=sys.stderr)
        return 2
    if args.delay < 0.0:
        print("Error: --delay must be >= 0.", file=sys.stderr)
        return 2

    try:
        api_key = require_gemini_api_key()
        limits = load_probe_limits(args.limits_path)
        model = resolve_probe_model(limits, use_judge=True, override=args.model)
    except ProbeConfigError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    active_client = client if client is not None else genai.Client(api_key=api_key)
    outcome = run_probe(active_client, model=model, tries=args.tries, delay_seconds=args.delay)
    return emit_outcome(outcome)


if __name__ == "__main__":
    raise SystemExit(main())
