"""Phase 0 probe 2: verify response_json_schema output validates with Pydantic."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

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

TABLE_PROBE = "`response_json_schema` output validates with Pydantic"


class JsonSchemaProbeOutput(BaseModel):
    """Minimal schema exercised by the response_json_schema probe."""

    model_config = ConfigDict(extra="forbid")

    role_family: str = Field(min_length=1)
    seniority: Literal["entry", "mid", "senior"]
    skills: list[str]
    remote: bool


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Probe whether response_json_schema output from the default LLM validates with Pydantic.",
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
        help="Optional model override (defaults to llm.default_model in config/limits.yaml).",
    )
    return parser


def run_probe(client: GenAIClientProtocol, *, model: str) -> ProbeOutcome:
    """Run a single structured-output request and validate it with Pydantic."""
    prompt = (
        "Extract structured fields as JSON for this synthetic job snippet: "
        "'Entry-level backend engineer in Bengaluru working with Python and SQL, on-site.'"
    )
    try:
        response = client.models.generate_content(
            model=model,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_json_schema=JsonSchemaProbeOutput.model_json_schema(),
            ),
        )
    except errors.APIError as exc:
        return ProbeOutcome(
            passed=False,
            summary=f"response_json_schema (model={model}, requests=1, error=APIError:{exc.code})",
            table_probe=TABLE_PROBE,
            table_result=f"FAIL ({model}: APIError {exc.code})",
        )

    raw_text = (response.text or "").strip()
    if not raw_text:
        return ProbeOutcome(
            passed=False,
            summary=f"response_json_schema (model={model}, requests=1, validated=false, reason=empty_response)",
            table_probe=TABLE_PROBE,
            table_result=f"FAIL ({model}: empty response)",
        )

    try:
        JsonSchemaProbeOutput.model_validate_json(raw_text)
    except ValidationError:
        return ProbeOutcome(
            passed=False,
            summary=f"response_json_schema (model={model}, requests=1, validated=false, reason=validation_error)",
            table_probe=TABLE_PROBE,
            table_result=f"FAIL ({model}: Pydantic validation failed)",
        )

    return ProbeOutcome(
        passed=True,
        summary=f"response_json_schema (model={model}, requests=1, validated=true)",
        table_probe=TABLE_PROBE,
        table_result=f"PASS ({model})",
    )


def main(
    argv: Sequence[str] | None = None,
    *,
    client: GenAIClientProtocol | None = None,
) -> int:
    """CLI entrypoint for the response_json_schema probe."""
    args = _build_parser().parse_args(argv)
    try:
        api_key = require_gemini_api_key()
        limits = load_probe_limits(args.limits_path)
        model = resolve_probe_model(limits, override=args.model)
    except ProbeConfigError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    active_client = client if client is not None else genai.Client(api_key=api_key)
    outcome = run_probe(active_client, model=model)
    return emit_outcome(outcome)


if __name__ == "__main__":
    raise SystemExit(main())
