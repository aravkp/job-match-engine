"""Phase 0 probe 3: verify whether tools and response_json_schema work together."""

from __future__ import annotations

import argparse
import sys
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

TABLE_PROBE = "Tools and JSON schema together"
_TOOL_NAME = "get_city_timezone"


class ToolsAndSchemaProbeOutput(BaseModel):
    """Schema requested alongside tool declarations."""

    model_config = ConfigDict(extra="forbid")

    city: str = Field(min_length=1)
    timezone: str = Field(min_length=1)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Probe whether function calling tools and response_json_schema can be combined.",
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


def _validate_json_response(
    raw_text: str | None,
    *,
    model: str,
    requests_used: int,
    tool_called: bool,
) -> ProbeOutcome:
    cleaned = (raw_text or "").strip()
    if not cleaned:
        return ProbeOutcome(
            passed=False,
            summary=(
                f"tools_and_schema (model={model}, requests={requests_used}, "
                f"tool_called={str(tool_called).lower()}, validated=false, reason=empty_response)"
            ),
            table_probe=TABLE_PROBE,
            table_result=f"FAIL ({model}: empty response)",
        )
    try:
        ToolsAndSchemaProbeOutput.model_validate_json(cleaned)
    except ValidationError:
        return ProbeOutcome(
            passed=False,
            summary=(
                f"tools_and_schema (model={model}, requests={requests_used}, "
                f"tool_called={str(tool_called).lower()}, validated=false, reason=validation_error)"
            ),
            table_probe=TABLE_PROBE,
            table_result=f"FAIL ({model}: invalid JSON for schema)",
        )
    return ProbeOutcome(
        passed=True,
        summary=(
            f"tools_and_schema (model={model}, requests={requests_used}, "
            f"tool_called={str(tool_called).lower()}, validated=true)"
        ),
        table_probe=TABLE_PROBE,
        table_result=f"PASS ({model})",
    )


def run_probe(client: GenAIClientProtocol, *, model: str) -> ProbeOutcome:
    """Send a request combining tools and response_json_schema, completing a tool call if requested."""
    tool_decl = types.FunctionDeclaration(
        name=_TOOL_NAME,
        description="Return the IANA timezone for a city.",
        parameters_json_schema={
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
            "additionalProperties": False,
        },
    )
    tools: types.ToolListUnion = [types.Tool(function_declarations=[tool_decl])]
    disable_afc = types.AutomaticFunctionCallingConfig(disable=True)
    schema = ToolsAndSchemaProbeOutput.model_json_schema()

    contents: list[types.ContentUnionDict] = [
        types.Content(
            role="user",
            parts=[types.Part(text="Return JSON with city='Bengaluru' and its IANA timezone.")],
        )
    ]

    try:
        resp1 = client.models.generate_content(
            model=model,
            contents=contents,
            config=types.GenerateContentConfig(
                tools=tools,
                tool_config=types.ToolConfig(
                    function_calling_config=types.FunctionCallingConfig(
                        mode=types.FunctionCallingConfigMode.AUTO,
                    )
                ),
                automatic_function_calling=disable_afc,
                response_mime_type="application/json",
                response_json_schema=schema,
            ),
        )
    except errors.APIError as exc:
        return ProbeOutcome(
            passed=False,
            summary=f"tools_and_schema (model={model}, requests=1, error=APIError:{exc.code})",
            table_probe=TABLE_PROBE,
            table_result=f"FAIL ({model}: APIError {exc.code})",
        )

    calls = resp1.function_calls or []
    if not calls:
        return _validate_json_response(resp1.text, model=model, requests_used=1, tool_called=False)

    candidates1 = resp1.candidates or []
    content1 = candidates1[0].content if candidates1 else None
    first_call = calls[0]
    if content1 is None:
        return ProbeOutcome(
            passed=False,
            summary=f"tools_and_schema (model={model}, requests=1, error=missing_candidate_content)",
            table_probe=TABLE_PROBE,
            table_result=f"FAIL ({model}: missing candidate content)",
        )

    contents.append(content1)
    contents.append(
        types.Content(
            role="user",
            parts=[
                types.Part(
                    function_response=types.FunctionResponse(
                        id=first_call.id,
                        name=first_call.name,
                        response={"output": {"timezone": "Asia/Kolkata"}},
                    )
                )
            ],
        )
    )

    try:
        resp2 = client.models.generate_content(
            model=model,
            contents=contents,
            config=types.GenerateContentConfig(
                tools=tools,
                tool_config=types.ToolConfig(
                    function_calling_config=types.FunctionCallingConfig(
                        mode=types.FunctionCallingConfigMode.NONE,
                    )
                ),
                automatic_function_calling=disable_afc,
                response_mime_type="application/json",
                response_json_schema=schema,
            ),
        )
    except errors.APIError as exc:
        return ProbeOutcome(
            passed=False,
            summary=f"tools_and_schema (model={model}, requests=2, error=APIError:{exc.code})",
            table_probe=TABLE_PROBE,
            table_result=f"FAIL ({model}: turn-2 APIError {exc.code})",
        )

    return _validate_json_response(resp2.text, model=model, requests_used=2, tool_called=True)


def main(
    argv: Sequence[str] | None = None,
    *,
    client: GenAIClientProtocol | None = None,
) -> int:
    """CLI entrypoint for the combined tools + response_json_schema probe."""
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
