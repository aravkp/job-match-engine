"""Phase 0 probe 1: verify function calling returns a call and accepts its response."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from google import genai
from google.genai import errors, types

from jobmatch.probes import (
    GenAIClientProtocol,
    ProbeConfigError,
    ProbeOutcome,
    emit_outcome,
    load_probe_limits,
    require_gemini_api_key,
    resolve_probe_model,
)

TABLE_PROBE = "Function calling returns a call and accepts its response"
_TOOL_NAME = "get_city_timezone"


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Probe whether the configured default LLM returns a function call and accepts its response.",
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
    """Execute the two-step function calling probe against the provided GenAI client."""
    tool_decl = types.FunctionDeclaration(
        name=_TOOL_NAME,
        description="Return the IANA timezone for a city.",
        parameters_json_schema={
            "type": "object",
            "properties": {
                "city": {"type": "string", "description": "City name"},
            },
            "required": ["city"],
            "additionalProperties": False,
        },
    )
    tools: types.ToolListUnion = [types.Tool(function_declarations=[tool_decl])]
    disable_afc = types.AutomaticFunctionCallingConfig(disable=True)

    contents: list[types.ContentUnionDict] = [
        types.Content(
            role="user",
            parts=[types.Part(text=f"What is the IANA timezone for Bengaluru? Call {_TOOL_NAME} first.")],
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
                        mode=types.FunctionCallingConfigMode.ANY,
                        allowed_function_names=[_TOOL_NAME],
                    )
                ),
                automatic_function_calling=disable_afc,
            ),
        )
    except errors.APIError as exc:
        return ProbeOutcome(
            passed=False,
            summary=f"function_calling (model={model}, requests=1, error=APIError:{exc.code})",
            table_probe=TABLE_PROBE,
            table_result=f"FAIL ({model}: APIError {exc.code})",
        )

    candidates1 = resp1.candidates or []
    content1 = candidates1[0].content if candidates1 else None
    calls = resp1.function_calls or []
    matching_call = next((call for call in calls if call.name == _TOOL_NAME), None)
    if content1 is None or matching_call is None:
        return ProbeOutcome(
            passed=False,
            summary=f"function_calling (model={model}, requests=1, tool_call=missing)",
            table_probe=TABLE_PROBE,
            table_result=f"FAIL ({model}: no function call returned)",
        )

    # Append the model's candidate content unmodified so any thought signatures are preserved.
    contents.append(content1)
    contents.append(
        types.Content(
            role="user",
            parts=[
                types.Part(
                    function_response=types.FunctionResponse(
                        id=matching_call.id,
                        name=matching_call.name,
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
            ),
        )
    except errors.APIError as exc:
        return ProbeOutcome(
            passed=False,
            summary=f"function_calling (model={model}, requests=2, error=APIError:{exc.code})",
            table_probe=TABLE_PROBE,
            table_result=f"FAIL ({model}: turn-2 APIError {exc.code})",
        )

    answer_text = (resp2.text or "").strip()
    if not answer_text:
        return ProbeOutcome(
            passed=False,
            summary=f"function_calling (model={model}, requests=2, tool_call=ok, response_ok=false)",
            table_probe=TABLE_PROBE,
            table_result=f"FAIL ({model}: empty follow-up response)",
        )

    return ProbeOutcome(
        passed=True,
        summary=f"function_calling (model={model}, requests=2, tool_call={_TOOL_NAME}, response_ok=true)",
        table_probe=TABLE_PROBE,
        table_result=f"PASS ({model})",
    )


def main(
    argv: Sequence[str] | None = None,
    *,
    client: GenAIClientProtocol | None = None,
) -> int:
    """CLI entrypoint for the function-calling probe."""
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
