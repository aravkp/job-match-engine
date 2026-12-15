"""Offline tests for Phase 0 probe scripts using a fake GenAI client and respx."""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Protocol

import httpx
import pytest
import respx
import yaml
from google.genai import errors, types

from jobmatch.config import DEFAULT_LIMITS_PATH, load_limits
from scripts.probes import (
    ashby_id,
    function_calling,
    greenhouse_first_published,
    json_schema,
    judge_json,
    tools_and_schema,
)


class ProbeMain(Protocol):
    def __call__(self, argv: Sequence[str] | None = None) -> int: ...


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROBES_DIR = PROJECT_ROOT / "scripts" / "probes"
PROBE_MODULES: list[tuple[str, ProbeMain, str]] = [
    ("function_calling", function_calling.main, "GEMINI_API_KEY"),
    ("json_schema", json_schema.main, "GEMINI_API_KEY"),
    ("tools_and_schema", tools_and_schema.main, "GEMINI_API_KEY"),
    ("judge_json", judge_json.main, "GEMINI_API_KEY"),
    ("ashby_id", ashby_id.main, "board token"),
    ("greenhouse_first_published", greenhouse_first_published.main, "board token"),
]
_MODEL_NAME_RE = re.compile(r"gemini-[0-9]|gemma-?[0-9]|bge-(small|base|large|reranker)|MiniLM|ms-marco|EmbeddingGemma")

ResponseFactory = Callable[
    [str, types.ContentListUnionDict, types.GenerateContentConfigOrDict | None],
    types.GenerateContentResponse,
]


class RecordedGenAICall:
    """Captured arguments of a single generate_content call."""

    def __init__(
        self,
        model: str,
        contents: types.ContentListUnionDict,
        config: types.GenerateContentConfigOrDict | None,
    ) -> None:
        self.model = model
        self.contents = contents
        self.config = config


class FakeGenAIModels:
    """Fake client.models implementing GenAIModelsProtocol from scripted responses."""

    def __init__(self, responses: list[types.GenerateContentResponse | ResponseFactory | Exception]) -> None:
        self._responses = list(responses)
        self.calls: list[RecordedGenAICall] = []

    def generate_content(
        self,
        *,
        model: str,
        contents: types.ContentListUnionDict,
        config: types.GenerateContentConfigOrDict | None = None,
    ) -> types.GenerateContentResponse:
        self.calls.append(RecordedGenAICall(model=model, contents=contents, config=config))
        if not self._responses:
            raise AssertionError("FakeGenAIModels received more generate_content calls than expected.")
        item = self._responses.pop(0)
        if isinstance(item, Exception):
            raise item
        if callable(item):
            return item(model, contents, config)
        return item


class FakeGenAIClient:
    """Fake google.genai.Client wrapper for offline probe tests."""

    def __init__(self, responses: list[types.GenerateContentResponse | ResponseFactory | Exception]) -> None:
        self._models = FakeGenAIModels(responses)

    @property
    def models(self) -> FakeGenAIModels:
        return self._models


def _text_response(text: str) -> types.GenerateContentResponse:
    return types.GenerateContentResponse(
        candidates=[
            types.Candidate(
                content=types.Content(
                    role="model",
                    parts=[types.Part(text=text)],
                )
            )
        ]
    )


def _function_call_response(
    *,
    call_id: str,
    name: str,
    args: dict[str, object],
    thought_signature: bytes | None = None,
) -> types.GenerateContentResponse:
    return types.GenerateContentResponse(
        candidates=[
            types.Candidate(
                content=types.Content(
                    role="model",
                    parts=[
                        types.Part(
                            function_call=types.FunctionCall(id=call_id, name=name, args=args),
                            thought_signature=thought_signature,
                        )
                    ],
                )
            )
        ]
    )


def _write_limits_with_judge(tmp_path: Path, judge_name: str = "synthetic-judge-model") -> Path:
    raw = yaml.safe_load(DEFAULT_LIMITS_PATH.read_text(encoding="utf-8"))
    assert isinstance(raw, dict)
    llm_cfg = raw["llm"]
    assert isinstance(llm_cfg, dict)
    models_cfg = llm_cfg["models"]
    assert isinstance(models_cfg, dict)
    llm_cfg["judge_model"] = judge_name
    models_cfg[judge_name] = {
        "rpm": 15,
        "rpd": 500,
        "input_tpm": 250000,
        "checked_on": None,
        "paid_input_usd": 0.0,
        "paid_output_usd": 0.0,
    }
    target = tmp_path / "limits.yaml"
    target.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return target


def test_probes_directory_has_one_script_per_probe() -> None:
    scripts = sorted(p.stem for p in PROBES_DIR.glob("*.py") if p.name != "__init__.py")
    assert scripts == sorted(name for name, _, _ in PROBE_MODULES)


@pytest.mark.parametrize(("name", "entry", "_hint"), PROBE_MODULES, ids=[name for name, _, _ in PROBE_MODULES])
def test_every_probe_supports_help(
    name: str,
    entry: ProbeMain,
    _hint: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit) as exc_info:
        entry(["--help"])
    assert exc_info.value.code == 0
    out = capsys.readouterr().out
    assert "usage:" in out.lower(), f"--help missing usage output for {name}"


@pytest.mark.parametrize(("name", "entry", "expected_hint"), PROBE_MODULES, ids=[name for name, _, _ in PROBE_MODULES])
def test_every_probe_refuses_without_required_key_or_token(
    name: str,
    entry: ProbeMain,
    expected_hint: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    rc = entry([])
    captured = capsys.readouterr()
    assert rc != 0, f"{name} unexpectedly succeeded without credentials/token"
    assert expected_hint in (captured.out + captured.err)


def test_judge_probe_refuses_when_judge_model_is_null(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    fake = FakeGenAIClient([])
    rc = judge_json.main([], client=fake)
    captured = capsys.readouterr()
    assert rc == 2
    assert "judge_model" in captured.err
    assert fake.models.calls == []


def test_no_model_names_in_scripts_or_src() -> None:
    for root_name in ("scripts", "src"):
        root = PROJECT_ROOT / root_name
        for py_file in sorted(root.rglob("*.py")):
            text = py_file.read_text(encoding="utf-8")
            match = _MODEL_NAME_RE.search(text)
            assert match is None, f"Model name {match.group(0)!r} found in {py_file}"


def test_function_calling_probe_pass_and_fail(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    expected_model = load_limits().llm.default_model

    fake_pass = FakeGenAIClient(
        [
            _function_call_response(
                call_id="fc-1",
                name="get_city_timezone",
                args={"city": "Bengaluru"},
                thought_signature=b"opaque-sig",
            ),
            _text_response("Bengaluru is in Asia/Kolkata."),
        ]
    )
    rc_pass = function_calling.main([], client=fake_pass)
    out_pass = capsys.readouterr().out.strip().splitlines()
    assert rc_pass == 0
    assert len(out_pass) == 2
    assert out_pass[0].startswith("PASS: function_calling")
    assert expected_model in out_pass[0]
    assert out_pass[1].startswith(f"| {function_calling.TABLE_PROBE} | PASS ({expected_model}) |")
    assert len(fake_pass.models.calls) == 2
    for call in fake_pass.models.calls:
        assert call.model == expected_model
        assert isinstance(call.config, types.GenerateContentConfig)
        assert call.config.temperature is None
        assert call.config.top_p is None
        assert call.config.top_k is None
        assert call.config.automatic_function_calling is not None
        assert call.config.automatic_function_calling.disable is True

    turn2_contents = fake_pass.models.calls[1].contents
    assert isinstance(turn2_contents, list)
    model_msg = turn2_contents[1]
    assert isinstance(model_msg, types.Content)
    assert model_msg.parts is not None
    assert model_msg.parts[0].thought_signature == b"opaque-sig"
    user_fn_resp = turn2_contents[2]
    assert isinstance(user_fn_resp, types.Content)
    assert user_fn_resp.parts is not None
    assert user_fn_resp.parts[0].function_response is not None
    assert user_fn_resp.parts[0].function_response.id == "fc-1"
    assert user_fn_resp.parts[0].function_response.name == "get_city_timezone"

    fake_fail = FakeGenAIClient([_text_response("Asia/Kolkata without calling a tool")])
    rc_fail = function_calling.main([], client=fake_fail)
    out_fail = capsys.readouterr().out.strip().splitlines()
    assert rc_fail == 1
    assert out_fail[0].startswith("FAIL: function_calling")
    assert out_fail[1].startswith(f"| {function_calling.TABLE_PROBE} | FAIL")
    assert len(fake_fail.models.calls) == 1


def test_json_schema_probe_pass_and_fail(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    expected_model = load_limits().llm.default_model

    valid_json = json.dumps(
        {
            "role_family": "backend",
            "seniority": "entry",
            "skills": ["Python", "SQL"],
            "remote": False,
        }
    )
    fake_pass = FakeGenAIClient([_text_response(valid_json)])
    rc_pass = json_schema.main([], client=fake_pass)
    out_pass = capsys.readouterr().out.strip().splitlines()
    assert rc_pass == 0
    assert out_pass[0].startswith("PASS: response_json_schema")
    assert out_pass[1].startswith(f"| {json_schema.TABLE_PROBE} | PASS ({expected_model}) |")
    assert len(fake_pass.models.calls) == 1
    cfg = fake_pass.models.calls[0].config
    assert isinstance(cfg, types.GenerateContentConfig)
    assert cfg.response_mime_type == "application/json"
    assert cfg.response_json_schema is not None
    assert cfg.temperature is None

    fake_fail = FakeGenAIClient([_text_response('{"role_family": "backend"}')])
    rc_fail = json_schema.main([], client=fake_fail)
    out_fail = capsys.readouterr().out.strip().splitlines()
    assert rc_fail == 1
    assert out_fail[0].startswith("FAIL: response_json_schema")
    assert out_fail[1].startswith(f"| {json_schema.TABLE_PROBE} | FAIL")


def test_tools_and_schema_probe_pass_and_fail(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    expected_model = load_limits().llm.default_model

    fake_pass = FakeGenAIClient(
        [
            _function_call_response(call_id="c1", name="get_city_timezone", args={"city": "Bengaluru"}),
            _text_response(json.dumps({"city": "Bengaluru", "timezone": "Asia/Kolkata"})),
        ]
    )
    rc_pass = tools_and_schema.main([], client=fake_pass)
    out_pass = capsys.readouterr().out.strip().splitlines()
    assert rc_pass == 0
    assert out_pass[0].startswith("PASS: tools_and_schema")
    assert "tool_called=true" in out_pass[0]
    assert out_pass[1].startswith(f"| {tools_and_schema.TABLE_PROBE} | PASS ({expected_model}) |")
    assert len(fake_pass.models.calls) == 2

    api_err = errors.APIError(
        400,
        {"error": {"code": 400, "status": "INVALID_ARGUMENT", "message": "Unsupported combination"}},
    )
    fake_fail = FakeGenAIClient([api_err])
    rc_fail = tools_and_schema.main([], client=fake_fail)
    out_fail = capsys.readouterr().out.strip().splitlines()
    assert rc_fail == 1
    assert out_fail[0].startswith("FAIL: tools_and_schema")
    assert "APIError:400" in out_fail[0]
    assert out_fail[1].startswith(f"| {tools_and_schema.TABLE_PROBE} | FAIL")
    assert len(fake_fail.models.calls) == 1


def test_judge_json_probe_pass_and_fail(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    limits_path = _write_limits_with_judge(tmp_path, judge_name="synthetic-judge-model")

    valid_payload = json.dumps({"relevant": True, "score": 3, "reason": "Matches Python backend intern role."})
    fake_pass = FakeGenAIClient([_text_response(valid_payload) for _ in range(20)])
    rc_pass = judge_json.main(["--limits-path", str(limits_path)], client=fake_pass)
    out_pass = capsys.readouterr().out.strip().splitlines()
    assert rc_pass == 0
    assert out_pass[0].startswith("PASS: judge_json")
    assert "valid=20/20" in out_pass[0]
    assert out_pass[1].startswith(f"| {judge_json.TABLE_PROBE} | PASS (synthetic-judge-model, 20/20) |")
    assert len(fake_pass.models.calls) == 20
    assert all(call.model == "synthetic-judge-model" for call in fake_pass.models.calls)

    mixed_responses: list[types.GenerateContentResponse | ResponseFactory | Exception] = [
        _text_response(valid_payload) for _ in range(19)
    ]
    mixed_responses.insert(6, _text_response("not valid json"))
    fake_fail = FakeGenAIClient(mixed_responses)
    rc_fail = judge_json.main(["--limits-path", str(limits_path)], client=fake_fail)
    out_fail = capsys.readouterr().out.strip().splitlines()
    assert rc_fail == 1
    assert out_fail[0].startswith("FAIL: judge_json")
    assert "valid=19/20" in out_fail[0]
    assert out_fail[1].startswith(f"| {judge_json.TABLE_PROBE} | FAIL (synthetic-judge-model, 19/20) |")


def test_ashby_id_probe_pass_fail_and_no_posting_text_printed(capsys: pytest.CaptureFixture[str]) -> None:
    # SYNTHETIC fixture data only.
    secret_snippets = [
        "SYNTHETIC_ASHBY_TITLE_991",
        "SYNTHETIC_ASHBY_DESCRIPTION_SECRET_442",
        "Examplecorp Internal Hiring Team",
        "https://jobs.examplecorp.invalid/ashby/role-1",
    ]
    payload_pass = {
        "jobs": [
            {
                "id": "ashby-job-1",
                "title": secret_snippets[0],
                "descriptionPlain": secret_snippets[1],
                "department": secret_snippets[2],
                "jobUrl": secret_snippets[3],
                "isListed": True,
                "workplaceType": "Hybrid",
            },
            {
                "id": "ashby-job-2",
                "title": "SYNTHETIC_SECOND_ROLE",
                "descriptionPlain": "More synthetic description text",
                "isListed": True,
            },
        ]
    }
    url = "https://api.ashbyhq.com/posting-api/job-board/examplecorp?includeCompensation=true"

    with respx.mock(assert_all_called=True) as mock:
        route = mock.get(url).mock(return_value=httpx.Response(200, json=payload_pass))
        rc_pass = ashby_id.main(["examplecorp"])

    captured_pass = capsys.readouterr()
    lines_pass = captured_pass.out.strip().splitlines()
    assert rc_pass == 0
    assert route.called
    sent_ua = route.calls[0].request.headers.get("user-agent", "")
    assert load_limits().ingest.user_agent_contact in sent_ua
    assert lines_pass[0].startswith("PASS: ashby_id (jobs=2, present=2, non_empty=2,")
    assert "fields=[" in lines_pass[0]
    assert lines_pass[1].startswith(f"| {ashby_id.TABLE_PROBE} | YES (2/2 jobs) |")
    for snippet in secret_snippets:
        assert snippet not in captured_pass.out
        assert snippet not in captured_pass.err

    payload_fail = {
        "jobs": [
            {
                "title": "SYNTHETIC_NO_ID_ROLE",
                "descriptionPlain": "SYNTHETIC_NO_ID_BODY_TEXT",
                "jobUrl": "https://jobs.examplecorp.invalid/no-id",
            }
        ]
    }
    with respx.mock(assert_all_called=True) as mock:
        mock.get(url).mock(return_value=httpx.Response(200, json=payload_fail))
        rc_fail = ashby_id.main(["examplecorp"])

    captured_fail = capsys.readouterr()
    lines_fail = captured_fail.out.strip().splitlines()
    assert rc_fail == 1
    assert lines_fail[0].startswith("FAIL: ashby_id (jobs=1, present=0, non_empty=0,")
    assert lines_fail[1].startswith(f"| {ashby_id.TABLE_PROBE} | NO (0/1 jobs) |")
    assert "SYNTHETIC_NO_ID_ROLE" not in captured_fail.out
    assert "SYNTHETIC_NO_ID_BODY_TEXT" not in captured_fail.out

    # Also verify HTTP errors never echo response body text.
    with respx.mock(assert_all_called=True) as mock:
        mock.get(url).mock(return_value=httpx.Response(502, text="SYNTHETIC_ERROR_BODY_LEAK"))
        rc_http_err = ashby_id.main(["examplecorp"])

    captured_err = capsys.readouterr()
    assert rc_http_err == 1
    assert "HTTP 502" in captured_err.out
    assert "SYNTHETIC_ERROR_BODY_LEAK" not in captured_err.out
    assert "SYNTHETIC_ERROR_BODY_LEAK" not in captured_err.err


def test_greenhouse_probe_pass_fail_and_no_posting_text_printed(capsys: pytest.CaptureFixture[str]) -> None:
    # SYNTHETIC fixture data only.
    secret_snippets = [
        "SYNTHETIC_GH_TITLE_773",
        "<p>SYNTHETIC_GH_HTML_CONTENT_881</p>",
        "Bengaluru, India",
        "https://boards.examplecorp.invalid/jobs/101",
    ]
    payload_pass = {
        "jobs": [
            {
                "id": 101,
                "title": secret_snippets[0],
                "content": secret_snippets[1],
                "location": {"name": secret_snippets[2]},
                "absolute_url": secret_snippets[3],
                "updated_at": "2026-12-15T10:00:00Z",
                "first_published": "2026-12-01T08:00:00Z",
            }
        ]
    }
    url = "https://boards-api.greenhouse.io/v1/boards/acmelabs/jobs?content=true"

    with respx.mock(assert_all_called=True) as mock:
        mock.get(url).mock(return_value=httpx.Response(200, json=payload_pass))
        rc_pass = greenhouse_first_published.main(["acmelabs"])

    captured_pass = capsys.readouterr()
    lines_pass = captured_pass.out.strip().splitlines()
    assert rc_pass == 0
    assert lines_pass[0].startswith("PASS: greenhouse_first_published (jobs=1, present=1, non_empty=1,")
    assert lines_pass[1].startswith(f"| {greenhouse_first_published.TABLE_PROBE} | YES (1/1 jobs) |")
    for snippet in secret_snippets:
        assert snippet not in captured_pass.out
        assert snippet not in captured_pass.err

    payload_fail = {
        "jobs": [
            {
                "id": 202,
                "title": "SYNTHETIC_GH_MISSING_FP",
                "content": "<p>SYNTHETIC_GH_MISSING_FP_CONTENT</p>",
                "updated_at": "2026-12-15T10:00:00Z",
            }
        ]
    }
    with respx.mock(assert_all_called=True) as mock:
        mock.get(url).mock(return_value=httpx.Response(200, json=payload_fail))
        rc_fail = greenhouse_first_published.main(["acmelabs"])

    captured_fail = capsys.readouterr()
    lines_fail = captured_fail.out.strip().splitlines()
    assert rc_fail == 1
    assert lines_fail[0].startswith("FAIL: greenhouse_first_published (jobs=1, present=0, non_empty=0,")
    assert lines_fail[1].startswith(f"| {greenhouse_first_published.TABLE_PROBE} | NO (0/1 jobs) |")
    assert "SYNTHETIC_GH_MISSING_FP" not in captured_fail.out
    assert "SYNTHETIC_GH_MISSING_FP_CONTENT" not in captured_fail.out
