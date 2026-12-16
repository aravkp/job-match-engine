"""Offline HTTP replay transport for `jobmatch ingest --fixtures DIR`."""

from __future__ import annotations

import json
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit

import httpx

from jobmatch.config import IngestConfig, load_boards, load_limits
from jobmatch.ingest.adapters.base import BoardConfig
from jobmatch.ingest.http import PoliteHttpClient


def _safe_child(root: Path, rel: Path) -> Path | None:
    resolved_root = root.resolve()
    candidate = (resolved_root / rel).resolve()
    if not candidate.is_relative_to(resolved_root):
        return None
    return candidate


def _parse_request_target(request: httpx.Request) -> tuple[str, str, int, int] | None:
    parts = urlsplit(str(request.url))
    host = parts.netloc.strip().lower()
    path = parts.path.rstrip("/")
    qs = parse_qs(parts.query)

    if host == "boards-api.greenhouse.io":
        segments = [unquote(seg) for seg in path.lstrip("/").split("/")]
        if len(segments) == 4 and segments[0] == "v1" and segments[1] == "boards" and segments[3] == "jobs":
            return "greenhouse", segments[2], 0, 0
    elif host == "api.ashbyhq.com":
        segments = [unquote(seg) for seg in path.lstrip("/").split("/")]
        if len(segments) == 3 and segments[0] == "posting-api" and segments[1] == "job-board":
            return "ashby", segments[2], 0, 0
    elif host in {"api.lever.co", "api.eu.lever.co"}:
        segments = [unquote(seg) for seg in path.lstrip("/").split("/")]
        if len(segments) == 3 and segments[0] == "v0" and segments[1] == "postings":
            skip = int(qs["skip"][0]) if "skip" in qs and qs["skip"][0].isdigit() else 0
            limit = int(qs["limit"][0]) if "limit" in qs and qs["limit"][0].isdigit() else 100
            return "lever", segments[2], skip, limit

    return None


def _response_from_http_spec(spec_path: Path) -> httpx.Response:
    raw: object = json.loads(spec_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Expected JSON object in fixture HTTP spec: {spec_path}")
    raw_status = raw.get("status_code", 200)
    if isinstance(raw_status, bool) or not isinstance(raw_status, int):
        raise ValueError(f"Invalid status_code in fixture HTTP spec: {spec_path}")
    raw_headers = raw.get("headers")
    headers: dict[str, str] = {}
    if isinstance(raw_headers, dict):
        headers = {str(k): str(v) for k, v in raw_headers.items()}
    if "json" in raw:
        return httpx.Response(raw_status, json=raw["json"], headers=headers)
    if "text" in raw:
        return httpx.Response(raw_status, text=str(raw["text"]), headers=headers)
    return httpx.Response(raw_status, json={}, headers=headers)


def _response_from_json_file(json_path: Path) -> httpx.Response:
    raw_text = json_path.read_text(encoding="utf-8")
    payload: object = json.loads(raw_text)
    if isinstance(payload, dict) and "_fixture_status" in payload:
        status_obj = payload["_fixture_status"]
        if isinstance(status_obj, int) and not isinstance(status_obj, bool):
            return httpx.Response(status_obj, json=payload)
    return httpx.Response(200, content=raw_text.encode("utf-8"), headers={"content-type": "application/json"})


def _find_first_existing(fixtures_dir: Path, candidates: list[Path]) -> Path | None:
    for rel in candidates:
        resolved = _safe_child(fixtures_dir, rel)
        if resolved is not None and resolved.is_file():
            return resolved
    return None


def _handle_fixture_request(fixtures_dir: Path, request: httpx.Request) -> httpx.Response:
    target = _parse_request_target(request)
    if target is None:
        return httpx.Response(404, json={"error": f"No fixture route for {request.url}"})

    kind, token, skip, limit = target

    http_spec = _find_first_existing(
        fixtures_dir,
        [Path(kind) / f"{token}.http.json", Path(f"{kind}_{token}.http.json")],
    )
    if http_spec is not None:
        return _response_from_http_spec(http_spec)

    if kind == "lever":
        page = (skip // limit) + 1 if limit > 0 else 1
        lever_candidates = [
            Path(kind) / f"{token}_skip{skip}.json",
            Path(f"{kind}_{token}_skip{skip}.json"),
            Path(kind) / f"{token}_page{page}.json",
            Path(f"{kind}_{token}_page{page}.json"),
        ]
        if skip == 0:
            lever_candidates.extend(
                [
                    Path(kind) / f"{token}.json",
                    Path(f"{kind}_{token}.json"),
                ]
            )
        json_path = _find_first_existing(fixtures_dir, lever_candidates)
        if json_path is not None:
            return _response_from_json_file(json_path)
        if skip > 0:
            base_exists = _find_first_existing(
                fixtures_dir,
                [Path(kind) / f"{token}.json", Path(f"{kind}_{token}.json")],
            )
            if base_exists is not None:
                return httpx.Response(200, json=[])
        return httpx.Response(404, json={"error": f"Fixture not found for {kind}:{token}"})

    json_path = _find_first_existing(
        fixtures_dir,
        [Path(kind) / f"{token}.json", Path(f"{kind}_{token}.json")],
    )
    if json_path is not None:
        return _response_from_json_file(json_path)
    return httpx.Response(404, json={"error": f"Fixture not found for {kind}:{token}"})


def resolve_boards_for_ingest(
    *,
    boards_path: Path | None = None,
    fixtures_dir: Path | None = None,
) -> list[BoardConfig]:
    """Load boards from `--boards`, `<fixtures_dir>/boards.yaml`, or default `config/boards.yaml`."""
    if boards_path is not None:
        return load_boards(boards_path)
    if fixtures_dir is not None:
        fixture_boards = fixtures_dir / "boards.yaml"
        if fixture_boards.is_file():
            return load_boards(fixture_boards)
    return load_boards()


@contextmanager
def open_fixture_http_client(
    fixtures_dir: Path,
    *,
    ingest_config: IngestConfig | None = None,
) -> Iterator[PoliteHttpClient]:
    """Yield a PoliteHttpClient backed by saved fixture files instead of live HTTP."""
    resolved_dir = fixtures_dir.resolve()
    if not resolved_dir.is_dir():
        raise FileNotFoundError(f"Fixtures directory not found: {fixtures_dir}")

    base_config = load_limits().ingest if ingest_config is None else ingest_config
    fast_config = base_config.model_copy(update={"seconds_between_requests": 0.0})
    transport = httpx.MockTransport(lambda req: _handle_fixture_request(resolved_dir, req))
    with (
        httpx.Client(transport=transport, follow_redirects=True) as raw_client,
        PoliteHttpClient(fast_config, client=raw_client, sleep=lambda _: None) as polite_client,
    ):
        yield polite_client
