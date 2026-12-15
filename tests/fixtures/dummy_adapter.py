"""SYNTHETIC dummy adapter module used to test single-file + single-registry-entry extensibility."""

from __future__ import annotations

from jobmatch.ingest.adapters.base import BoardConfig
from jobmatch.ingest.http import PoliteHttpClient
from jobmatch.models.posting import RawPosting


class DummyAdapter:
    """Minimal SourceAdapter implementation backed by PoliteHttpClient."""

    kind: str = "dummy"

    def fetch_board(self, board: BoardConfig, client: PoliteHttpClient) -> list[RawPosting]:
        payload = client.get_json(f"https://dummy.example.invalid/boards/{board.board_token}")
        if not isinstance(payload, dict):
            return []
        items = payload.get("items")
        if not isinstance(items, list):
            return []
        postings: list[RawPosting] = []
        for item in items:
            if not isinstance(item, dict):
                continue
            postings.append(
                RawPosting(
                    external_id=str(item["id"]),
                    url=str(item["url"]),
                    title=str(item["title"]),
                    company=board.name,
                    description=str(item.get("description", "")),
                )
            )
        return postings
