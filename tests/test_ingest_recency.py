"""Only recent, dated postings are loaded, and postings that grow old are expired."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest
from psycopg import Connection
from psycopg.rows import TupleRow
from psycopg_pool import ConnectionPool

from jobmatch.config import load_limits
from jobmatch.ingest import BoardConfig, PoliteHttpClient, create_default_registry
from jobmatch.ingest.expire import is_recent, posting_age_cutoff
from jobmatch.models.posting import RawPosting
from jobmatch.queue.schedule import trigger_ingest

pytestmark = pytest.mark.posting_age_limit

NOW = datetime(2026, 12, 24, 12, 0, tzinfo=UTC)
CONFIG = load_limits().ingest.model_copy(update={"seconds_between_requests": 0.0, "max_posting_age_days": 30})


class _DatedAdapter:
    kind = "dated"

    def __init__(self, dates: dict[str, datetime | None]) -> None:
        self.dates = dates

    def fetch_board(self, board: BoardConfig, client: PoliteHttpClient) -> list[RawPosting]:
        del client
        return [
            RawPosting(
                external_id=key,
                url=f"https://example.invalid/{key}",
                title=f"SYNTHETIC role {key}",
                company=board.name,
                description=f"SYNTHETIC posting {key}.",
                posted_at=posted_at,
            )
            for key, posted_at in self.dates.items()
        ]


def test_cutoff_is_inclusive_and_undated_is_not_recent() -> None:
    cutoff = posting_age_cutoff(CONFIG, now=NOW)
    assert cutoff == NOW - timedelta(days=30)
    assert is_recent(cutoff, cutoff)
    assert not is_recent(cutoff - timedelta(seconds=1), cutoff)
    assert not is_recent(None, cutoff)

    off = CONFIG.model_copy(update={"max_posting_age_days": None})
    assert posting_age_cutoff(off, now=NOW) is None
    assert is_recent(None, None)


def test_the_shipped_config_sets_an_age_limit() -> None:
    assert load_limits().ingest.max_posting_age_days is not None


def _run(pool: ConnectionPool[Connection[TupleRow]], dates: dict[str, datetime | None], now: datetime) -> None:
    registry = create_default_registry()
    registry.register(_DatedAdapter(dates))
    board = BoardConfig(kind="dated", slug="examplecorp", name="Examplecorp")
    with PoliteHttpClient(CONFIG) as client:
        result = trigger_ingest(
            pool, boards=[board], client=client, registry=registry, ingest_config=CONFIG, clock=lambda: now
        )
    assert result.status == "completed"
    assert result.reports[0].run.fetched == len(dates)
    assert result.reports[0].expiry is not None and not result.reports[0].expiry.expiry_skipped


def _statuses(pool: ConnectionPool[Connection[TupleRow]]) -> dict[str, str]:
    with pool.connection() as conn:
        rows = conn.execute(
            "SELECT p.external_id, p.status FROM postings p JOIN sources s ON s.id = p.source_id WHERE s.kind = 'dated'"
        ).fetchall()
    return {str(row[0]): str(row[1]) for row in rows}


def test_old_and_undated_postings_are_not_loaded_and_aging_ones_expire(
    db_pool: ConnectionPool[Connection[TupleRow]],
) -> None:
    dates: dict[str, datetime | None] = {
        "new": NOW - timedelta(days=1),
        "aging": NOW - timedelta(days=28),
        "old": NOW - timedelta(days=400),
        "old-2": NOW - timedelta(days=31),
        "undated": None,
    }
    _run(db_pool, dates, NOW)
    assert _statuses(db_pool) == {"new": "active", "aging": "active"}

    # Still listed by the board, but now 31 days old: it goes on the first run, not after two missing ones.
    _run(db_pool, dates, NOW + timedelta(days=3))
    assert _statuses(db_pool) == {"new": "active", "aging": "expired"}

    # The company posts the role again with a new date.
    dates["aging"] = NOW + timedelta(days=3)
    _run(db_pool, dates, NOW + timedelta(days=4))
    assert _statuses(db_pool) == {"new": "active", "aging": "active"}
