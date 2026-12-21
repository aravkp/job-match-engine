"""In-process HTTP request counts by status class, for the error rate on /metrics and /status."""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from datetime import datetime

from jobmatch.queue.jobs import utc_now

STATUS_CLASSES: tuple[str, ...] = ("2xx", "3xx", "4xx", "5xx")


@dataclass
class RequestStats:
    """Counts since the process started. Per process: each API worker reports its own."""

    started_at: datetime = field(default_factory=utc_now)
    _counts: dict[str, int] = field(default_factory=lambda: dict.fromkeys(STATUS_CLASSES, 0))
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def record(self, status_code: int) -> None:
        key = f"{status_code // 100}xx"
        if key not in self._counts:
            return
        with self._lock:
            self._counts[key] += 1

    def snapshot(self) -> dict[str, int]:
        with self._lock:
            return dict(self._counts)

    @staticmethod
    def error_ratio(counts: dict[str, int]) -> float:
        total = sum(counts.values())
        return counts.get("5xx", 0) / total if total else 0.0
