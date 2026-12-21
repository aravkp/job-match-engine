"""FastAPI HTTP API package."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from jobmatch.api.main import app, create_app

__all__ = ["app", "create_app"]


def __getattr__(name: str) -> object:
    if name in {"app", "create_app"}:
        from jobmatch.api import main

        return getattr(main, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
