"""Server package: aiohttp app factory and CLI."""

from __future__ import annotations

from .app import create_app

__all__ = ["create_app"]
