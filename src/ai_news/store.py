"""The single SQLite file holding all state.

Tables are added by the features that need them (Seen Stories, known Anthropic URLs).
"""

from __future__ import annotations

import sqlite3
from collections.abc import Iterable
from datetime import datetime
from pathlib import Path


class Store:
    def __init__(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(path)

    def close(self) -> None:
        self.conn.close()

    # --- Known Anthropic URLs (fetch state for the Anthropic Source) -------------

    def known_anthropic_urls(self) -> set[str]:
        return set(self.anthropic_first_seen())

    def anthropic_first_seen(self) -> dict[str, datetime]:
        """Each known Anthropic post URL with when it was first seen in the sitemap."""
        self._create_known_anthropic_urls()
        rows = self.conn.execute("SELECT url, first_seen FROM known_anthropic_urls").fetchall()
        return {url: datetime.fromisoformat(first_seen) for url, first_seen in rows}

    def add_known_anthropic_urls(self, urls: Iterable[str], first_seen: datetime) -> None:
        """Remember ``urls``; a URL already known keeps its original ``first_seen``."""
        self._create_known_anthropic_urls()
        with self.conn:
            self.conn.executemany(
                "INSERT OR IGNORE INTO known_anthropic_urls (url, first_seen) VALUES (?, ?)",
                [(url, first_seen.isoformat()) for url in urls],
            )

    def _create_known_anthropic_urls(self) -> None:
        self.conn.execute(
            "CREATE TABLE IF NOT EXISTS known_anthropic_urls (url TEXT PRIMARY KEY, first_seen TEXT NOT NULL)"
        )
