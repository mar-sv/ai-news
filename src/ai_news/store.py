"""The single SQLite file holding all state.

Tables are added by the features that need them (Seen Stories, known Anthropic URLs).
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np

from ai_news.models import Pick


@dataclass(frozen=True)
class SeenStory:
    """A Story included in an earlier Digest, remembered so it isn't sent again."""

    id: int
    headline: str
    canonical_urls: list[str]
    vector: list[float] | None  # the Story's mean embedding; None if sent without an embedder
    distinct_sources: int
    sent_at: datetime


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

    # --- Seen Stories (novelty) ------------------------------------------------

    def seen_stories(self, since: datetime) -> list[SeenStory]:
        """Seen Stories sent at or after ``since``, oldest first."""
        self._create_seen()
        rows = self.conn.execute(
            "SELECT id, headline, canonical_urls, vector, distinct_sources, sent_at FROM seen ORDER BY sent_at, id"
        ).fetchall()
        seen = [
            SeenStory(
                id=row_id,
                headline=headline,
                canonical_urls=json.loads(urls),
                vector=None if blob is None else np.frombuffer(blob, dtype="<f8").tolist(),
                distinct_sources=distinct_sources,
                sent_at=datetime.fromisoformat(sent_at),
            )
            for row_id, headline, urls, blob, distinct_sources, sent_at in rows
        ]
        return [s for s in seen if s.sent_at >= since]

    def add_seen_stories(self, picks: Iterable[Pick], sent_at: datetime) -> None:
        """Remember each Pick's Story as sent at ``sent_at``. Call only after a successful send."""
        self._create_seen()
        rows = [
            (
                p.headline,
                json.dumps(p.story.canonical_urls),
                None if p.story.vector is None else np.asarray(p.story.vector, dtype="<f8").tobytes(),
                p.story.distinct_sources,
                sent_at.isoformat(),
            )
            for p in picks
        ]
        with self.conn:
            self.conn.executemany(
                "INSERT INTO seen (headline, canonical_urls, vector, distinct_sources, sent_at) VALUES (?, ?, ?, ?, ?)",
                rows,
            )

    def _create_seen(self) -> None:
        self.conn.execute(
            "CREATE TABLE IF NOT EXISTS seen ("
            "id INTEGER PRIMARY KEY AUTOINCREMENT, headline TEXT NOT NULL, canonical_urls TEXT NOT NULL, "
            "vector BLOB, distinct_sources INTEGER NOT NULL, sent_at TEXT NOT NULL)"
        )
