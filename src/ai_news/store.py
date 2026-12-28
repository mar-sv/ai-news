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
class KnownAnthropicPost:
    """A known Anthropic post URL; ``title`` and ``published`` are None if never fetched."""

    url: str
    title: str | None = None
    published: datetime | None = None
    summary: str | None = None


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
        """Remember ``urls`` without their pages; such rows are never emitted as Items.

        A URL already known keeps its original ``first_seen``.
        """
        self.add_known_anthropic_posts([KnownAnthropicPost(url) for url in urls], first_seen)

    def add_known_anthropic_posts(self, posts: Iterable[KnownAnthropicPost], first_seen: datetime) -> None:
        """Remember fetched posts with their title and date; a known URL keeps its row."""
        self._create_known_anthropic_urls()
        rows = [
            (p.url, first_seen.isoformat(), p.title, p.published and p.published.isoformat(), p.summary) for p in posts
        ]
        with self.conn:
            self.conn.executemany(
                "INSERT OR IGNORE INTO known_anthropic_urls (url, first_seen, title, published, summary) "
                "VALUES (?, ?, ?, ?, ?)",
                rows,
            )

    def recent_anthropic_posts(self, since: datetime) -> list[KnownAnthropicPost]:
        """Fetched posts (with a title) first seen at or after ``since``, oldest first."""
        self._create_known_anthropic_urls()
        rows = self.conn.execute(
            "SELECT url, first_seen, title, published, summary FROM known_anthropic_urls "
            "WHERE title IS NOT NULL AND published IS NOT NULL"
        ).fetchall()
        recent = sorted(
            (datetime.fromisoformat(first_seen), url, title, published, summary)
            for url, first_seen, title, published, summary in rows
            if datetime.fromisoformat(first_seen) >= since
        )
        return [
            KnownAnthropicPost(url, title, datetime.fromisoformat(published), summary)
            for _, url, title, published, summary in recent
        ]

    def anthropic_first_failure(self, url: str, now: datetime) -> datetime:
        """Note a failed fetch of a new Anthropic post page; returns when it first failed."""
        self._create_anthropic_fetch_failures()
        with self.conn:
            self.conn.execute(
                "INSERT OR IGNORE INTO anthropic_fetch_first_failures (url, first_failed) VALUES (?, ?)",
                (url, now.isoformat()),
            )
        (first_failed,) = self.conn.execute(
            "SELECT first_failed FROM anthropic_fetch_first_failures WHERE url = ?", (url,)
        ).fetchone()
        return datetime.fromisoformat(first_failed)

    def anthropic_fetch_failures(self) -> dict[str, datetime]:
        """Each new Anthropic post URL still being retried, with when it first failed."""
        self._create_anthropic_fetch_failures()
        rows = self.conn.execute("SELECT url, first_failed FROM anthropic_fetch_first_failures").fetchall()
        return {url: datetime.fromisoformat(first_failed) for url, first_failed in rows}

    def clear_anthropic_fetch_failures(self, urls: Iterable[str]) -> None:
        self._create_anthropic_fetch_failures()
        with self.conn:
            self.conn.executemany("DELETE FROM anthropic_fetch_first_failures WHERE url = ?", [(u,) for u in urls])

    def _create_anthropic_fetch_failures(self) -> None:
        # Replaces the old per-attempt count table, whose rows can't be turned into dates.
        with self.conn:
            self.conn.execute("DROP TABLE IF EXISTS anthropic_fetch_failures")
            self.conn.execute(
                "CREATE TABLE IF NOT EXISTS anthropic_fetch_first_failures "
                "(url TEXT PRIMARY KEY, first_failed TEXT NOT NULL)"
            )

    def _create_known_anthropic_urls(self) -> None:
        self.conn.execute(
            "CREATE TABLE IF NOT EXISTS known_anthropic_urls ("
            "url TEXT PRIMARY KEY, first_seen TEXT NOT NULL, title TEXT, published TEXT, summary TEXT)"
        )
        # Databases from before posts were stored have only (url, first_seen).
        columns = {row[1] for row in self.conn.execute("PRAGMA table_info(known_anthropic_urls)")}
        for column in ("title", "published", "summary"):
            if column not in columns:
                self.conn.execute(f"ALTER TABLE known_anthropic_urls ADD COLUMN {column} TEXT")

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
        """Remember each Pick's Story as sent at ``sent_at``. Call only after a successful send.

        A Pick that combined several Stories adds each one with its own URLs and vector: a mean
        vector could fall below the threshold for the very versions it came from.
        """
        self._create_seen()
        rows = [
            (
                p.headline,
                json.dumps(s.canonical_urls),
                None if s.vector is None else np.asarray(s.vector, dtype="<f8").tobytes(),
                s.distinct_sources,
                sent_at.isoformat(),
            )
            for p in picks
            for s in p.stories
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
