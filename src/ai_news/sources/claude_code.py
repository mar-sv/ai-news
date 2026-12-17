"""Claude Code releases via the GitHub release Atom feed: 1-3 releases a day.

Each release becomes "Claude Code <version>" with its release-note bullets joined by "; " as
the summary. Releases with fewer than 3 bullets (e.g. only "Bug fixes and reliability
improvements") are dropped. The feed has no ``published``, so releases are dated by ``updated``.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any

from ai_news.models import Item
from ai_news.sources._atom import AtomSource, entries
from ai_news.sources._rss import Feed
from ai_news.sources._text import plain_text

if TYPE_CHECKING:
    from ai_news.config import Config

NAME = "Claude Code releases"
URL = "https://github.com/anthropics/claude-code/releases.atom"
MIN_BULLETS = 3

# Release notes are one flat <ul> under "What's changed"; a nested list would be read loosely.
_BULLET = re.compile(r"<li\b[^>]*>(.*?)</li>", re.DOTALL | re.IGNORECASE)


class ClaudeCodeReleases(AtomSource):
    def parse(self, raw: Feed) -> list[Item]:
        """Releases since ``raw.since`` with at least ``MIN_BULLETS`` bullets.

        Raises as the Atom reader does, and also when releases are in the window but none has a
        list item (release notes moved out of a list), so that change fails loudly instead of
        dropping every release.
        """
        releases = [(release, _bullets(release.markup)) for release in entries(raw, self.name)]
        if releases and not any(bullets for _, bullets in releases):
            raise ValueError(f"{self.name}: no release in the window has release-note list items")
        items = []
        for release, bullets in releases:
            if len(bullets) < MIN_BULLETS:
                continue
            items.append(
                Item(
                    source=self.name,
                    title=f"Claude Code {release.title}",
                    url=release.url,
                    published=release.published,
                    summary="; ".join(bullets),
                )
            )
        return items


def _bullets(markup: str | None) -> list[str]:
    return [text for li in _BULLET.findall(markup or "") if (text := plain_text(li))]


def create(settings: dict[str, Any], config: Config) -> ClaudeCodeReleases:
    return ClaudeCodeReleases(NAME, URL, window_hours=config.window_hours)
