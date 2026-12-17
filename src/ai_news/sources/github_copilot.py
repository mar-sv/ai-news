"""GitHub Copilot via the GitHub changelog's Copilot-label RSS feed (WordPress: footer stripped by the reader)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from ai_news.sources._rss import RssSource

if TYPE_CHECKING:
    from ai_news.config import Config

NAME = "GitHub Copilot changelog"
URL = "https://github.blog/changelog/label/copilot/feed/"


def create(settings: dict[str, Any], config: Config) -> RssSource:
    return RssSource(NAME, URL, window_hours=config.window_hours)
