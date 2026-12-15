"""Meta via the about.fb.com AI-tag RSS feed (Meta Newsroom posts tagged AI)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from ai_news.sources._rss import RssSource

if TYPE_CHECKING:
    from ai_news.config import Config

NAME = "Meta"
URL = "https://about.fb.com/news/tag/ai/feed/"


def create(settings: dict[str, Any], config: Config) -> RssSource:
    return RssSource(NAME, URL, window_hours=config.window_hours)
