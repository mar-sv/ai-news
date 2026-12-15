"""OpenAI via its news RSS feed (large: ~1,400 entries, cut to the window in ``parse``)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from ai_news.sources._rss import RssSource

if TYPE_CHECKING:
    from ai_news.config import Config

NAME = "OpenAI"
URL = "https://openai.com/news/rss.xml"


def create(settings: dict[str, Any], config: Config) -> RssSource:
    return RssSource(NAME, URL, window_hours=config.window_hours)
