"""Google DeepMind via its blog RSS feed."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from ai_news.sources._rss import RssSource

if TYPE_CHECKING:
    from ai_news.config import Config

NAME = "DeepMind"
URL = "https://deepmind.google/blog/rss.xml"


def create(settings: dict[str, Any], config: Config) -> RssSource:
    return RssSource(NAME, URL, window_hours=config.window_hours)
