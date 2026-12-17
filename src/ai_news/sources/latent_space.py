"""Latent Space via its RSS feed (articles, AI News briefings and podcast episodes)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from ai_news.sources._rss import RssSource

if TYPE_CHECKING:
    from ai_news.config import Config

NAME = "Latent Space"
URL = "https://www.latent.space/feed"


def create(settings: dict[str, Any], config: Config) -> RssSource:
    return RssSource(NAME, URL, window_hours=config.window_hours)
