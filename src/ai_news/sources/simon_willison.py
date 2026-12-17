"""Simon Willison via his "everything" Atom feed: posts, links, quotes and notes (~10 a day)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from ai_news.sources._atom import AtomSource

if TYPE_CHECKING:
    from ai_news.config import Config

NAME = "Simon Willison"
URL = "https://simonwillison.net/atom/everything/"


def create(settings: dict[str, Any], config: Config) -> AtomSource:
    return AtomSource(NAME, URL, window_hours=config.window_hours)
