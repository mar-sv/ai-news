"""Hacker News via the Algolia ``search_by_date`` API."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any

import httpx

from ai_news.keywords import KeywordFilter
from ai_news.models import Item
from ai_news.sources._text import plain_text

if TYPE_CHECKING:
    from ai_news.config import Config

NAME = "Hacker News"
API = "https://hn.algolia.com/api/v1/search_by_date"
ITEM_URL = "https://news.ycombinator.com/item?id={}"


class HackerNews:
    name = NAME

    def __init__(
        self,
        keywords: list[str],
        min_points: int = 50,
        window_hours: float = 36,
        timeout: float = 30,
    ) -> None:
        self.filter = KeywordFilter(keywords)
        self.min_points = min_points
        self.window_hours = window_hours
        self.timeout = timeout

    def fetch(self, now: datetime) -> Any:
        since = int((now - timedelta(hours=self.window_hours)).timestamp())
        params: dict[str, str | int] = {
            "tags": "story",
            "numericFilters": f"created_at_i>{since},points>={self.min_points}",
            "hitsPerPage": 1000,
        }
        response = httpx.get(API, params=params, timeout=self.timeout)
        response.raise_for_status()
        return response.json()

    def parse(self, raw: Any) -> list[Item]:
        hits = raw.get("hits") if isinstance(raw, dict) else None
        if not isinstance(hits, list):
            raise ValueError("Algolia reply has no 'hits' list; has the API changed?")
        items = []
        for hit in hits:
            title = hit.get("title")
            points = hit.get("points") or 0
            if not title or points < self.min_points:
                continue
            if not self.filter.matches(title):
                continue
            discussion = ITEM_URL.format(hit["objectID"])
            items.append(
                Item(
                    source=NAME,
                    title=title,
                    url=hit.get("url") or discussion,
                    published=datetime.fromtimestamp(hit["created_at_i"], UTC),
                    summary=plain_text(hit.get("story_text")),
                    engagement=points,
                    discussion_url=discussion,
                )
            )
        return items


def create(settings: dict[str, Any], config: Config) -> HackerNews:
    return HackerNews(
        keywords=config.ai_keywords,
        min_points=int(settings.get("min_points", 50)),
        window_hours=config.window_hours,
    )
