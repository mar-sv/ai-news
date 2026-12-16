from collections.abc import Iterator
from datetime import UTC, datetime, timedelta

import pytest

from ai_news.models import Item
from ai_news.store import Store

NOW = datetime(2026, 12, 15, 6, 0, tzinfo=UTC)


def make_item(
    source: str = "Hacker News",
    url: str = "https://example.com/a",
    hours_ago: float = 1,
    title: str | None = None,
    engagement: int | None = None,
    discussion_url: str | None = None,
    summary: str | None = None,
) -> Item:
    return Item(
        source=source,
        title=title or f"{source}: {url}",
        url=url,
        published=NOW - timedelta(hours=hours_ago),
        engagement=engagement,
        discussion_url=discussion_url,
        summary=summary,
    )


@pytest.fixture
def store(tmp_path) -> Iterator[Store]:
    s = Store(tmp_path / "state.db")
    yield s
    s.close()
