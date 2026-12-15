"""Shared RSS 2.0 Source: one feed URL, Items from ``<item>`` title, link, pubDate, description.

Not a Source module itself (no ``NAME``/``create``); ``openai``, ``deepmind`` and ``meta``
each wrap it with their own feed URL.
"""

from __future__ import annotations

import html
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from email.utils import parsedate_to_datetime

import httpx

from ai_news.models import Item

USER_AGENT = "ai-news-digest/0.1 (+personal RSS reader)"
_TAG = re.compile(r"<[^>]+>")
_SPACE = re.compile(r"\s+")
# WordPress appends "The post <title> appeared first on <site>." to every description.
_WORDPRESS_FOOTER = re.compile(r"<p>\s*The post .*? appeared first on .*?</p>", re.DOTALL)


@dataclass(frozen=True)
class Feed:
    """A fetched feed: the raw XML plus the cutoff, so ``parse`` can drop old entries early."""

    xml: bytes
    since: datetime


class RssSource:
    def __init__(self, name: str, url: str, window_hours: float = 36, timeout: float = 30) -> None:
        self.name = name
        self.url = url
        self.window_hours = window_hours
        self.timeout = timeout

    def fetch(self, now: datetime) -> Feed:
        response = httpx.get(self.url, headers={"User-Agent": USER_AGENT}, timeout=self.timeout, follow_redirects=True)
        response.raise_for_status()
        return Feed(xml=response.content, since=now - timedelta(hours=self.window_hours))

    def parse(self, raw: Feed) -> list[Item]:
        items = []
        for entry in ET.fromstring(raw.xml).iter("item"):
            published = _date(entry.findtext("pubDate"))
            # Big feeds (OpenAI's has ~1,400 entries) are cut to the window before building Items.
            if published is None or published < raw.since:
                continue
            title = _text(entry.findtext("title"))
            link = (entry.findtext("link") or "").strip()
            if not title or not link:
                continue
            items.append(
                Item(
                    source=self.name,
                    title=title,
                    url=link,
                    published=published,
                    summary=_text(_WORDPRESS_FOOTER.sub("", entry.findtext("description") or "")),
                )
            )
        return items


def _date(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        parsed = parsedate_to_datetime(value.strip())
    except (TypeError, ValueError):
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)


def _text(markup: str | None) -> str | None:
    if not markup:
        return None
    return _SPACE.sub(" ", html.unescape(_TAG.sub(" ", markup))).strip() or None
