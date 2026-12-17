"""Shared RSS 2.0 Source: one feed URL, Items from ``<item>`` title, link, pubDate, description.

Not a Source module itself (no ``NAME``/``create``); ``openai``, ``deepmind``, ``meta``,
``latent_space``, ``cursor`` and ``github_copilot`` each wrap it with their own feed URL.
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from email.utils import parsedate_to_datetime

import httpx

from ai_news.models import Item
from ai_news.sources._text import plain_text, unescaped

USER_AGENT = "ai-news-digest/0.1 (+personal RSS reader)"
# WordPress appends "The post <title> appeared first on <site>." to every description.
_WORDPRESS_FOOTER = re.compile(r"<p>\s*The post .*? appeared first on .*?</p>", re.DOTALL)


@dataclass(frozen=True)
class Feed:
    """A fetched feed: the raw XML plus the cutoff, so ``parse`` can drop old entries early."""

    xml: bytes
    since: datetime


def fetch_feed(url: str, now: datetime, window_hours: float, timeout: float) -> Feed:
    """GET a feed (RSS or Atom) with the reader's User-Agent; the cutoff is ``now`` minus the window."""
    response = httpx.get(url, headers={"User-Agent": USER_AGENT}, timeout=timeout, follow_redirects=True)
    response.raise_for_status()
    return Feed(xml=response.content, since=now - timedelta(hours=window_hours))


class RssSource:
    def __init__(self, name: str, url: str, window_hours: float = 36, timeout: float = 30) -> None:
        self.name = name
        self.url = url
        self.window_hours = window_hours
        self.timeout = timeout

    def fetch(self, now: datetime) -> Feed:
        return fetch_feed(self.url, now, window_hours=self.window_hours, timeout=self.timeout)

    def parse(self, raw: Feed) -> list[Item]:
        """Items published since ``raw.since``.

        A document that is not XML raises ``ParseError``; one with no ``<item>`` (e.g. the feed
        moved to Atom) or no readable ``pubDate`` raises ``ValueError``, so a changed format shows
        up as a failed Source rather than a quiet one.
        """
        entries = list(ET.fromstring(raw.xml).iter("item"))
        if not entries:
            raise ValueError(f"{self.name}: feed has no <item> elements")
        dated = [(entry, _date(entry.findtext("pubDate"))) for entry in entries]
        if all(published is None for _, published in dated):
            raise ValueError(f"{self.name}: no <item> has a readable pubDate")
        items = []
        for entry, published in dated:
            # Big feeds (OpenAI's has ~1,400 entries) are cut to the window before building Items.
            if published is None or published < raw.since:
                continue
            title = unescaped(entry.findtext("title"))
            link = (entry.findtext("link") or "").strip()
            if not title or not link:
                continue
            items.append(
                Item(
                    source=self.name,
                    title=title,
                    url=link,
                    published=published,
                    summary=plain_text(_WORDPRESS_FOOTER.sub("", entry.findtext("description") or "")),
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
