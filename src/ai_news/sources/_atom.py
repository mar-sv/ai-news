"""Shared Atom Source: one feed URL, Items from ``<entry>`` title, alternate link, date, summary.

Not a Source module itself (no ``NAME``/``create``); ``simon_willison`` wraps it with its feed
URL. Kept apart from the RSS reader on purpose: neither guesses at the other's format, so a
feed that switches format fails loudly. Fetching (User-Agent, timeout, window) is the RSS
reader's.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from datetime import UTC, datetime

from ai_news.models import Item
from ai_news.sources._rss import Feed, fetch_feed
from ai_news.sources._text import plain_text, unescaped

_ATOM = "{http://www.w3.org/2005/Atom}"


class AtomSource:
    def __init__(self, name: str, url: str, window_hours: float = 36, timeout: float = 30) -> None:
        self.name = name
        self.url = url
        self.window_hours = window_hours
        self.timeout = timeout

    def fetch(self, now: datetime) -> Feed:
        return fetch_feed(self.url, now, window_hours=self.window_hours, timeout=self.timeout)

    def parse(self, raw: Feed) -> list[Item]:
        """Items published since ``raw.since``.

        Dated by ``published``, else ``updated``; summary from ``summary``, else ``content``, as
        plain text. A document that is not XML raises ``ParseError``; one with no Atom ``<entry>``
        (e.g. the feed moved to RSS) or no readable date raises ``ValueError``, so a changed format
        shows up as a failed Source rather than a quiet one.
        """
        entries = list(ET.fromstring(raw.xml).iter(f"{_ATOM}entry"))
        if not entries:
            raise ValueError(f"{self.name}: feed has no <entry> elements")
        dated = [(entry, _date(_text(entry, "published") or _text(entry, "updated"))) for entry in entries]
        if all(published is None for _, published in dated):
            raise ValueError(f"{self.name}: no <entry> has a readable published or updated date")
        items = []
        for entry, published in dated:
            if published is None or published < raw.since:
                continue
            title = unescaped(_text(entry, "title"))
            link = _alternate_link(entry)
            if not title or not link:
                continue
            items.append(
                Item(
                    source=self.name,
                    title=title,
                    url=link,
                    published=published,
                    summary=plain_text(_text(entry, "summary") or _text(entry, "content")),
                )
            )
        return items


def _text(entry: ET.Element, tag: str) -> str | None:
    value = (entry.findtext(f"{_ATOM}{tag}") or "").strip()
    return value or None


def _alternate_link(entry: ET.Element) -> str | None:
    for link in entry.findall(f"{_ATOM}link"):
        if link.get("rel", "alternate") == "alternate" and link.get("href"):
            return link.get("href", "").strip() or None
    return None


def _date(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)
