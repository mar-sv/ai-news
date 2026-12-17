"""Shared Atom Source: one feed URL, Items from ``<entry>`` title, alternate link, date, summary.

Not a Source module itself (no ``NAME``/``create``): ``simon_willison`` wraps ``AtomSource`` with
its feed URL, and ``claude_code`` builds its own Items from ``entries`` (release-note bullets).
Kept apart from the RSS reader on purpose: neither guesses at the other's format, so a feed that
switches format fails loudly. Fetching (User-Agent, timeout, window) is the RSS reader's.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass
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
        """Items published since ``raw.since``, summary as plain text; raises as ``entries`` does."""
        return [
            Item(source=self.name, title=e.title, url=e.url, published=e.published, summary=plain_text(e.markup))
            for e in entries(raw, self.name)
        ]


@dataclass(frozen=True)
class Entry:
    """An Atom ``<entry>`` inside the window, its summary still markup."""

    title: str
    url: str
    published: datetime
    markup: str | None


def entries(raw: Feed, name: str) -> list[Entry]:
    """Entries published since ``raw.since`` that have a title and a link.

    Dated by ``published``, else ``updated``; ``markup`` from ``summary``, else ``content`` (as
    served: escaped HTML is decoded by the XML parser). A document that is not XML raises
    ``ParseError``; one with no Atom ``<entry>`` (e.g. the feed moved to RSS) or no readable date
    raises ``ValueError``, so a changed format shows up as a failed Source rather than a quiet one.
    """
    elements = list(ET.fromstring(raw.xml).iter(f"{_ATOM}entry"))
    if not elements:
        raise ValueError(f"{name}: feed has no <entry> elements")
    dated = [(e, _date(_text(e, "published")) or _date(_text(e, "updated"))) for e in elements]
    if all(published is None for _, published in dated):
        raise ValueError(f"{name}: no <entry> has a readable published or updated date")
    found = []
    for element, published in dated:
        if published is None or published < raw.since:
            continue
        title = unescaped(_text(element, "title"))
        link = _alternate_link(element)
        if title and link:
            found.append(Entry(title, link, published, _text(element, "summary") or _text(element, "content")))
    return found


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
