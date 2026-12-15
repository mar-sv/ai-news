"""Anthropic news and research posts, found by diffing the sitemap against known URLs.

Anthropic has no feed. Each run reads ``/news/<slug>`` and ``/research/<slug>`` URLs from
the sitemap, compares them with the known URLs in the store and fetches only new pages
for their title and publish date. ``lastmod`` is ignored: it changes on old posts too.

The first run (no known URLs) records every current post and emits nothing, so the first
Digest is not flooded with old posts. Known URLs are fetch state, so they are recorded on
every run, ``--dry-run`` included.
"""

from __future__ import annotations

import json
import logging
import re
import xml.etree.ElementTree as ET
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime, time
from html.parser import HTMLParser
from pathlib import Path
from typing import TYPE_CHECKING, Any

import httpx

from ai_news.models import Item
from ai_news.store import Store

if TYPE_CHECKING:
    from ai_news.config import Config

NAME = "Anthropic"
SITEMAP = "https://www.anthropic.com/sitemap.xml"
USER_AGENT = "Mozilla/5.0 (compatible; ai-news-digest)"
_POST = re.compile(r"^https://www\.anthropic\.com/(news|research)/[^/?#]+$")
_SITEMAP_NS = "{http://www.sitemaps.org/schemas/sitemap/0.9}"
_TITLE_SUFFIX = re.compile(r"\s*\\\s*Anthropic\s*$")

log = logging.getLogger(__name__)


@dataclass
class AnthropicPages:
    """What ``fetch`` hands to ``parse``: the HTML of each new post page, by URL."""

    pages: dict[str, str] = field(default_factory=dict)
    fetched_at: datetime = field(default_factory=lambda: datetime.now(UTC))


def post_urls(sitemap_xml: str) -> list[str]:
    """The news and research post URLs in a sitemap, in sitemap order."""
    root = ET.fromstring(sitemap_xml)
    if root.tag != f"{_SITEMAP_NS}urlset":
        raise ValueError(f"not a sitemap: <{root.tag}>")
    locs = (el.text.strip() for el in root.iter(f"{_SITEMAP_NS}loc") if el.text)
    urls = list(dict.fromkeys(u for u in locs if _POST.match(u)))
    if not urls:
        raise ValueError("sitemap lists no news or research posts")
    return urls


def _http_get(url: str) -> str:
    response = httpx.get(url, headers={"User-Agent": USER_AGENT}, timeout=30, follow_redirects=True)
    response.raise_for_status()
    return response.text


class AnthropicSource:
    name = NAME

    def __init__(
        self,
        database: Path,
        get: Callable[[str], str] = _http_get,
        max_new_pages: int = 50,
    ) -> None:
        self.database = database
        self.get = get
        self.max_new_pages = max_new_pages

    def fetch(self, now: datetime) -> AnthropicPages:
        urls = post_urls(self.get(SITEMAP))
        store = Store(self.database)
        try:
            known = store.known_anthropic_urls()
            new = [u for u in urls if u not in known]
            if not known:
                log.info("Anthropic: first run, recording %d posts without emitting them", len(new))
                store.add_known_anthropic_urls(new, now)
                return AnthropicPages(fetched_at=now)
            if len(new) > self.max_new_pages:
                log.warning(
                    "Anthropic: %d new URLs (more than %d), recording them without fetching",
                    len(new),
                    self.max_new_pages,
                )
                store.add_known_anthropic_urls(new, now)
                return AnthropicPages(fetched_at=now)

            pages: dict[str, str] = {}
            for url in new:
                try:
                    pages[url] = self.get(url)
                except Exception as e:
                    log.warning("Anthropic: could not fetch %s, will retry next run: %s", url, e)
            # Only pages we hold are recorded; parse turns every one of them into an Item.
            store.add_known_anthropic_urls(pages, now)
            return AnthropicPages(pages=pages, fetched_at=now)
        finally:
            store.close()

    def parse(self, raw: AnthropicPages) -> list[Item]:
        return [_item(url, html, raw.fetched_at) for url, html in raw.pages.items()]


def _item(url: str, html: str, fetched_at: datetime) -> Item:
    page = _PageMeta()
    page.feed(html)
    title = page.meta.get("og:title") or _TITLE_SUFFIX.sub("", page.title).strip() or _title_from_slug(url)
    return Item(
        source=NAME,
        title=title,
        url=url,
        published=_published(page, fetched_at),
        summary=page.meta.get("og:description") or page.meta.get("description") or None,
    )


def _published(page: _PageMeta, fetched_at: datetime) -> datetime:
    for value in (page.meta.get("article:published_time"), page.json_ld_date, page.time_datetime):
        if not value:
            continue
        try:
            parsed = datetime.fromisoformat(value)
        except ValueError:
            continue
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=UTC)
        if len(value) == 10 or parsed.astimezone(UTC).time() == time(0, 0):
            # Only a day is known: take its last second, but never later than now.
            day_end = datetime.combine(parsed.astimezone(UTC).date(), time(23, 59, 59), UTC)
            return min(day_end, fetched_at)
        return parsed
    return fetched_at


def _title_from_slug(url: str) -> str:
    return url.rstrip("/").rsplit("/", 1)[-1].replace("-", " ").capitalize()


class _PageMeta(HTMLParser):
    """Collects <meta> tags, <title>, the first <time datetime> and JSON-LD datePublished."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.meta: dict[str, str] = {}
        self.title = ""
        self.time_datetime: str | None = None
        self.json_ld_date: str | None = None
        self._in: str | None = None
        self._json_ld = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        a = {k.lower(): v or "" for k, v in attrs}
        if tag == "meta":
            key = a.get("property") or a.get("name")
            if key and key not in self.meta:
                self.meta[key] = a.get("content", "").strip()
        elif tag == "title" and not self.title:
            self._in = "title"
        elif tag == "time" and self.time_datetime is None and a.get("datetime"):
            self.time_datetime = a["datetime"]
        elif tag == "script" and a.get("type") == "application/ld+json":
            self._in = "json_ld"

    def handle_endtag(self, tag: str) -> None:
        if tag in ("title", "script"):
            self._in = None

    def handle_data(self, data: str) -> None:
        if self._in == "title":
            self.title += data
        elif self._in == "json_ld" and self.json_ld_date is None:
            self.json_ld_date = _date_published(data)


def _date_published(json_ld: str) -> str | None:
    try:
        doc: Any = json.loads(json_ld)
    except ValueError:
        return None
    for node in doc if isinstance(doc, list) else [doc]:
        if isinstance(node, dict) and isinstance(node.get("datePublished"), str):
            return str(node["datePublished"])
    return None


def create(settings: dict[str, Any], config: Config) -> AnthropicSource:
    return AnthropicSource(config.database, max_new_pages=int(settings.get("max_new_pages", 50)))
