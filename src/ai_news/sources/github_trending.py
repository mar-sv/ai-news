"""GitHub trending: AI repositories from the daily trending page, scraped from its HTML."""

from __future__ import annotations

import html
import re
from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING, Any

import httpx

from ai_news.keywords import KeywordFilter
from ai_news.models import Item

if TYPE_CHECKING:
    from ai_news.config import Config

NAME = "GitHub trending"
PAGE = "https://github.com/trending"
REPO_URL = "https://github.com/{}"

_ROW = re.compile(r'<article class="Box-row">(.*?)</article>', re.DOTALL)
_REPO = re.compile(r'<h2[^>]*>\s*<a[^>]*?href="/([^"/]+/[^"/]+)"', re.DOTALL)
_DESCRIPTION = re.compile(r'<p class="col-9[^"]*">(.*?)</p>', re.DOTALL)
_STARS_TODAY = re.compile(r"([\d,]+)\s+stars today")
_TAG = re.compile(r"<[^>]+>")


@dataclass(frozen=True)
class TrendingPage:
    """The raw response: the page HTML plus when it was fetched (the Items' published time)."""

    html: str
    fetched_at: datetime


class GitHubTrending:
    name = NAME

    def __init__(self, keywords: list[str], timeout: float = 30) -> None:
        self.filter = KeywordFilter(keywords)
        self.timeout = timeout

    def fetch(self, now: datetime) -> TrendingPage:
        response = httpx.get(PAGE, params={"since": "daily"}, timeout=self.timeout, follow_redirects=True)
        response.raise_for_status()
        return TrendingPage(html=response.text, fetched_at=now)

    def parse(self, raw: TrendingPage) -> list[Item]:
        items = []
        for row in _ROW.findall(raw.html):
            repo = _REPO.search(row)
            if not repo:
                continue
            name = repo.group(1)
            description = _DESCRIPTION.search(row)
            summary = _text(description.group(1)) if description else None
            if not self.filter.matches(name, summary):
                continue
            stars = _STARS_TODAY.search(row)
            items.append(
                Item(
                    source=NAME,
                    title=name,
                    url=REPO_URL.format(name),
                    published=raw.fetched_at,
                    summary=summary,
                    engagement=int(stars.group(1).replace(",", "")) if stars else None,
                )
            )
        return items


def _text(markup: str) -> str | None:
    return " ".join(html.unescape(_TAG.sub(" ", markup)).split()) or None


def create(settings: dict[str, Any], config: Config) -> GitHubTrending:
    return GitHubTrending(keywords=config.ai_keywords)
