"""GitHub trending: AI repositories from the daily trending page, scraped from its HTML."""

from __future__ import annotations

import html
import logging
import re
from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING, Any

import httpx

from ai_news.keywords import KeywordFilter
from ai_news.models import Item

if TYPE_CHECKING:
    from ai_news.config import Config

log = logging.getLogger(__name__)

NAME = "GitHub trending"
PAGE = "https://github.com/trending"
REPO_URL = "https://github.com/{}"

_ROW = re.compile(r'<article\b[^>]*\bclass="[^"]*\bBox-row\b[^"]*"[^>]*>(.*?)</article>', re.DOTALL)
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
        repos = [r for r in map(_repo, _ROW.findall(raw.html)) if r is not None]
        # Checked before the keyword filter: no AI repo today is fine, no parseable repo is markup drift.
        if not repos:
            raise ValueError("no repositories found on the trending page; has its markup changed?")
        if all(r.summary is None for r in repos):
            log.warning("GitHub trending: no repository has a description; has the markup changed?")
        if all(r.stars_today is None for r in repos):
            log.warning("GitHub trending: no repository has a stars today count; has the markup changed?")
        return [
            Item(
                source=NAME,
                title=r.name,
                url=REPO_URL.format(r.name),
                published=raw.fetched_at,
                summary=r.summary,
                engagement=r.stars_today,
            )
            for r in repos
            if self.filter.matches(r.name, r.summary)
        ]


@dataclass(frozen=True)
class _Repo:
    name: str  # owner/name
    summary: str | None
    stars_today: int | None


def _repo(row: str) -> _Repo | None:
    repo = _REPO.search(row)
    if not repo:
        return None
    description = _DESCRIPTION.search(row)
    stars = _STARS_TODAY.search(row)
    return _Repo(
        name=repo.group(1),
        summary=_text(description.group(1)) if description else None,
        stars_today=int(stars.group(1).replace(",", "")) if stars else None,
    )


def _text(markup: str) -> str | None:
    return " ".join(html.unescape(_TAG.sub(" ", markup)).split()) or None


def create(settings: dict[str, Any], config: Config) -> GitHubTrending:
    return GitHubTrending(keywords=config.ai_keywords)
