"""Hugging Face Daily Papers via its JSON API (ADR-0002): community-curated papers with upvotes."""

from __future__ import annotations

import logging
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

import httpx

from ai_news.models import Item

if TYPE_CHECKING:
    from ai_news.config import Config

log = logging.getLogger(__name__)

NAME = "HF Daily Papers"
API = "https://huggingface.co/api/daily_papers"
ARXIV_URL = "https://arxiv.org/abs/{}"
PAPER_PAGE = "https://huggingface.co/papers/{}"


class HFDailyPapers:
    name = NAME

    def __init__(self, limit: int = 100, timeout: float = 30) -> None:
        self.limit = limit  # newest first; ~40-50 papers a day, so 100 covers the 36h window
        self.timeout = timeout

    def fetch(self, now: datetime) -> Any:
        response = httpx.get(API, params={"limit": self.limit}, timeout=self.timeout)
        response.raise_for_status()
        return response.json()

    def parse(self, raw: Any) -> list[Item]:
        # The API always returns the latest papers, so an empty or odd reply means it changed.
        if not isinstance(raw, list) or not raw:
            raise ValueError("expected a non-empty list of daily papers; has the API changed?")
        if not all(isinstance(e, dict) and isinstance(e.get("paper"), dict) for e in raw):
            raise ValueError("daily paper entries have no 'paper' object; has the API changed?")
        items = [i for i in map(_item, raw) if i is not None]
        if not items:
            raise ValueError("no daily paper has an id, title and date; has the API changed?")
        return items


def _item(entry: dict[str, Any]) -> Item | None:
    paper = entry["paper"]
    arxiv_id = paper.get("id")
    title = " ".join(str(paper.get("title") or entry.get("title") or "").split())
    # When the paper reached Daily Papers, not its arXiv date: papers often arrive days later.
    # The API truncates submittedOnDailyAt to the day (00:00 UTC), so this is a day, not a time.
    published = _date(paper.get("submittedOnDailyAt") or entry.get("publishedAt"))
    if not isinstance(arxiv_id, str) or not arxiv_id or not title or published is None:
        log.warning("HF Daily Papers: skipping an entry without id, title or a readable date: %r", arxiv_id)
        return None
    summary = " ".join(str(paper.get("summary") or entry.get("summary") or "").split()) or None
    upvotes = paper.get("upvotes")
    return Item(
        source=NAME,
        title=title,
        url=ARXIV_URL.format(arxiv_id),
        published=published,
        summary=summary,
        engagement=upvotes if isinstance(upvotes, int) else 0,
        is_paper=True,
        discussion_url=PAPER_PAGE.format(arxiv_id),
    )


def _date(value: Any) -> datetime | None:
    if not isinstance(value, str):
        return None
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        return None
    return parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=UTC)  # no zone given: assume UTC


def create(settings: dict[str, Any], config: Config) -> HFDailyPapers:
    return HFDailyPapers(limit=int(settings.get("limit", 100)))
