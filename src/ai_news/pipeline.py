"""The pipeline seam: ``build_digest(items, now, store, embedder, llm) -> Digest``.

Fetching and sending sit outside. Each step is its own function so later features
(embedding clusters, novelty, LLM picks, paper candidates) replace or add a step
rather than rewriting ``build_digest``.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta
from typing import Any

from ai_news.canonical import canonicalize
from ai_news.models import Digest, Footer, Item, Pick, Story
from ai_news.store import Store

DEFAULT_AUTHORITY: Mapping[str, float] = {
    "OpenAI": 3,
    "Anthropic": 3,
    "DeepMind": 3,
    "GitHub trending": 3,
    "Meta": 2,
    "HF Daily Papers": 1.5,
    "Hacker News": 1,
    "Reddit": 1,
}

NO_LLM_NOTE = "No LLM configured: Picks are the top Stories by score, without blurbs."


@dataclass(frozen=True)
class PipelineSettings:
    window_hours: float = 36
    authority: Mapping[str, float] = field(default_factory=lambda: dict(DEFAULT_AUTHORITY))
    default_authority: float = 1.0  # for a Source missing from ``authority``
    candidate_count: int = 30
    pick_count: int = 7

    def authority_of(self, source: str) -> float:
        return float(self.authority.get(source, self.default_authority))


def build_digest(
    items: list[Item],
    now: datetime,
    store: Store,
    embedder: Any = None,
    llm: Any = None,
    settings: PipelineSettings | None = None,
) -> Digest:
    """Turn fetched Items into a Digest.

    ``embedder`` and ``llm`` are not wired yet: Stories come from canonical-URL merging
    and Picks from the no-LLM fallback (top Candidates by score).
    """
    settings = settings or PipelineSettings()
    items = within_window(items, now, settings.window_hours)
    items = [replace(i, canonical_url=canonicalize(i.url)) for i in items]
    stories = merge_by_url(items, settings)
    stories = rank(stories, now, settings)
    candidates = stories[: settings.candidate_count]
    picks = fallback_picks(candidates, settings.pick_count)
    notes = [NO_LLM_NOTE]
    return Digest(
        date=now.date(),
        picks=picks,
        footer=Footer(
            item_count=len(items),
            story_count=len(stories),
            candidate_count=len(candidates),
            notes=notes,
        ),
        stories=stories,
        candidates=candidates,
    )


def within_window(items: list[Item], now: datetime, window_hours: float) -> list[Item]:
    cutoff = now - timedelta(hours=window_hours)
    return [i for i in items if i.published >= cutoff]


def merge_by_url(items: list[Item], settings: PipelineSettings) -> list[Story]:
    """One Story per canonical URL.

    Items are ordered by Authority (descending), then published time, so each Story's
    first Item, its seed, is the most authoritative and earliest one.
    """
    ordered = sorted(items, key=lambda i: (-settings.authority_of(i.source), i.published))
    groups: dict[str, list[Item]] = {}
    for item in ordered:
        groups.setdefault(item.canonical_url, []).append(item)
    return [Story(items=group) for group in groups.values()]


def rank(stories: list[Story], now: datetime, settings: PipelineSettings) -> list[Story]:
    """Score each Story and sort by score, highest first.

    score = (3 x Distinct Sources + max Authority) x 0.5^(age_hours / 24), with age
    taken from the newest Item.
    """
    for story in stories:
        newest = max(i.published for i in story.items)
        story.distinct_sources = len({i.source for i in story.items})
        story.authority = max(settings.authority_of(i.source) for i in story.items)
        story.age_hours = max((now - newest).total_seconds() / 3600, 0.0)
        story.score = (3 * story.distinct_sources + story.authority) * 0.5 ** (story.age_hours / 24)
    return sorted(stories, key=lambda s: s.score, reverse=True)


def fallback_picks(candidates: list[Story], count: int) -> list[Pick]:
    """Picks without an LLM: top Candidates, seed title as headline, no blurb."""
    return [Pick(story=s, headline=s.seed.title) for s in candidates[:count]]
