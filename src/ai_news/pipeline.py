"""The pipeline seam: ``build_digest(items, now, store, embedder, llm) -> Digest``.

Fetching, rendering and sending sit outside. ``build_digest`` runs these steps in order:
drop Items outside the window, canonicalize URLs, merge Items with the same canonical
URL into Stories, cluster Stories by embedding (with an embedder), rank and number them,
drop Seen Stories, select the Candidates (top by score plus top papers by upvotes), and
let the LLM choose the Big Stories, Picks and Paper Picks (or fall back to score order).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta

import numpy as np

from ai_news.canonical import canonicalize
from ai_news.clustering import EPSILON, cluster, cosine
from ai_news.embedding import Embedder
from ai_news.llm import LLM
from ai_news.models import Digest, Footer, Item, Story
from ai_news.picking import choose_picks
from ai_news.store import SeenStory, Store


@dataclass(frozen=True)
class PipelineSettings:
    window_hours: float = 36
    authority: Mapping[str, float] = field(default_factory=dict)  # from config.toml [authority]
    default_authority: float = 1.0  # for a Source missing from ``authority``
    candidate_count: int = 30
    paper_candidate_count: int = 10  # paper Stories added to the Candidates by upvotes
    pick_count: int = 7
    paper_pick_count: int = 2
    similarity_threshold: float = 0.85  # cosine; Items at or above it join one Story
    novelty_days: float = 14  # Stories sent within this many days are not sent again
    profile: str = ""  # the Profile's Markdown, passed verbatim to the LLM

    def authority_of(self, source: str) -> float:
        return float(self.authority.get(source, self.default_authority))


def build_digest(
    items: list[Item],
    now: datetime,
    store: Store,
    embedder: Embedder | None = None,
    llm: LLM | None = None,
    settings: PipelineSettings | None = None,
) -> Digest:
    """Turn fetched Items into a Digest.

    Without an ``embedder`` Stories come from canonical-URL merging alone. ``llm``
    chooses the Picks; without one (or if it fails) Picks are the top Candidates by score.
    """
    settings = settings or PipelineSettings()
    items = within_window(items, now, settings.window_hours)
    items = [replace(i, canonical_url=canonicalize(i.url)) for i in items]
    stories = merge_by_url(items, settings)
    if embedder is not None:
        stories = cluster(stories, embedder, settings.similarity_threshold, settings.authority_of)
    stories = rank(stories, now, settings)
    assign_ids(stories)
    new, seen = drop_seen(stories, store.seen_stories(now - timedelta(days=settings.novelty_days)), settings)
    candidates = select_candidates(new, settings)
    selection = choose_picks(
        candidates, llm, settings.profile, settings.pick_count, paper_count=settings.paper_pick_count
    )
    notes = [selection.note] if selection.note else []
    return Digest(
        date=now.date(),
        big_stories=selection.big_stories,
        picks=selection.picks,
        paper_picks=selection.paper_picks,
        footer=Footer(
            item_count=len(items),
            story_count=len(stories),
            candidate_count=len(candidates),
            notes=notes,
        ),
        stories=stories,
        candidates=candidates,
        llm_request=selection.request,
        llm_reply=selection.reply,
        seen=seen,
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


def assign_ids(stories: list[Story]) -> None:
    """Give each Story an id, ``s1``, ``s2``, ... in rank order; stable within a run."""
    for n, story in enumerate(stories, start=1):
        story.id = f"s{n}"


def select_candidates(stories: list[Story], settings: PipelineSettings) -> list[Story]:
    """The top Stories by score, then the top paper Stories by upvotes not already among
    them, so research isn't crowded out by news. ``stories`` is in score order."""
    candidates = stories[: settings.candidate_count]
    papers = sorted((s for s in stories if s.is_paper), key=lambda s: s.paper_upvotes, reverse=True)
    chosen = {id(s) for s in candidates}
    candidates += [s for s in papers[: settings.paper_candidate_count] if id(s) not in chosen]
    return candidates


def drop_seen(
    stories: list[Story], sent: list[SeenStory], settings: PipelineSettings
) -> tuple[list[Story], list[Story]]:
    """Split Stories into (new, Seen Stories). A Story is seen if any of its canonical
    URLs, or its mean vector at >= the clustering threshold, matches a Story in ``sent``.
    No exception for developing stories. Reads the store only; never writes it."""
    sent_urls = {url for s in sent for url in s.canonical_urls}
    sent_vectors = [np.asarray(s.vector, dtype=float) for s in sent if s.vector is not None]

    def is_seen(story: Story) -> bool:
        if sent_urls.intersection(story.canonical_urls):
            return True
        if story.vector is None:
            return False
        vector = np.asarray(story.vector, dtype=float)
        return any(cosine(vector, v) >= settings.similarity_threshold - EPSILON for v in sent_vectors)

    new: list[Story] = []
    seen: list[Story] = []
    for story in stories:
        (seen if is_seen(story) else new).append(story)
    return new, seen
