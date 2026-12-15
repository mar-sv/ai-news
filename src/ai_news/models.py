"""Domain model: Item, Story, Pick, Digest. See GLOSSARY.md."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime


@dataclass(frozen=True)
class Item:
    """One post or link fetched from one Source."""

    source: str
    title: str
    url: str
    published: datetime  # timezone-aware
    summary: str | None = None
    engagement: int | None = None  # HN points, Reddit score, HF upvotes, stars today
    is_paper: bool = False
    discussion_url: str | None = None  # e.g. the HN comments page
    canonical_url: str = ""  # filled in by the pipeline


@dataclass
class Story:
    """A group of Items about the same event. ``items[0]`` is the seed Item."""

    items: list[Item]
    id: str = ""  # stable within a run; how the LLM refers to a Candidate
    distinct_sources: int = 0
    authority: float = 0.0  # max Authority over the Items
    age_hours: float = 0.0  # age of the newest Item
    score: float = 0.0
    vector: list[float] | None = None  # mean embedding of the Items; None without an embedder
    similarities: list[float] | None = None  # per Item (same order), cosine to ``vector``

    @property
    def seed(self) -> Item:
        return self.items[0]

    @property
    def canonical_urls(self) -> list[str]:
        return list(dict.fromkeys(i.canonical_url for i in self.items))


@dataclass
class Pick:
    story: Story
    headline: str
    blurb: str | None = None


@dataclass
class Footer:
    failed_sources: list[str] = field(default_factory=list)
    skipped_sources: list[str] = field(default_factory=list)  # "<Source> (<reason>)"
    item_count: int = 0
    story_count: int = 0
    candidate_count: int = 0
    notes: list[str] = field(default_factory=list)


@dataclass
class Digest:
    """One day's email: Big Stories, Picks, Paper Picks, plus a short footer."""

    date: date
    big_stories: list[Pick] = field(default_factory=list)  # not filled yet
    picks: list[Pick] = field(default_factory=list)
    paper_picks: list[Pick] = field(default_factory=list)  # not filled yet
    footer: Footer = field(default_factory=Footer)
    # Not rendered; kept for run records and debugging.
    stories: list[Story] = field(default_factory=list)
    candidates: list[Story] = field(default_factory=list)
    seen: list[Story] = field(default_factory=list)  # dropped as Seen Stories
