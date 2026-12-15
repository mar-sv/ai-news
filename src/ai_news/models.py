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
    id: str = ""  # "s1", "s2", ... in rank order; unique within a run; how the LLM names a Candidate
    distinct_sources: int = 0
    authority: float = 0.0  # max Authority over the Items
    age_hours: float = 0.0  # age of the newest Item
    score: float = 0.0
    # Un-normalised mean of the Items' embeddings: compare with cosine, not dot product.
    # None without an embedder.
    vector: list[float] | None = None
    similarities: list[float] | None = None  # per Item (same order), cosine to ``vector``

    @property
    def seed(self) -> Item:
        return self.items[0]

    @property
    def canonical_urls(self) -> list[str]:
        return list(dict.fromkeys(i.canonical_url for i in self.items))

    @property
    def is_paper(self) -> bool:
        """Whether the Story contains a paper Item (e.g. from HF Daily Papers)."""
        return any(i.is_paper for i in self.items)

    @property
    def paper_upvotes(self) -> int:
        """The highest engagement among its paper Items; 0 if it has none."""
        return max((i.engagement or 0 for i in self.items if i.is_paper), default=0)


@dataclass
class Pick:
    """A Story chosen for the Digest, with its headline and "why it matters" blurb."""

    story: Story
    headline: str
    blurb: str | None = None


@dataclass
class Footer:
    failed_sources: list[str] = field(default_factory=list)
    skipped_sources: list[str] = field(default_factory=list)  # "<Source> (<reason>)"
    degraded_sources: list[str] = field(default_factory=list)  # "<Source> (<reason>)"; ran, but partly
    item_count: int = 0
    story_count: int = 0
    candidate_count: int = 0
    notes: list[str] = field(default_factory=list)


@dataclass
class Digest:
    """One day's email: Big Stories, Picks, Paper Picks, plus a short footer.

    ``big_stories``, ``picks`` and ``paper_picks`` never overlap: a Pick the LLM flags
    Big goes only in ``big_stories``. Together they are everything the Digest sends.
    """

    date: date
    big_stories: list[Pick] = field(default_factory=list)
    picks: list[Pick] = field(default_factory=list)
    paper_picks: list[Pick] = field(default_factory=list)
    footer: Footer = field(default_factory=Footer)
    # Not rendered; kept for run records and debugging.
    stories: list[Story] = field(default_factory=list)
    candidates: list[Story] = field(default_factory=list)
    llm_request: dict[str, str] = field(default_factory=dict)  # system + prompt; empty if no LLM call
    llm_reply: str | None = None  # the LLM's raw reply, if it returned one
    seen: list[Story] = field(default_factory=list)  # dropped as Seen Stories
