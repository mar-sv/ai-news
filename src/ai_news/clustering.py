"""Greedy leader clustering of URL-merged Stories into Stories about the same event.

Runs after canonical-URL merging, so URL-identical Items always stay together. Each
Item is embedded from its title plus the start of its summary; a Story's vector is the
mean of its Items' vectors.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from ai_news.embedding import Embedder
from ai_news.models import Item, Story

SUMMARY_CHARS = 200
# Float slack so a similarity that equals the threshold on paper still counts as reaching it.
EPSILON = 1e-9


def embed_text(item: Item) -> str:
    """What gets embedded: the title, then the first ~200 characters of the summary."""
    summary = (item.summary or "").strip()[:SUMMARY_CHARS]
    return f"{item.title}\n{summary}" if summary else item.title


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    norm = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(a @ b) / norm if norm else 0.0


def cluster(
    url_stories: list[Story],
    embedder: Embedder,
    threshold: float,
    authority_of: Callable[[str], float],
) -> list[Story]:
    """Merge URL Stories whose vectors are similar.

    URL Stories are visited by their seed's Authority (descending), then published time.
    Each joins the existing Story with the highest mean-vector cosine similarity at or
    above ``threshold``, otherwise it starts a new Story and its seed becomes that
    Story's seed. The mean vector updates on each join. Every returned Story has
    ``vector`` and ``similarities`` set.
    """
    if not url_stories:
        return []
    items = [i for s in url_stories for i in s.items]
    vectors = np.asarray(embedder.embed([embed_text(i) for i in items]), dtype=float)
    assert len(vectors) == len(items), f"embedder returned {len(vectors)} vectors for {len(items)} Items"
    vector_of = {id(item): vectors[n] for n, item in enumerate(items)}

    def key(item: Item) -> tuple[float, object]:
        return (-authority_of(item.source), item.published)

    clusters: list[tuple[list[Item], np.ndarray]] = []  # (Items, sum of their vectors)
    for unit in sorted(url_stories, key=lambda s: key(s.seed)):
        unit_sum = np.sum([vector_of[id(i)] for i in unit.items], axis=0)
        unit_mean = unit_sum / len(unit.items)
        best, best_sim = None, 0.0
        for n, (members, total) in enumerate(clusters):
            sim = cosine(unit_mean, total / len(members))
            if sim >= threshold - EPSILON and (best is None or sim > best_sim):
                best, best_sim = n, sim
        if best is None:
            clusters.append((list(unit.items), unit_sum))
        else:
            members, total = clusters[best]
            clusters[best] = (members + unit.items, total + unit_sum)

    stories = []
    for members, total in clusters:
        mean = total / len(members)
        seed, rest = members[0], sorted(members[1:], key=key)
        ordered = [seed, *rest]
        stories.append(
            Story(
                items=ordered,
                vector=[float(x) for x in mean],
                similarities=[cosine(vector_of[id(i)], mean) for i in ordered],
            )
        )
    return stories


def format_clusters(stories: list[Story]) -> str:
    """Plain-text dump for ``--debug-clusters``: each Story, then its Items with Source
    and cosine similarity to the Story's mean vector."""
    lines: list[str] = []
    for story in stories:
        lines.append(
            f"[{story.id}] score={story.score:.2f} distinct_sources={story.distinct_sources} "
            f"items={len(story.items)}  {story.seed.title}"
        )
        sims: list[float | None] = [None] * len(story.items)
        if story.similarities is not None:
            sims = list(story.similarities)
        for item, sim in zip(story.items, sims, strict=True):
            shown = "  -  " if sim is None else f"{sim:.3f}"
            lines.append(f"    {shown}  {item.source:<16} {item.title}  <{item.url}>")
        lines.append("")
    return "\n".join(lines)
