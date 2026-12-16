"""Choosing Picks: one LLM call that reads the Profile and the Candidates (ADR-0001).

The LLM returns up to ``pick_count`` Picks and up to ``paper_count`` Paper Picks, each
with a rewritten headline, a short "why it matters" blurb and a Big flag. Its reply is
validated here, the same way for both: unknown or duplicate story ids and malformed
entries are dropped, and only the first ``count`` are kept. A Paper Pick must be a
paper Candidate and not already a Pick. A Paper Pick flagged Big moves to Big Stories
but still uses one of the ``paper_count`` slots. If the call raises or the reply is unusable,
the Picks fall back to the top Candidates by score and the Paper Picks to the top
paper Candidates by upvotes.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from typing import Any

from ai_news.llm import LLM
from ai_news.models import Pick, Story

log = logging.getLogger(__name__)

BIG_CANDIDATE_MIN_SOURCES = 3
SUMMARY_SNIPPET_CHARS = 200

NO_LLM_NOTE = "No LLM configured: Picks are the top Stories by score, without blurbs."
LLM_FAILED_NOTE = "The LLM call failed: Picks are the top Stories by score, without blurbs."

SYSTEM_PROMPT = """\
You choose the Picks for a personal daily AI news Digest.

You get the reader's Profile and today's Candidates: Stories that group Items about \
one event from one or more Sources. Each Candidate has an id, the seed title, its \
Items (title, Source, summary snippet), a score (Distinct Sources, Source Authority \
and freshness), its number of Distinct Sources, a big_candidate flag set when \
{min_sources} or more Distinct Sources cover it, and a paper flag set when it \
contains a research paper.

Choose at most {count} Picks that matter to this reader, following the Profile: \
what it asks for and what it says to skip. Quality over quota: on a quiet day \
return fewer Picks, or none, rather than filler. Order Picks by importance.

Separately, choose at most {paper_count} Paper Picks: research papers that matter to \
this reader, only from Candidates with paper set to true, and never a Story you \
already chose as a Pick. The same quality bar applies: none is a fine answer.

For each Pick and Paper Pick give:
- story_id: the Candidate's id, exactly as given;
- headline: a clear, plain, rewritten headline (no clickbait);
- blurb: one or two sentences on why it matters to this reader;
- big: true only for unusually important news. big_candidate is a hint; you make \
the final Big call, and most days have no Big Story.
"""

_PICK_LIST: dict[str, Any] = {
    "type": "array",
    "items": {
        "type": "object",
        "properties": {
            "story_id": {"type": "string"},
            "headline": {"type": "string"},
            "blurb": {"type": "string"},
            "big": {"type": "boolean"},
        },
        "required": ["story_id", "headline", "blurb", "big"],
        "additionalProperties": False,
    },
}
PICKS_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"picks": _PICK_LIST, "paper_picks": _PICK_LIST},
    "required": ["picks", "paper_picks"],
    "additionalProperties": False,
}


class UnusableReply(ValueError):
    """The LLM's reply is not JSON of the expected shape."""


@dataclass
class Selection:
    big_stories: list[Pick] = field(default_factory=list)
    picks: list[Pick] = field(default_factory=list)
    paper_picks: list[Pick] = field(default_factory=list)
    note: str | None = None  # footer note when the Picks are a fallback
    request: dict[str, str] = field(default_factory=dict)  # system + prompt sent, for run records
    reply: str | None = None  # raw reply, for run records


def choose_picks(candidates: list[Story], llm: LLM | None, profile: str, count: int, paper_count: int = 0) -> Selection:
    """Big Stories, Picks and Paper Picks for the Digest; they never overlap.

    A Pick or Paper Pick the LLM flags Big goes only in ``big_stories``; it still counts
    against ``count`` or ``paper_count``.
    """
    if llm is None:
        return _fallback(Selection(note=NO_LLM_NOTE), candidates, count, paper_count)
    if not candidates:
        return Selection()  # nothing to choose from: a quiet day, not worth an LLM call
    system = SYSTEM_PROMPT.format(count=count, paper_count=paper_count, min_sources=BIG_CANDIDATE_MIN_SOURCES)
    prompt = build_prompt(candidates, profile)
    selection = Selection(request={"system": system, "prompt": prompt})
    try:
        selection.reply = llm.complete(system, prompt, PICKS_SCHEMA)
        chosen, paper_chosen = parse_reply(selection.reply, candidates, count, paper_count)
    except Exception:
        log.exception("LLM pick selection failed; falling back to top Stories by score")
        selection.note = LLM_FAILED_NOTE
        return _fallback(selection, candidates, count, paper_count)
    selection.big_stories = [p for p, big in chosen + paper_chosen if big]
    selection.picks = [p for p, big in chosen if not big]
    selection.paper_picks = [p for p, big in paper_chosen if not big]
    return selection


def _fallback(selection: Selection, candidates: list[Story], count: int, paper_count: int) -> Selection:
    selection.picks = fallback_picks(candidates, count)
    selection.paper_picks = fallback_paper_picks(candidates, paper_count, exclude=selection.picks)
    return selection


def build_prompt(candidates: list[Story], profile: str) -> str:
    """The Profile, verbatim, then the Candidates as JSON."""
    rows = [
        {
            "id": s.id,
            "title": s.seed.title,
            "items": [{"source": i.source, "title": i.title, "summary": _snippet(i.summary)} for i in s.items],
            "score": round(s.score, 2),
            "distinct_sources": s.distinct_sources,
            "big_candidate": is_big_candidate(s),
            "paper": s.is_paper,
        }
        for s in candidates
    ]
    return (
        "<profile>\n"
        f"{profile}\n"
        "</profile>\n\n"
        "<candidates>\n"
        f"{json.dumps(rows, ensure_ascii=False, separators=(',', ':'))}\n"
        "</candidates>"
    )


def is_big_candidate(story: Story) -> bool:
    return story.distinct_sources >= BIG_CANDIDATE_MIN_SOURCES


Chosen = list[tuple[Pick, bool]]  # (Pick, big) pairs in the LLM's order


def parse_reply(reply: str, candidates: list[Story], count: int, paper_count: int = 0) -> tuple[Chosen, Chosen]:
    """Validated Picks and Paper Picks. Raises UnusableReply.

    A missing ``paper_picks`` list counts as none, so good Picks are not lost to it.
    """
    try:
        data = json.loads(reply)
    except (TypeError, ValueError) as e:
        raise UnusableReply(f"not JSON: {e}") from e
    if not isinstance(data, dict) or not isinstance(data.get("picks"), list):
        raise UnusableReply("expected an object with a 'picks' list")
    paper_entries = data.get("paper_picks", [])
    if not isinstance(paper_entries, list):
        raise UnusableReply("expected 'paper_picks' to be a list")
    by_id = {s.id: s for s in candidates}
    used: set[str] = set()
    chosen = _validated(data["picks"], by_id, count, used)
    papers = {story_id: s for story_id, s in by_id.items() if s.is_paper}
    return chosen, _validated(paper_entries, papers, paper_count, used)


def _validated(entries: list[Any], by_id: dict[str, Story], count: int, used: set[str]) -> Chosen:
    """Up to ``count`` valid entries; ids in ``used`` are rejected, and accepted ones added to it."""
    chosen: Chosen = []
    for entry in entries:
        if len(chosen) == count:
            break
        if not isinstance(entry, dict):
            continue
        story_id, headline, blurb = entry.get("story_id"), entry.get("headline"), entry.get("blurb")
        if not isinstance(story_id, str) or story_id not in by_id or story_id in used:
            log.warning("Ignoring LLM pick with unknown, ineligible or duplicate story id %r", story_id)
            continue
        story = by_id[story_id]
        headline = headline.strip() if isinstance(headline, str) and headline.strip() else story.seed.title
        blurb = blurb.strip() if isinstance(blurb, str) and blurb.strip() else None
        used.add(story_id)
        chosen.append((Pick(story=story, headline=headline, blurb=blurb), entry.get("big") is True))
    return chosen


def fallback_picks(candidates: list[Story], count: int) -> list[Pick]:
    """Picks without the LLM: top Candidates by score, seed title as headline, no blurb."""
    ranked = sorted(candidates, key=lambda s: s.score, reverse=True)
    return [Pick(story=s, headline=s.seed.title) for s in ranked[:count]]


def fallback_paper_picks(candidates: list[Story], count: int, exclude: list[Pick]) -> list[Pick]:
    """Paper Picks without the LLM: top paper Candidates by upvotes that are not already
    Picks, seed title as headline, no blurb."""
    taken = {id(p.story) for p in exclude}
    papers = [s for s in candidates if s.is_paper and id(s) not in taken]
    ranked = sorted(papers, key=lambda s: s.paper_upvotes, reverse=True)
    return [Pick(story=s, headline=s.seed.title) for s in ranked[:count]]


def _snippet(summary: str | None) -> str | None:
    if not summary:
        return None
    text = " ".join(summary.split())
    return text if len(text) <= SUMMARY_SNIPPET_CHARS else text[: SUMMARY_SNIPPET_CHARS - 1] + "…"
