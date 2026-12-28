"""Choosing Picks: one LLM call that reads the Profile and the Candidates (ADR-0001).

The LLM returns up to ``pick_count`` Picks, each with a rewritten headline, a short "why
it matters" blurb and a Big flag. One Pick can combine several Stories about the same event
that clustering kept apart. The reply is validated here: unknown or duplicate story ids and
malformed entries are dropped, and only the first ``count`` Picks are kept. If the call
raises or the reply is unusable, the Picks fall back to the top Candidates by score.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from typing import Any

from ai_news.llm import LLM
from ai_news.models import Pick, Story, combine

log = logging.getLogger(__name__)

SUMMARY_SNIPPET_CHARS = 200

NO_LLM_NOTE = "No LLM configured: Picks are the top Stories by score, without blurbs."
LLM_FAILED_NOTE = "The LLM call failed: Picks are the top Stories by score, without blurbs."

SYSTEM_PROMPT = """\
You choose the Picks for a personal daily AI news Digest.

You get the reader's Profile and today's Candidates: Stories that group Items about \
one event from one or more Sources. Each Candidate has an id, a title, age_hours \
(hours since its newest Item) and its Items: Source, title, summary snippet and \
engagement (points or stars on that Source, null if it has none). GitHub trending \
gives no dates, so age_hours there says when the repo was seen trending, not how old it is.

Choose at most {count} Picks that matter to this reader, following the Profile: \
what it asks for and what it says to skip. Quality over quota: on a quiet day \
return fewer Picks, or none, rather than filler. Order Picks by importance.

Two or more Candidates may report the same event, for example a lab's own post and a \
forum link to it. Combine those into one Pick by listing all their ids. Combine only \
the same event: a follow-up, a reaction or another event on the same topic is a \
separate Story, and so are two different repos, products or papers, however alike. \
Never bundle Stories into a roundup. When unsure, keep them separate.

For each Pick give:
- story_ids: the ids of the Candidates it covers, exactly as given; usually just one;
- headline: a clear, plain, rewritten headline (no clickbait);
- blurb: one or two sentences on why it matters to this reader;
- big: true only for unusually important news. Most days have no Big Story.
"""

_PICK_LIST: dict[str, Any] = {
    "type": "array",
    "items": {
        "type": "object",
        "properties": {
            "story_ids": {"type": "array", "items": {"type": "string"}},
            "headline": {"type": "string"},
            "blurb": {"type": "string"},
            "big": {"type": "boolean"},
        },
        "required": ["story_ids", "headline", "blurb", "big"],
        "additionalProperties": False,
    },
}
PICKS_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"picks": _PICK_LIST},
    "required": ["picks"],
    "additionalProperties": False,
}


class UnusableReply(ValueError):
    """The LLM's reply is not JSON of the expected shape."""


@dataclass
class Selection:
    big_stories: list[Pick] = field(default_factory=list)
    picks: list[Pick] = field(default_factory=list)
    note: str | None = None  # footer note when the Picks are a fallback
    request: dict[str, str] = field(default_factory=dict)  # system + prompt sent, for run records
    reply: str | None = None  # raw reply, for run records


def choose_picks(candidates: list[Story], llm: LLM | None, profile: str, count: int) -> Selection:
    """Big Stories and Picks for the Digest; they never overlap.

    A Pick the LLM flags Big goes only in ``big_stories``; it still counts against ``count``.
    """
    if llm is None:
        return Selection(note=NO_LLM_NOTE, picks=fallback_picks(candidates, count))
    if not candidates:
        return Selection()  # nothing to choose from: a quiet day, not worth an LLM call
    system = SYSTEM_PROMPT.format(count=count)
    prompt = build_prompt(candidates, profile)
    selection = Selection(request={"system": system, "prompt": prompt})
    try:
        selection.reply = llm.complete(system, prompt, PICKS_SCHEMA)
        chosen = parse_reply(selection.reply, candidates, count)
    except Exception:
        log.exception("LLM pick selection failed; falling back to top Stories by score")
        selection.note = LLM_FAILED_NOTE
        selection.picks = fallback_picks(candidates, count)
        return selection
    selection.big_stories = [p for p, big in chosen if big]
    selection.picks = [p for p, big in chosen if not big]
    return selection


def build_prompt(candidates: list[Story], profile: str) -> str:
    """The Profile, verbatim, then the Candidates as JSON: plain facts, not the score."""
    rows = [
        {
            "id": s.id,
            "title": s.seed.title,
            "age_hours": round(s.age_hours),
            "items": [
                {
                    "source": i.source,
                    "title": i.title,
                    "summary": _snippet(i.summary),
                    "engagement": i.engagement,
                }
                for i in s.items
            ],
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


Chosen = list[tuple[Pick, bool]]  # (Pick, big) pairs in the LLM's order


def parse_reply(reply: str, candidates: list[Story], count: int) -> Chosen:
    """Up to ``count`` validated Picks. Raises UnusableReply."""
    try:
        data = json.loads(reply)
    except (TypeError, ValueError) as e:
        raise UnusableReply(f"not JSON: {e}") from e
    if not isinstance(data, dict) or not isinstance(data.get("picks"), list):
        raise UnusableReply("expected an object with a 'picks' list")
    by_id = {s.id: s for s in candidates}
    used: set[str] = set()
    chosen: Chosen = []
    for entry in data["picks"]:
        if len(chosen) == count:
            break
        if not isinstance(entry, dict):
            continue
        stories = _claim(entry.get("story_ids"), by_id, used)
        if not stories:
            log.warning("Ignoring LLM pick with no usable story ids: %r", entry.get("story_ids"))
            continue
        story = stories[0] if len(stories) == 1 else combine(stories)
        headline, blurb = entry.get("headline"), entry.get("blurb")
        headline = headline.strip() if isinstance(headline, str) and headline.strip() else story.seed.title
        blurb = blurb.strip() if isinstance(blurb, str) and blurb.strip() else None
        combined = stories if len(stories) > 1 else []
        pick = Pick(story=story, headline=headline, blurb=blurb, combined=combined)
        chosen.append((pick, entry.get("big") is True))
    return chosen


def _claim(ids: Any, by_id: dict[str, Story], used: set[str]) -> list[Story]:
    """The Stories named by ``ids`` that no Pick has yet, leading Story first; marks them used."""
    stories = []
    for story_id in ids if isinstance(ids, list) else []:
        if not isinstance(story_id, str) or story_id not in by_id or story_id in used:
            log.warning("Ignoring unknown or duplicate story id %r in an LLM pick", story_id)
            continue
        used.add(story_id)
        stories.append(by_id[story_id])
    return sorted(stories, key=lambda s: (-s.authority, -s.score))


def fallback_picks(candidates: list[Story], count: int) -> list[Pick]:
    """Picks without the LLM: top Candidates by score, seed title as headline, no blurb."""
    ranked = sorted(candidates, key=lambda s: s.score, reverse=True)
    return [Pick(story=s, headline=s.seed.title) for s in ranked[:count]]


def _snippet(summary: str | None) -> str | None:
    if not summary:
        return None
    text = " ".join(summary.split())
    return text if len(text) <= SUMMARY_SNIPPET_CHARS else text[: SUMMARY_SNIPPET_CHARS - 1] + "…"
