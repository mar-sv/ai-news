"""Run records: one JSON file per run in the runs directory, for tuning weights and thresholds.

A record holds every Story (scores, Items, similarities), the Candidates, the Picks, the
LLM request and raw reply, and failed / skipped / partial Sources. It holds no secrets: the LLM
request is only the system text and prompt. Records older than ``KEEP_DAYS`` are pruned.
"""

from __future__ import annotations

import json
import logging
import re
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from ai_news.models import Digest, Item, Pick, Story

log = logging.getLogger(__name__)

KEEP_DAYS = 30
PREFIX = "run-"
_SUFFIX = re.compile(r"-\d+$")  # "-2", "-3", ... on a second record in the same second
STAMP = "%Y-%m-%dT%H%M%S"  # local run time; sorts by date, and repeated runs on one day don't clash


def write_run_record(
    digest: Digest,
    runs_dir: Path,
    now: datetime,
    *,
    dry_run: bool,
    sent: bool = False,
    send_error: str | None = None,
    all_sources_failed: bool = False,
    error: str | None = None,
) -> Path:
    """Write this run's record as ``run-<YYYY-MM-DDTHHMMSS>.json`` and return its path.

    ``error`` is why the run crashed after the Digest was built, or None.
    """
    seen_ids = {s.id for s in digest.seen}
    candidate_ids = [s.id for s in digest.candidates]
    record = {
        "run_at": now.isoformat(),
        "date": digest.date.isoformat(),
        "dry_run": dry_run,
        "sent": sent,
        "send_error": send_error,
        "all_sources_failed": all_sources_failed,
        "error": error,
        "failed_sources": digest.footer.failed_sources,
        "skipped_sources": digest.footer.skipped_sources,
        "degraded_sources": digest.footer.degraded_sources,
        "counts": {
            "items": digest.footer.item_count,
            "stories": digest.footer.story_count,
            "candidates": digest.footer.candidate_count,
            "seen": len(digest.seen),
        },
        "notes": digest.footer.notes,
        "candidates": candidate_ids,
        "picks": (
            [_pick(p, "big") for p in digest.big_stories]
            + [_pick(p, "pick") for p in digest.picks]
            + [_pick(p, "paper") for p in digest.paper_picks]
        ),
        "llm": {"request": digest.llm_request or None, "reply": digest.llm_reply},
        "stories": [_story(s, seen=s.id in seen_ids) for s in digest.stories],
    }
    return _write(record, runs_dir, now)


def write_failed_run_record(
    runs_dir: Path,
    now: datetime,
    *,
    dry_run: bool,
    failed: list[str],
    skipped: list[str],
    degraded: list[str],
    error: str | None,
) -> Path:
    """The record of a run that crashed before its Digest existed: the same keys as a full
    record, null where the crash left the value unknown."""
    record = {
        "run_at": now.isoformat(),
        "date": None,
        "dry_run": dry_run,
        "sent": False,
        "send_error": None,
        "all_sources_failed": None,
        "error": error,
        "failed_sources": failed,
        "skipped_sources": skipped,
        "degraded_sources": degraded,
        "counts": None,
        "notes": None,
        "candidates": None,
        "picks": None,
        "llm": None,
        "stories": None,
    }
    return _write(record, runs_dir, now)


def _write(record: dict[str, Any], runs_dir: Path, now: datetime) -> Path:
    """Write ``record`` to a new file; a second run in the same second gets ``-2``, ``-3``, ..."""
    text = json.dumps(record, indent=2, ensure_ascii=False)  # before any file exists, so a bad record leaves none
    runs_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{PREFIX}{now.strftime(STAMP)}"
    n = 1
    while True:
        path = runs_dir / (f"{stem}.json" if n == 1 else f"{stem}-{n}.json")
        try:
            with path.open("x", encoding="utf-8") as f:
                f.write(text)
            return path
        except FileExistsError:
            n += 1


def prune_run_records(runs_dir: Path, now: datetime, keep_days: float = KEEP_DAYS) -> list[Path]:
    """Delete records whose run time (from the file name) is more than ``keep_days`` before ``now``.

    Files that don't look like run records are left alone. Returns the deleted paths.
    """
    if not runs_dir.is_dir():
        return []
    # The file name holds the naive local run time, so it is compared with local wall clock:
    # tolerant of DST shifts to about an hour, and assumes the server's time zone stays put.
    cutoff = now.replace(tzinfo=None) - timedelta(days=keep_days)
    pruned: list[Path] = []
    for path in sorted(runs_dir.glob(f"{PREFIX}*.json")):
        try:
            run_at = datetime.strptime(_SUFFIX.sub("", path.stem.removeprefix(PREFIX)), STAMP)
        except ValueError:
            continue
        if run_at < cutoff:
            path.unlink()
            pruned.append(path)
    if pruned:
        log.info("Pruned %d run records older than %s days", len(pruned), keep_days)
    return pruned


def _pick(pick: Pick, kind: str) -> dict[str, Any]:
    return {"story_id": pick.story.id, "headline": pick.headline, "blurb": pick.blurb, "kind": kind}


def _story(story: Story, *, seen: bool) -> dict[str, Any]:
    similarities: list[float | None] = [None] * len(story.items)
    if story.similarities is not None:
        similarities = list(story.similarities)
    return {
        "id": story.id,
        "score": story.score,
        "distinct_sources": story.distinct_sources,
        "authority": story.authority,
        "age_hours": story.age_hours,
        "seen": seen,
        "is_paper": story.is_paper,
        "paper_upvotes": story.paper_upvotes,
        "items": [_item(i, sim) for i, sim in zip(story.items, similarities, strict=False)],
    }


def _item(item: Item, similarity: float | None) -> dict[str, Any]:
    return {
        "source": item.source,
        "title": item.title,
        "url": item.url,
        "canonical_url": item.canonical_url,
        "published": item.published.isoformat(),
        "engagement": item.engagement,
        "is_paper": item.is_paper,
        "discussion_url": item.discussion_url,
        "similarity": similarity,
    }
