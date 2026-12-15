"""Parse seam for the HF Daily Papers Source, against a saved real API response."""

import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

from ai_news.canonical import canonicalize
from ai_news.config import load_config
from ai_news.sources import hf_daily_papers
from ai_news.sources.hf_daily_papers import HFDailyPapers

FIXTURE = Path(__file__).parent.parent / "fixtures" / "hf_daily_papers.json"
REPO = Path(__file__).parent.parent.parent


@pytest.fixture
def raw() -> list:
    return json.loads(FIXTURE.read_text(encoding="utf-8"))


def by_id(items, arxiv_id):
    return next(i for i in items if i.url == f"https://arxiv.org/abs/{arxiv_id}")


def test_parse_turns_every_daily_paper_into_a_paper_item(raw):
    items = HFDailyPapers().parse(raw)

    assert len(items) == 12
    assert all(i.source == "HF Daily Papers" and i.is_paper for i in items)


def test_a_paper_item_has_title_arxiv_url_summary_upvotes_and_hf_discussion_page(raw):
    item = by_id(HFDailyPapers().parse(raw), "2612.22942")

    assert item.title.startswith("Track Action Model: Repurposing a 3D Point Tracker")
    assert item.engagement == 23
    assert item.summary is not None
    assert item.summary.startswith("We present Track Action Model (TAM), which repurposes a pret")
    assert item.discussion_url == "https://huggingface.co/papers/2612.22942"


def test_a_time_without_a_time_zone_is_read_as_utc(raw):
    raw[0]["paper"]["submittedOnDailyAt"] = "2026-12-15T04:30:00"
    raw[0]["publishedAt"] = "2026-12-15T04:30:00"

    item = HFDailyPapers().parse(raw)[0]

    assert item.published == datetime(2026, 12, 15, 4, 30, tzinfo=UTC)


def test_published_time_is_when_the_paper_reached_daily_papers(raw):
    # Not the arXiv date (2026-12-14 here): papers often reach Daily Papers days later,
    # and the window would drop them.
    items = HFDailyPapers().parse(raw)

    assert by_id(items, "2612.22942").published == datetime(2026, 12, 15, tzinfo=UTC)
    assert by_id(items, "2612.09231").published == datetime(2026, 12, 11, tzinfo=UTC)


def test_the_url_canonicalizes_like_arxiv_and_hf_links_from_other_sources(raw):
    item = by_id(HFDailyPapers().parse(raw), "2612.22942")

    assert canonicalize(item.url) == canonicalize("https://arxiv.org/pdf/2612.22942v2")
    assert canonicalize(item.url) == canonicalize("https://huggingface.co/papers/2612.22942")


def test_a_paper_without_upvotes_has_zero_engagement_not_none(raw):
    item = by_id(HFDailyPapers().parse(raw), "2612.16641")

    assert item.engagement == 0


def test_an_entry_missing_its_id_or_title_is_skipped(raw):
    del raw[0]["paper"]["id"]
    raw[1]["paper"]["title"] = ""
    raw[1]["title"] = ""

    assert len(HFDailyPapers().parse(raw)) == 10


def test_an_entry_with_an_unreadable_date_is_skipped_like_one_missing_its_date(raw):
    raw[0]["paper"]["submittedOnDailyAt"] = "yesterday"

    assert len(HFDailyPapers().parse(raw)) == 11


def test_every_entry_having_an_unreadable_date_raises(raw):
    for entry in raw:
        entry["paper"]["submittedOnDailyAt"] = "yesterday"

    with pytest.raises(ValueError, match="has the API changed"):
        HFDailyPapers().parse(raw)


@pytest.mark.parametrize(
    "changed",
    [{"papers": []}, [], [{"title": "no paper object"}], [{"paper": "not an object"}]],
    ids=["object-not-list", "empty", "no-paper-key", "paper-not-object"],
)
def test_a_response_whose_shape_has_changed_raises_so_the_source_shows_as_failed(changed):
    with pytest.raises(ValueError):
        HFDailyPapers().parse(changed)


def test_name_matches_the_authority_key_in_the_shipped_config():
    config = load_config(REPO / "config.toml", env_file=None)

    assert hf_daily_papers.NAME in config.pipeline.authority
    assert config.pipeline.authority_of(hf_daily_papers.NAME) == 1.5
