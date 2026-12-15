"""Parse seam for the lab RSS Sources (OpenAI, DeepMind, Meta), against saved real feeds."""

from datetime import UTC, datetime
from pathlib import Path

import httpx

from ai_news.config import load_config
from ai_news.sources import deepmind, meta, openai
from ai_news.sources._rss import Feed
from tests.conftest import NOW

REPO = Path(__file__).parent.parent.parent
FIXTURES = REPO / "tests" / "fixtures"
CONFIG = load_config(REPO / "config.toml", env_file=None)
LONG_AGO = datetime(2000, 1, 1, tzinfo=UTC)


def feed(name: str, since: datetime = LONG_AGO) -> Feed:
    return Feed(xml=(FIXTURES / name).read_bytes(), since=since)


def by_title(items, title):
    return next(i for i in items if i.title == title)


def test_openai_items_carry_title_link_published_time_and_description():
    items = openai.create({}, CONFIG).parse(feed("openai_news_rss.xml"))

    item = by_title(items, "Meet Skydive")
    assert item.source == "OpenAI"
    assert item.url == "https://openai.com/index/meet-skydive"
    assert item.published == datetime(2026, 12, 14, 18, 0, tzinfo=UTC)
    assert item.summary == (
        "Skydive lets ChatGPT see and operate your Mac in real time. "
        "Give it typed or voice instructions and guide it while it works."
    )
    assert len(items) == 40


def test_openai_feed_is_cut_to_the_window_even_when_entries_are_out_of_order():
    # The feed is not strictly sorted: "Is insurance the answer?" (18:00) follows a 12:00 entry.
    since = datetime(2026, 12, 14, 13, 0, tzinfo=UTC)

    items = openai.create({}, CONFIG).parse(feed("openai_news_rss.xml", since=since))

    assert [i.title for i in items] == [
        "AI use is accelerating. So is the gap between companies.",
        "OpenAI and NORAD bring more holiday magic to “NORAD Tracks Santa”",
        "Meet Skydive",
        "Is insurance the answer?",
    ]


def test_fetch_sends_the_window_cutoff_along_with_the_feed(monkeypatch):
    xml = (FIXTURES / "openai_news_rss.xml").read_bytes()
    requested = []

    def fake_get(url, **kwargs):
        requested.append(url)
        return httpx.Response(200, content=xml, request=httpx.Request("GET", url))

    monkeypatch.setattr(httpx, "get", fake_get)

    raw = openai.create({}, CONFIG).fetch(NOW)

    assert requested == ["https://openai.com/news/rss.xml"]
    assert raw == Feed(xml=xml, since=datetime(2026, 12, 13, 18, 0, tzinfo=UTC))  # NOW - 36h


def test_deepmind_items_and_an_empty_description_gives_no_summary():
    items = deepmind.create({}, CONFIG).parse(feed("deepmind_blog_rss.xml"))

    item = by_title(items, "AlphaFold Kinome: Mapping the internal wiring of the cell")
    assert item.source == "DeepMind"
    assert item.url == "https://deepmind.google/blog/alphafold-kinome-mapping-the-internal-wiring-of-the-cell/"
    assert item.published == datetime(2026, 12, 10, 13, 59, 25, tzinfo=UTC)
    assert (
        item.summary == "AlphaFold Kinome uses 3D protein structure to map how cells send signals across six species."
    )
    assert by_title(items, "Introducing Gemini 4 Neon").summary is None
    assert len(items) == 100


def test_deepmind_titles_are_unescaped():
    items = deepmind.create({}, CONFIG).parse(feed("deepmind_blog_rss.xml"))

    assert "Introducing Gemini 4 Live & Gemini 4 Live Translate" in {i.title for i in items}


def test_meta_summary_is_plain_text_without_the_wordpress_footer():
    items = meta.create({}, CONFIG).parse(feed("meta_ai_tag_rss.xml"))

    item = by_title(items, "Researchers Are Using Meta’s Open-Weight AI Models to Transform Medicine")
    assert item.source == "Meta"
    assert item.url == (
        "https://about.fb.com/news/2026/11/researchers-using-meta-open-weight-ai-models-medical-breakthroughs/"
    )
    assert item.published == datetime(2026, 11, 23, 18, 0, 1, tzinfo=UTC)
    assert item.summary == (
        "We brought researchers together for the Open Source AI For Science Summit, "
        "where they shared how they’re using AI to accelerate scientific discovery."
    )
    assert len(items) == 10


def test_lab_source_names_match_their_authority_keys_exactly():
    authority = CONFIG.pipeline.authority

    assert (authority[openai.NAME], authority[deepmind.NAME], authority[meta.NAME]) == (3, 3, 2)
