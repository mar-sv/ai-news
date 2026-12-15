"""Parse seam for the Hacker News Source, against a saved real Algolia response."""

import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

from ai_news.sources.hackernews import HackerNews

FIXTURE = Path(__file__).parent.parent / "fixtures" / "hn_search_by_date.json"
KEYWORDS = ["AI", "LLM", "DeepSeek", "Claude", "OpenAI", "open-weight"]


@pytest.fixture
def raw() -> dict:
    return json.loads(FIXTURE.read_text(encoding="utf-8"))


def by_title(items, title):
    return next(i for i in items if i.title == title)


def test_parse_turns_ai_stories_into_hacker_news_items(raw):
    items = HackerNews(keywords=KEYWORDS, min_points=50).parse(raw)

    item = by_title(items, "DeepSeek-v4.1-Flash-1214")
    assert item.source == "Hacker News"
    assert item.url == "https://api-docs.deepseek.com/zh-cn/updates/"
    assert item.engagement == 2269
    assert item.published == datetime.fromtimestamp(1797252017, UTC)
    assert item.discussion_url == "https://news.ycombinator.com/item?id=50889013"


def test_parse_drops_stories_without_an_ai_keyword(raw):
    titles = {i.title for i in HackerNews(keywords=KEYWORDS, min_points=50).parse(raw)}

    assert "Open 486" not in titles
    assert "Agent Orange associated with higher myelodysplastic syndromes in Vietnam vets" not in titles
    assert "Brazil's Nubank will provide an MCP server for AI agents" in titles
    assert "LLM Memory Calculator" in titles


def test_keywords_match_whole_words_case_insensitively(raw):
    items = HackerNews(keywords=["ai"], min_points=50).parse(raw)
    titles = {i.title for i in items}

    assert "How AI is impacting Math 55 at Harvard" in titles
    # "Haiku" and "said" contain "ai" but are not the word AI.
    assert not any(t.startswith("Haiku Activity") for t in titles)


def test_text_post_links_to_its_discussion_and_keeps_text_as_summary(raw):
    items = HackerNews(keywords=KEYWORDS, min_points=50).parse(raw)

    item = by_title(items, "Ask HN: How do you deal with AI anxiety?")
    assert item.url == "https://news.ycombinator.com/item?id=50890747"
    assert item.summary is not None
    assert item.summary.startswith("The last couple of years have been exhausting for me as I've been")


def test_points_are_also_filtered_client_side(raw):
    for hit in raw["hits"]:
        if hit["title"] == "DeepSeek-v4.1-Flash-1214":
            hit["points"] = 49

    titles = {i.title for i in HackerNews(keywords=KEYWORDS, min_points=50).parse(raw)}

    assert "DeepSeek-v4.1-Flash-1214" not in titles
    assert "DeepSeek-v4.1-Flash-1214 weights are out" in titles
