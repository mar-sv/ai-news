"""Parse seam for the Atom Sources (Simon Willison), against saved real feeds."""

from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path

import pytest

from ai_news.config import load_config
from ai_news.sources import simon_willison
from ai_news.sources._atom import AtomSource
from ai_news.sources._rss import Feed

REPO = Path(__file__).parent.parent.parent
FIXTURES = REPO / "tests" / "fixtures"
CONFIG = load_config(REPO / "config.toml", env_file=None)
LONG_AGO = datetime(2000, 1, 1, tzinfo=UTC)


def feed(name: str, since: datetime = LONG_AGO) -> Feed:
    return Feed(xml=(FIXTURES / name).read_bytes(), since=since)


def by_title(items, title):
    return next(i for i in items if i.title == title)


def test_simon_willison_items_carry_title_alternate_link_published_time_and_plain_summary():
    items = simon_willison.create({}, CONFIG).parse(feed("simon_willison_atom_everything.xml"))

    item = by_title(items, "Quoting Sarah Drasner")
    assert item.source == "Simon Willison"
    assert item.url == "https://simonwillison.net/2026/Dec/14/sarah-drasner/"
    assert item.published == datetime(2026, 12, 14, 23, 1, 10, tzinfo=UTC)
    assert item.summary is not None
    assert item.summary.startswith("AI has changed things : it absorbs a lot of the toolchain")
    assert item.summary.endswith(
        "— Sarah Drasner , Recalculating How We Use WebAssembly Tags: sandboxing , webassembly"
    )
    assert "<" not in item.summary and "&lt;" not in item.summary
    assert len(items) == 30


def test_simon_willison_feed_is_cut_to_the_window():
    since = datetime(2026, 12, 16, 12, 0, tzinfo=UTC)

    items = simon_willison.create({}, CONFIG).parse(feed("simon_willison_atom_everything.xml", since=since))

    assert [i.title for i in items] == [
        "Datasette Enrichments (Datasette Advent Day 16)",
        "datasette-enrichments 0.7a0",
        "xkcd 3338: Internet Friends",
        "California Brown Pelican",
    ]


def test_simon_willison_name_matches_its_authority_key():
    assert CONFIG.pipeline.authority[simon_willison.NAME] == 1.5


# Hand-made minimal Atom documents: the GitHub release feed fixture (only <updated>) comes
# with the Claude Code Source.
def atom(*entries: str) -> Feed:
    body = "".join(f"<entry>{e}</entry>" for e in entries)
    return Feed(xml=f'<feed xmlns="http://www.w3.org/2005/Atom">{body}</feed>'.encode(), since=LONG_AGO)


def reader() -> AtomSource:
    return AtomSource("Test", "https://example.com/atom")


def test_an_entry_without_published_is_dated_by_updated():
    entry = (
        "<title>v2.1.349</title>"
        '<link rel="alternate" type="text/html" href="https://example.com/releases/v2.1.349"/>'
        "<updated>2026-12-16T20:15:00+02:00</updated>"
    )

    [item] = reader().parse(atom(entry))

    assert item.published == datetime(2026, 12, 16, 20, 15, tzinfo=timezone(timedelta(hours=2)))
    assert item.url == "https://example.com/releases/v2.1.349"


def test_alternate_link_is_preferred_over_others_and_a_link_without_rel_counts_as_alternate():
    with_rel = (
        "<title>A</title><link rel='self' href='https://example.com/self'/>"
        "<link rel='alternate' href='https://example.com/a'/><published>2026-12-16T10:00:00Z</published>"
    )
    without_rel = "<title>B</title><link href='https://example.com/b'/><published>2026-12-16T10:00:00Z</published>"

    items = reader().parse(atom(with_rel, without_rel))

    assert [i.url for i in items] == ["https://example.com/a", "https://example.com/b"]


def test_summary_falls_back_to_content_as_plain_text():
    entry = (
        "<title>A</title><link href='https://example.com/a'/><updated>2026-12-16T10:00:00Z</updated>"
        "<content type='html'>&lt;ul&gt;&lt;li&gt;Added &lt;code&gt;/foo&lt;/code&gt;&lt;/li&gt;&lt;/ul&gt;</content>"
    )

    [item] = reader().parse(atom(entry))

    assert item.summary == "Added /foo"


def test_a_feed_with_no_entries_is_an_error_so_the_source_shows_as_failed():
    rss = b'<?xml version="1.0"?><rss version="2.0"><channel><item><title>Post</title></item></channel></rss>'

    with pytest.raises(ValueError, match="no <entry>"):
        reader().parse(Feed(xml=rss, since=LONG_AGO))


def test_a_feed_whose_dates_cannot_be_read_is_an_error():
    entry = "<title>A</title><link href='https://example.com/a'/><published>Mon, 14 Dec 2026 18:00:00 GMT</published>"

    with pytest.raises(ValueError, match="readable"):
        reader().parse(atom(entry, entry))
