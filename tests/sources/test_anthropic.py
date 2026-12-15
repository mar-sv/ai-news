"""Anthropic Source: sitemap diff against known URLs, then title and date from new pages.

Fixtures are real: a trimmed copy of https://www.anthropic.com/sitemap.xml and one post
page, both captured 2026-12-15.
"""

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from ai_news.config import load_config
from ai_news.sources import anthropic
from ai_news.sources.anthropic import AnthropicPages, AnthropicSource, post_urls
from ai_news.store import Store
from tests.conftest import NOW

FIXTURES = Path(__file__).parent.parent / "fixtures"
SITEMAP = (FIXTURES / "anthropic_sitemap.xml").read_text(encoding="utf-8")
POST_URL = "https://www.anthropic.com/news/risk-report-updates"
POST_PAGE = (FIXTURES / "anthropic_post_risk-report-updates.html").read_text(encoding="utf-8")
REPO = Path(__file__).parent.parent.parent

SITEMAP_URL = "https://www.anthropic.com/sitemap.xml"
POSTS_IN_FIXTURE = 15


class FakeWeb:
    """Serves the sitemap and pages by URL; records which URLs were requested."""

    def __init__(self, pages: dict[str, str] | None = None, sitemap: str = SITEMAP) -> None:
        self.pages = {SITEMAP_URL: sitemap, **(pages or {})}
        self.requested: list[str] = []

    def __call__(self, url: str) -> str:
        self.requested.append(url)
        if url not in self.pages:
            raise RuntimeError(f"404 {url}")
        return self.pages[url]


def without(sitemap: str, url: str) -> str:
    """The sitemap as it looked before ``url`` was published."""
    start = sitemap.index(f"<loc>{url}</loc>")
    begin = sitemap.rindex("<url>", 0, start)
    end = sitemap.index("</url>", start) + len("</url>")
    return sitemap[:begin] + sitemap[end:]


def source(store_path: Path, web: FakeWeb) -> AnthropicSource:
    return AnthropicSource(store_path, get=web)


# --- sitemap -----------------------------------------------------------------


def test_post_urls_are_news_and_research_posts_only():
    urls = post_urls(SITEMAP)

    assert POST_URL in urls
    assert "https://www.anthropic.com/research/acceleration-in-ai-capabilities" in urls
    assert len(urls) == POSTS_IN_FIXTURE
    # Index pages, nested pages and the rest of the site are not posts.
    assert "https://www.anthropic.com/news" not in urls
    assert "https://www.anthropic.com/research" not in urls
    assert "https://www.anthropic.com/research/team/alignment" not in urls
    assert "https://www.anthropic.com/research/working-papers/2026-02" not in urls
    assert "https://www.anthropic.com/claude-opus-5-5" not in urls
    assert "https://www.anthropic.com/legal/privacy" not in urls


# --- post page ---------------------------------------------------------------


def test_parse_takes_title_date_and_summary_from_the_post_page():
    pages = AnthropicPages(pages={POST_URL: POST_PAGE}, fetched_at=NOW)

    [item] = AnthropicSource(Path("unused.db")).parse(pages)

    assert item.source == "Anthropic"
    assert item.url == POST_URL
    assert item.title == "Updating the alignment and AI R&D risk assessments from our August Risk Report"
    assert item.summary is not None
    assert item.summary.startswith("We’re publishing two updates to our August 2026 Risk Report")
    # The page gives only a day (midnight UTC); the Item gets the end of that day so a
    # post seen the next morning is not mistaken for a day-and-a-half-old one.
    assert item.published == datetime(2026, 12, 10, 23, 59, 59, tzinfo=UTC)


def test_date_only_publish_time_never_lies_in_the_future():
    fetched_at = datetime(2026, 12, 10, 8, 0, tzinfo=UTC)
    pages = AnthropicPages(pages={POST_URL: POST_PAGE}, fetched_at=fetched_at)

    [item] = AnthropicSource(Path("unused.db")).parse(pages)

    assert item.published == fetched_at


def test_a_page_with_a_full_timestamp_keeps_it():
    page = (
        '<html><head><meta property="og:title" content="Hello"/>'
        '<meta property="article:published_time" content="2026-12-14T17:30:00.000Z"/></head></html>'
    )
    pages = AnthropicPages(pages={POST_URL: page}, fetched_at=NOW)

    [item] = AnthropicSource(Path("unused.db")).parse(pages)

    assert item.published == datetime(2026, 12, 14, 17, 30, tzinfo=UTC)


def test_a_page_without_title_or_date_still_becomes_an_item():
    """A known URL is never fetched again, so a page we cannot read must not vanish."""
    pages = AnthropicPages(pages={POST_URL: "<html><body>Hi</body></html>"}, fetched_at=NOW)

    [item] = AnthropicSource(Path("unused.db")).parse(pages)

    assert item.title == "Risk report updates"
    assert item.published == NOW


# --- sitemap diff and known URLs -----------------------------------------------


def test_first_run_records_every_post_and_emits_nothing(tmp_path):
    db = tmp_path / "state.db"
    web = FakeWeb()

    items = source(db, web).parse(source(db, web).fetch(NOW))

    assert items == []
    assert web.requested == [SITEMAP_URL]  # no post pages fetched
    store = Store(db)
    assert store.known_anthropic_urls() == set(post_urls(SITEMAP))
    store.close()


def test_later_run_emits_only_new_posts_and_remembers_them(tmp_path):
    db = tmp_path / "state.db"
    source(db, FakeWeb(sitemap=without(SITEMAP, POST_URL))).fetch(NOW - timedelta(days=1))
    web = FakeWeb(pages={POST_URL: POST_PAGE})

    anth = source(db, web)
    items = anth.parse(anth.fetch(NOW))

    assert [i.url for i in items] == [POST_URL]
    assert web.requested == [SITEMAP_URL, POST_URL]

    # Next run: nothing new.
    again = FakeWeb(pages={POST_URL: POST_PAGE})
    assert source(db, again).parse(source(db, again).fetch(NOW + timedelta(days=1))) == []
    assert again.requested == [SITEMAP_URL]


def test_known_urls_keep_their_first_seen_time(tmp_path):
    db = tmp_path / "state.db"
    source(db, FakeWeb(sitemap=without(SITEMAP, POST_URL))).fetch(NOW - timedelta(days=1))
    source(db, FakeWeb(pages={POST_URL: POST_PAGE})).fetch(NOW)

    store = Store(db)
    first_seen = store.anthropic_first_seen()
    store.close()
    assert first_seen[POST_URL] == NOW
    assert first_seen["https://www.anthropic.com/research/acceleration-in-ai-capabilities"] == NOW - timedelta(days=1)


def test_a_new_page_that_fails_to_load_is_retried_next_run(tmp_path):
    db = tmp_path / "state.db"
    source(db, FakeWeb(sitemap=without(SITEMAP, POST_URL))).fetch(NOW - timedelta(days=1))

    anth = source(db, FakeWeb())  # the post page 404s
    assert anth.parse(anth.fetch(NOW)) == []

    web = FakeWeb(pages={POST_URL: POST_PAGE})
    anth = source(db, web)
    assert [i.url for i in anth.parse(anth.fetch(NOW + timedelta(hours=1)))] == [POST_URL]


def test_a_flood_of_new_urls_is_recorded_without_fetching(tmp_path):
    """A sitemap restructure would otherwise fetch hundreds of old pages in one run."""
    db = tmp_path / "state.db"
    source(db, FakeWeb(sitemap=without(SITEMAP, POST_URL))).fetch(NOW - timedelta(days=1))
    web = FakeWeb(pages={POST_URL: POST_PAGE})

    anth = AnthropicSource(db, get=web, max_new_pages=0)
    assert anth.parse(anth.fetch(NOW)) == []
    assert web.requested == [SITEMAP_URL]
    store = Store(db)
    assert POST_URL in store.known_anthropic_urls()
    store.close()


def test_an_unreadable_sitemap_fails_the_source_and_records_nothing(tmp_path):
    db = tmp_path / "state.db"

    with pytest.raises(Exception):  # noqa: B017 - any error marks the Source failed
        source(db, FakeWeb(sitemap="<html>maintenance</html>")).fetch(NOW)

    store = Store(db)
    assert store.known_anthropic_urls() == set()
    store.close()


# --- wiring --------------------------------------------------------------------


def test_name_matches_its_authority_key_exactly():
    config = load_config(REPO / "config.toml", env_file=None)

    assert anthropic.NAME in config.pipeline.authority
    assert config.pipeline.authority[anthropic.NAME] == 3


def test_create_uses_the_configured_database_without_fetching(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text('[paths]\ndatabase = "state/x.db"\n[sources.anthropic]\nmax_new_pages = 7\n', encoding="utf-8")
    config = load_config(path, env_file=None)

    created = anthropic.create(config.sources["anthropic"], config)

    assert created.name == "Anthropic"
    assert created.database == tmp_path / "state" / "x.db"
    assert created.max_new_pages == 7
    assert not (tmp_path / "state" / "x.db").exists()
