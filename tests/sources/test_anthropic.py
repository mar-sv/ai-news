"""Anthropic Source: sitemap diff against known URLs, then title and date from new pages.

Fixtures are real: a trimmed copy of https://www.anthropic.com/sitemap.xml and one post
page, both captured 2026-12-15.
"""

import sqlite3
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from ai_news.config import load_config
from ai_news.sources import SourceSkipped, anthropic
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

    # Next run, inside the window: re-emitted from the store (Seen Stories stop a resend), not refetched.
    again = FakeWeb(pages={POST_URL: POST_PAGE})
    assert [i.url for i in source(db, again).parse(source(db, again).fetch(NOW + timedelta(days=1)))] == [POST_URL]
    assert again.requested == [SITEMAP_URL]

    # Once its first sighting is outside the window: nothing.
    later = FakeWeb()
    assert source(db, later).parse(source(db, later).fetch(NOW + timedelta(days=2))) == []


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

    with pytest.raises(RuntimeError, match="no new page loaded"):  # every new page 404s: Source failed
        source(db, FakeWeb()).fetch(NOW)

    web = FakeWeb(pages={POST_URL: POST_PAGE})
    anth = source(db, web)
    assert [i.url for i in anth.parse(anth.fetch(NOW + timedelta(hours=1)))] == [POST_URL]


def test_a_flood_of_new_urls_is_recorded_without_fetching(tmp_path):
    """A sitemap restructure would otherwise fetch hundreds of old pages in one run."""
    db = tmp_path / "state.db"
    source(db, FakeWeb(sitemap=without(SITEMAP, POST_URL))).fetch(NOW - timedelta(days=1))
    web = FakeWeb(pages={POST_URL: POST_PAGE})

    anth = AnthropicSource(db, get=web, max_new_pages=0)
    with pytest.raises(SourceSkipped, match="sitemap flood: 1 URLs recorded"):
        anth.fetch(NOW)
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


def test_a_post_seen_by_a_dry_run_still_reaches_the_next_real_digest(tmp_path):
    """Known URLs are saved on every run, so the next run re-emits recent known posts."""
    db = tmp_path / "state.db"
    source(db, FakeWeb(sitemap=without(SITEMAP, POST_URL))).fetch(NOW - timedelta(days=1))
    dry = source(db, FakeWeb(pages={POST_URL: POST_PAGE}))
    assert [i.url for i in dry.parse(dry.fetch(NOW - timedelta(hours=1)))] == [POST_URL]

    web = FakeWeb(pages={POST_URL: POST_PAGE})
    anth = source(db, web)
    [item] = anth.parse(anth.fetch(NOW))

    assert web.requested == [SITEMAP_URL]  # not fetched again
    assert item.url == POST_URL
    assert item.title == "Updating the alignment and AI R&D risk assessments from our August Risk Report"
    assert item.published == datetime(2026, 12, 10, 23, 59, 59, tzinfo=UTC)
    assert item.summary is not None and item.summary.startswith("We’re publishing two updates")


def test_a_known_post_first_seen_before_the_window_is_not_emitted_again(tmp_path):
    db = tmp_path / "state.db"
    source(db, FakeWeb(sitemap=without(SITEMAP, POST_URL))).fetch(NOW - timedelta(days=3))
    source(db, FakeWeb(pages={POST_URL: POST_PAGE})).fetch(NOW - timedelta(hours=37))

    anth = AnthropicSource(db, get=FakeWeb(), window_hours=36)
    assert anth.parse(anth.fetch(NOW)) == []


def test_posts_seeded_on_the_first_run_are_never_emitted(tmp_path):
    db = tmp_path / "state.db"
    source(db, FakeWeb()).fetch(NOW - timedelta(hours=1))

    anth = source(db, FakeWeb())
    assert anth.parse(anth.fetch(NOW)) == []


def test_flood_urls_recorded_unfetched_are_never_emitted(tmp_path):
    db = tmp_path / "state.db"
    source(db, FakeWeb(sitemap=without(SITEMAP, POST_URL))).fetch(NOW - timedelta(days=1))
    with pytest.raises(SourceSkipped):
        AnthropicSource(db, get=FakeWeb(), max_new_pages=0).fetch(NOW - timedelta(hours=1))

    anth = source(db, FakeWeb())
    assert anth.parse(anth.fetch(NOW)) == []


def test_some_new_pages_failing_still_emits_the_ones_that_loaded(tmp_path):
    db = tmp_path / "state.db"
    other = "https://www.anthropic.com/research/acceleration-in-ai-capabilities"
    source(db, FakeWeb(sitemap=without(without(SITEMAP, POST_URL), other))).fetch(NOW - timedelta(days=1))

    anth = source(db, FakeWeb(pages={POST_URL: POST_PAGE}))  # the other page 404s
    assert [i.url for i in anth.parse(anth.fetch(NOW))] == [POST_URL]


OTHER_URL = "https://www.anthropic.com/research/acceleration-in-ai-capabilities"


def test_a_failing_new_page_does_not_hide_a_post_stored_by_an_earlier_dry_run(tmp_path):
    """Dry run stores P; before the sent run a new URL Q appears and fails to load: P still goes out,
    and the failure is reported for the footer."""
    db = tmp_path / "state.db"
    source(db, FakeWeb(sitemap=without(without(SITEMAP, POST_URL), OTHER_URL))).fetch(NOW - timedelta(days=1))
    dry = source(db, FakeWeb(sitemap=without(SITEMAP, OTHER_URL), pages={POST_URL: POST_PAGE}))
    dry.fetch(NOW - timedelta(hours=1))

    anth = source(db, FakeWeb())  # OTHER_URL 404s
    raw = anth.fetch(NOW)

    assert [i.url for i in anth.parse(raw)] == [POST_URL]
    assert raw.degraded == ["1 new pages failed to load, retrying next run"]


def test_a_new_page_failing_alongside_loaded_ones_is_reported(tmp_path):
    db = tmp_path / "state.db"
    source(db, FakeWeb(sitemap=without(without(SITEMAP, POST_URL), OTHER_URL))).fetch(NOW - timedelta(days=1))

    raw = source(db, FakeWeb(pages={POST_URL: POST_PAGE})).fetch(NOW)  # OTHER_URL 404s

    assert raw.degraded == ["1 new pages failed to load, retrying next run"]


def test_a_run_without_problems_reports_nothing(tmp_path):
    db = tmp_path / "state.db"
    source(db, FakeWeb(sitemap=without(SITEMAP, POST_URL))).fetch(NOW - timedelta(days=1))

    assert source(db, FakeWeb(pages={POST_URL: POST_PAGE})).fetch(NOW).degraded == []


def test_a_sitemap_flood_does_not_hide_a_post_stored_by_an_earlier_dry_run(tmp_path):
    db = tmp_path / "state.db"
    source(db, FakeWeb(sitemap=without(without(SITEMAP, POST_URL), OTHER_URL))).fetch(NOW - timedelta(days=1))
    source(db, FakeWeb(sitemap=without(SITEMAP, OTHER_URL), pages={POST_URL: POST_PAGE})).fetch(
        NOW - timedelta(hours=1)
    )

    anth = AnthropicSource(db, get=FakeWeb(), max_new_pages=0)
    raw = anth.fetch(NOW)

    assert [i.url for i in anth.parse(raw)] == [POST_URL]
    assert raw.degraded == ["sitemap flood: 1 new URLs recorded unfetched"]


def test_a_url_failing_for_n_days_is_given_up_and_reported(tmp_path):
    db = tmp_path / "state.db"
    source(db, FakeWeb(sitemap=without(SITEMAP, POST_URL))).fetch(NOW - timedelta(days=10))
    broken = AnthropicSource(db, get=FakeWeb(), give_up_after_days=3)  # POST_URL 404s every run

    for day in (4, 2):
        with pytest.raises(RuntimeError, match="no new page loaded"):
            broken.fetch(NOW - timedelta(days=day))
    raw = broken.fetch(NOW - timedelta(days=1))  # first failed 3 days ago: given up
    assert broken.parse(raw) == []
    assert raw.degraded == [f"gave up loading {POST_URL}"]

    web = FakeWeb()
    anth = AnthropicSource(db, get=web, give_up_after_days=3)
    assert anth.fetch(NOW).degraded == []
    assert web.requested == [SITEMAP_URL]  # no longer retried
    store = Store(db)
    assert POST_URL in store.known_anthropic_urls()
    store.close()


def test_many_failed_runs_within_n_days_do_not_give_up_a_url(tmp_path):
    """Dry runs during a short outage must not drop a new post for good."""
    db = tmp_path / "state.db"
    source(db, FakeWeb(sitemap=without(SITEMAP, POST_URL))).fetch(NOW - timedelta(days=1))
    for minutes in (50, 40, 30, 20, 10):
        with pytest.raises(RuntimeError, match="no new page loaded"):
            AnthropicSource(db, get=FakeWeb(), give_up_after_days=3).fetch(NOW - timedelta(minutes=minutes))

    anth = AnthropicSource(db, get=FakeWeb(pages={POST_URL: POST_PAGE}), give_up_after_days=3)
    assert [i.url for i in anth.parse(anth.fetch(NOW))] == [POST_URL]


def test_a_flood_forgets_earlier_fetch_failures_of_the_urls_it_records(tmp_path):
    db = tmp_path / "state.db"
    source(db, FakeWeb(sitemap=without(SITEMAP, POST_URL))).fetch(NOW - timedelta(days=10))
    with pytest.raises(RuntimeError):
        source(db, FakeWeb()).fetch(NOW - timedelta(days=5))  # POST_URL fails: a failure row
    with pytest.raises(SourceSkipped):
        AnthropicSource(db, get=FakeWeb(), max_new_pages=0).fetch(NOW - timedelta(days=4))  # flood records it

    store = Store(db)
    assert store.anthropic_fetch_failures() == {}
    store.close()


def test_a_database_with_the_old_failure_count_table_is_upgraded(tmp_path):
    db = tmp_path / "state.db"
    source(db, FakeWeb(sitemap=without(SITEMAP, POST_URL))).fetch(NOW - timedelta(days=1))
    conn = sqlite3.connect(db)
    conn.execute("CREATE TABLE anthropic_fetch_failures (url TEXT PRIMARY KEY, failures INTEGER NOT NULL)")
    conn.execute("INSERT INTO anthropic_fetch_failures VALUES (?, 99)", (POST_URL,))
    conn.commit()
    conn.close()

    with pytest.raises(RuntimeError, match="no new page loaded"):  # a count of 99 no longer gives up
        source(db, FakeWeb()).fetch(NOW)
    anth = source(db, FakeWeb(pages={POST_URL: POST_PAGE}))
    assert [i.url for i in anth.parse(anth.fetch(NOW + timedelta(hours=1)))] == [POST_URL]


def test_a_url_that_loads_after_failing_is_emitted(tmp_path):
    db = tmp_path / "state.db"
    source(db, FakeWeb(sitemap=without(SITEMAP, POST_URL))).fetch(NOW - timedelta(days=1))
    for hours in (3, 2):
        with pytest.raises(RuntimeError):
            source(db, FakeWeb()).fetch(NOW - timedelta(hours=hours))

    anth = source(db, FakeWeb(pages={POST_URL: POST_PAGE}))
    assert [i.url for i in anth.parse(anth.fetch(NOW))] == [POST_URL]


def test_create_reads_give_up_after_days(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text("[sources.anthropic]\ngive_up_after_days = 5\n", encoding="utf-8")
    config = load_config(path, env_file=None)

    assert anthropic.create(config.sources["anthropic"], config).give_up_after_days == 5
    assert AnthropicSource(Path("unused.db")).give_up_after_days == 3
    assert load_config(REPO / "config.toml", env_file=None).sources["anthropic"]["give_up_after_days"] == 3


def test_a_database_with_the_old_two_column_table_is_upgraded(tmp_path):
    db = tmp_path / "state.db"
    conn = sqlite3.connect(db)
    conn.execute("CREATE TABLE known_anthropic_urls (url TEXT PRIMARY KEY, first_seen TEXT NOT NULL)")
    conn.executemany(
        "INSERT INTO known_anthropic_urls VALUES (?, ?)",
        [(u, (NOW - timedelta(hours=2)).isoformat()) for u in post_urls(without(SITEMAP, POST_URL))],
    )
    conn.commit()
    conn.close()

    anth = source(db, FakeWeb(pages={POST_URL: POST_PAGE}))
    # Old rows have no title, so they are not re-emitted; the new post is.
    assert [i.url for i in anth.parse(anth.fetch(NOW))] == [POST_URL]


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
    assert created.window_hours == config.window_hours
    assert not (tmp_path / "state" / "x.db").exists()
