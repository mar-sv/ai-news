"""Parse seam for the GitHub trending Source, against a saved real trending page."""

from pathlib import Path

import pytest

from ai_news.sources.github_trending import GitHubTrending, TrendingPage
from tests.conftest import NOW

FIXTURE = Path(__file__).parent.parent / "fixtures" / "github_trending_daily.html"
KEYWORDS = ["AI", "OpenAI", "Claude", "Codex", "agentic"]


@pytest.fixture
def page() -> TrendingPage:
    return TrendingPage(html=FIXTURE.read_text(encoding="utf-8"), fetched_at=NOW)


def by_title(items, title):
    return next(i for i in items if i.title == title)


def test_parse_turns_trending_ai_repos_into_items(page):
    items = GitHubTrending(keywords=KEYWORDS).parse(page)

    item = by_title(items, "heygen-com/hyperframes")
    assert item.source == "GitHub trending"
    assert item.url == "https://github.com/heygen-com/hyperframes"
    assert item.summary is not None
    assert item.summary.startswith("Open-source AI video editor: edit your own footage")
    assert item.engagement == 3188
    assert item.published == NOW


def test_parse_drops_repos_without_an_ai_keyword(page):
    titles = {i.title for i in GitHubTrending(keywords=KEYWORDS).parse(page)}

    assert titles == {
        "heygen-com/hyperframes",
        "obra/superpowers",
        "mksglu/context-mode",
        "openai/plugins",
    }
    assert "horizon-rust/horizon" not in titles  # "Minecraft 26.3 rewritten in Rust."


def test_keyword_in_repo_name_alone_is_enough(page):
    # "A fast, native Microsoft Teams chat client." does not say "rusty"; the name does.
    items = GitHubTrending(keywords=["rusty"]).parse(page)

    assert [i.title for i in items] == ["danieldaeschle/rusty-teams"]
    assert items[0].engagement == 616


def test_description_entities_are_unescaped(page):
    item = by_title(GitHubTrending(keywords=KEYWORDS).parse(page), "obra/superpowers")

    assert item.summary == "An agentic skills framework & software development methodology that works."


def test_module_name_matches_its_authority_key():
    from ai_news.config import load_config
    from ai_news.sources import github_trending

    config = load_config(Path(__file__).parent.parent.parent / "config.toml", env_file=None)

    assert config.pipeline.authority[github_trending.NAME] == 3


@pytest.mark.parametrize(
    "html",
    [
        "<html><body><p>No trending repositories</p></body></html>",
        '<article class="Box-row"><h3><span>renamed heading</span></h3></article>',
    ],
)
def test_page_with_no_parseable_repos_is_an_error(html):
    with pytest.raises(ValueError):
        GitHubTrending(keywords=KEYWORDS).parse(TrendingPage(html=html, fetched_at=NOW))


def test_row_with_extra_classes_still_parses(page):
    html = page.html.replace('<article class="Box-row">', '<article data-x="1" class="Box-row mt-2">')

    items = GitHubTrending(keywords=KEYWORDS).parse(TrendingPage(html=html, fetched_at=NOW))

    assert len(items) == 4


def test_missing_descriptions_and_stars_are_logged(page, caplog):
    html = page.html.replace('<p class="col-9', '<div class="col-9').replace("stars today", "stars")

    GitHubTrending(keywords=["rusty"]).parse(TrendingPage(html=html, fetched_at=NOW))

    assert "description" in caplog.text
    assert "stars today" in caplog.text
