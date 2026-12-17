"""Parse seam for the coding-agent RSS Sources (Latent Space, Cursor, GitHub Copilot), against saved real feeds.

The fixtures are real responses fetched with the RSS reader's user agent, with the unread
``<content:encoded>`` bodies cut out (every entry kept).
"""

from datetime import UTC, datetime
from pathlib import Path

from ai_news.config import load_config
from ai_news.sources import cursor, github_copilot, latent_space
from ai_news.sources._rss import Feed

REPO = Path(__file__).parent.parent.parent
FIXTURES = REPO / "tests" / "fixtures"
CONFIG = load_config(REPO / "config.toml", env_file=None)
LONG_AGO = datetime(2000, 1, 1, tzinfo=UTC)


def feed(name: str, since: datetime = LONG_AGO) -> Feed:
    return Feed(xml=(FIXTURES / name).read_bytes(), since=since)


def by_title(items, title):
    return next(i for i in items if i.title == title)


def test_latent_space_items_carry_title_link_published_time_and_description():
    items = latent_space.create({}, CONFIG).parse(feed("latent_space_rss.xml"))

    item = by_title(items, "How Harbor Became the Standard for AI Agent Evals — Alex Shaw, Manifest")
    assert item.source == "Latent Space"
    assert item.url == "https://latent.space/p/harbor/"
    assert item.published == datetime(2026, 12, 15, 21, 51, 3, tzinfo=UTC)
    assert item.summary == (
        "How did the team behind Terminal-Bench end up building the standard for AI agent evals? "
        "When we went to a Harbor meetup in February, it was standing room only. "
        "At NeurIPS, Xiangning Lin, a Har..."
    )
    assert len(items) == 20


def test_latent_space_feed_is_cut_to_the_window():
    since = datetime(2026, 12, 15, 12, 0, tzinfo=UTC)

    items = latent_space.create({}, CONFIG).parse(feed("latent_space_rss.xml", since=since))

    assert [i.url for i in items] == [
        "https://latent.space/p/ainews-gemini-titanium-frontier-blue-red-team-cybersecurity/",
        "https://latent.space/p/dyno/",
        "https://latent.space/p/ainews-template-substack-style-bd107cc9b44bc123/",
        "https://latent.space/p/harbor/",
    ]


def test_cursor_items_are_dated_midnight_gmt_on_their_day():
    items = cursor.create({}, CONFIG).parse(feed("cursor_changelog_rss.xml"))

    item = by_title(items, "Agent SDK")
    assert item.source == "Cursor changelog"
    assert item.url == "https://cursor.com/changelog/agent-sdk"
    assert item.published == datetime(2026, 10, 20, 0, 0, tzinfo=UTC)
    assert item.summary == (
        "Define an agent as a folder of code, test it with evals, and deploy it to Cursor or your own infrastructure."
    )
    assert len(items) == 50


def test_cursor_feed_is_cut_to_the_window():
    since = datetime(2026, 11, 6, 0, 0, tzinfo=UTC)

    items = cursor.create({}, CONFIG).parse(feed("cursor_changelog_rss.xml", since=since))

    assert [i.title for i in items] == ["Multiplayer Agents Everywhere you Work", "Voice Chat with Agents"]


def test_github_copilot_summary_is_plain_text_without_the_wordpress_footer():
    items = github_copilot.create({}, CONFIG).parse(feed("github_copilot_changelog_rss.xml"))

    item = by_title(items, "MCP Apps in the GitHub Copilot app")
    assert item.source == "GitHub Copilot changelog"
    assert item.url == "https://blog.github.com/changelog/2026-12-16-mcp-apps-in-ghcp-app-public-preview/"
    assert item.published == datetime(2026, 12, 16, 16, 50, 8, tzinfo=UTC)
    assert item.summary == (
        "You can now use interactive Model Context Protocol (MCP) Apps in the GitHub Copilot app in public preview."
    )
    assert len(items) == 10


def test_github_copilot_feed_is_cut_to_the_window():
    since = datetime(2026, 12, 16, 16, 0, tzinfo=UTC)

    items = github_copilot.create({}, CONFIG).parse(feed("github_copilot_changelog_rss.xml", since=since))

    assert [i.title for i in items] == [
        "GitHub Copilot is now generally available in Xcode",
        "GitHub CLI: Expiring tokens by default for new sign-ins",
        "Enterprise teams now support up to 15,000 members",
        "Assign code scanning alerts to agentic autofix via REST API",
        "MCP Apps in the GitHub Copilot app",
        "New IP ranges for GitHub Enterprise Importer",
    ]


def test_coding_agent_source_names_match_their_authority_keys_exactly():
    authority = CONFIG.pipeline.authority

    assert (authority[latent_space.NAME], authority[cursor.NAME], authority[github_copilot.NAME]) == (2, 2, 2)
