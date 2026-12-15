"""Reddit Source: parse seam against a listing fixture, plus create/fetch without network.

The fixture is hand-built in the shape of ``oauth.reddit.com/r/<sub>/top?t=day``
responses (Reddit is not reachable from the dev machine): one Listing per subreddit.
"""

import base64
import json
from datetime import UTC, datetime
from pathlib import Path

import httpx
import pytest

from ai_news.config import load_config
from ai_news.sources import SourceSkipped, load_sources
from ai_news.sources.reddit import NAME, Reddit, create
from tests.conftest import NOW

FIXTURE = Path(__file__).parent.parent / "fixtures" / "reddit_top_day.json"
REPO = Path(__file__).parent.parent.parent


@pytest.fixture
def raw() -> list:
    return json.loads(FIXTURE.read_text(encoding="utf-8"))


def parse(raw):
    return Reddit(client_id="id", client_secret="secret", subreddits=["LocalLLaMA", "ClaudeAI"]).parse(raw)


def by_permalink(items, permalink):
    return next(i for i in items if i.discussion_url == "https://www.reddit.com" + permalink)


def test_link_post_becomes_an_item_pointing_at_the_outbound_url(raw):
    item = by_permalink(parse(raw), "/r/LocalLLaMA/comments/1hdq2kx/qwen4_32b_released_under_apache_2_0_beat/")

    assert item.source == "Reddit"
    assert item.title == "Qwen4-32B released under Apache 2.0, beats Llama 5 70B on most benchmarks"
    assert item.url == "https://qwenlm.github.io/blog/qwen4/"
    assert item.published == datetime(2026, 12, 14, 4, 0, tzinfo=UTC)
    assert item.engagement == 1874
    assert item.summary is None


def test_self_post_links_to_its_permalink_with_a_selftext_snippet_as_summary(raw):
    permalink = "/r/LocalLLaMA/comments/1hdr8ve/whats_your_local_coding_agent_setup_in_d/"
    item = by_permalink(parse(raw), permalink)

    assert item.url == "https://www.reddit.com" + permalink
    assert item.engagement == 642
    assert item.summary is not None
    assert item.summary.startswith(
        "I've been running a 32B coder model on two used 3090s with llama.cpp and an MCP-based agent loop"
    )
    assert "\n" not in item.summary
    assert len(item.summary) <= 300
    assert item.summary.endswith("…")


def test_self_post_without_text_has_no_summary(raw):
    item = by_permalink(parse(raw), "/r/ClaudeAI/comments/1hdt3mm/claude_just_refactored_my_whole_test_sui/")

    assert item.summary is None


def test_every_subreddit_and_crosspost_counts_as_the_single_reddit_source(raw):
    items = parse(raw)
    crosspost = by_permalink(items, "/r/ClaudeAI/comments/1hdu7pq/qwen4_32b_released_under_apache_2_0_beat/")

    assert len(items) == 6
    assert {i.source for i in items} == {"Reddit"}
    assert crosspost.url == "https://qwenlm.github.io/blog/qwen4/"


def test_name_matches_the_authority_key_in_the_shipped_config():
    config = load_config(REPO / "config.toml", env_file=None)

    assert config.pipeline.authority[NAME] == 1


def a_config(tmp_path, monkeypatch, env: str = "", sources_toml: str = "[sources.reddit]\n"):
    monkeypatch.delenv("REDDIT_CLIENT_ID", raising=False)
    monkeypatch.delenv("REDDIT_CLIENT_SECRET", raising=False)
    (tmp_path / ".env").write_text(env, encoding="utf-8")
    (tmp_path / "config.toml").write_text(sources_toml, encoding="utf-8")
    return load_config(tmp_path / "config.toml", env_file=tmp_path / ".env")


@pytest.mark.parametrize("env", ["", "REDDIT_CLIENT_ID=abc\n", "REDDIT_CLIENT_SECRET=xyz\n"])
def test_missing_credentials_skip_the_source(tmp_path, monkeypatch, env):
    config = a_config(tmp_path, monkeypatch, env)

    with pytest.raises(SourceSkipped, match="no credentials"):
        create(config.sources["reddit"], config)


def test_shipped_config_lists_reddit_as_skipped_without_credentials(monkeypatch):
    monkeypatch.delenv("REDDIT_CLIENT_ID", raising=False)
    monkeypatch.delenv("REDDIT_CLIENT_SECRET", raising=False)

    loaded = load_sources(load_config(REPO / "config.toml", env_file=None))

    assert "Reddit (no credentials)" in loaded.skipped
    assert "Reddit" not in loaded.failed


def test_subreddits_come_from_config(tmp_path, monkeypatch):
    config = a_config(
        tmp_path,
        monkeypatch,
        "REDDIT_CLIENT_ID=abc\nREDDIT_CLIENT_SECRET=xyz\n",
        '[sources.reddit]\nsubreddits = ["LocalLLaMA", "ClaudeAI"]\n',
    )

    reddit = create(config.sources["reddit"], config)

    assert reddit.subreddits == ["LocalLLaMA", "ClaudeAI"]


def test_fetch_gets_an_app_only_token_then_top_of_the_day_per_subreddit(raw):
    requests: list[httpx.Request] = []
    listings = {"LocalLLaMA": raw[0], "ClaudeAI": raw[1]}

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if request.url.host == "www.reddit.com":
            return httpx.Response(200, json={"access_token": "tok", "token_type": "bearer", "expires_in": 86400})
        return httpx.Response(200, json=listings[request.url.path.split("/")[2]])

    reddit = Reddit(
        client_id="abc",
        client_secret="xyz",
        subreddits=["LocalLLaMA", "ClaudeAI"],
        transport=httpx.MockTransport(handler),
    )
    items = reddit.parse(reddit.fetch(NOW))

    token, *tops = requests
    assert (token.method, str(token.url)) == ("POST", "https://www.reddit.com/api/v1/access_token")
    assert token.headers["Authorization"] == "Basic " + base64.b64encode(b"abc:xyz").decode()
    assert token.content == b"grant_type=client_credentials"
    assert [(r.url.host, r.url.path, r.url.params["t"]) for r in tops] == [
        ("oauth.reddit.com", "/r/LocalLLaMA/top", "day"),
        ("oauth.reddit.com", "/r/ClaudeAI/top", "day"),
    ]
    assert all(r.headers["Authorization"] == "Bearer tok" for r in tops)
    assert all("ai-news" in r.headers["User-Agent"] for r in requests)
    assert len(items) == 6
