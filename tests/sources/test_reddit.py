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
    return Reddit(
        client_id="id", client_secret="secret", subreddits=["LocalLLaMA", "ClaudeAI"], user_agent="test"
    ).parse(raw)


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

    assert len(items) == 10
    assert {i.source for i in items} == {"Reddit"}
    assert crosspost.url == "https://qwenlm.github.io/blog/qwen4/"


def test_raw_json_text_and_urls_come_through_unchanged(raw):
    item = by_permalink(parse(raw), "/r/ClaudeAI/comments/1hdw5kc/qa_with_dario_claude_6_agents_safety/")

    assert item.title == "Q&A with Dario: Claude 6 <agents> & safety"
    assert item.url == "https://www.youtube.com/watch?v=dQw4w9WgXcQ&t=60"


def test_a_literal_entity_in_a_title_is_not_decoded_again(raw):
    item = by_permalink(parse(raw), "/r/LocalLLaMA/comments/1hdy2ee/how_reddit_encodes_amp_in_old_api_respon/")

    assert item.title == 'How Reddit encodes "&amp;" in old API responses'
    assert item.summary == 'Without raw_json=1 every "&" arrives as "&amp;". Watch out when you parse titles.'


def test_url_query_parameters_that_look_like_entity_names_are_left_alone(raw):
    item = by_permalink(parse(raw), "/r/LocalLLaMA/comments/1hdz4ff/regional_pricing_for_open_weight_model_a/")

    assert item.url == "https://ex.com/a?id=1&region=us&copy=2&para=3"


def test_crosspost_of_a_self_post_links_to_the_absolute_parent_permalink(raw):
    item = by_permalink(parse(raw), "/r/ClaudeAI/comments/1hdx9rt/whats_your_local_coding_agent_setup_in_d/")

    assert item.url == "https://www.reddit.com/r/LocalLLaMA/comments/1hdr8ve/whats_your_local_coding_agent_setup_in_d/"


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
        '[sources.reddit]\nsubreddits = ["LocalLLaMA", "ClaudeAI"]\nuser_agent = "python:x:1 (by /u/me)"\n',
    )

    reddit = create(config.sources["reddit"], config)

    assert reddit.subreddits == ["LocalLLaMA", "ClaudeAI"]
    assert reddit.user_agent == "python:x:1 (by /u/me)"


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
        user_agent="python:ai-news-digest:0.1 (by /u/someone)",
        transport=httpx.MockTransport(handler),
    )
    items = reddit.parse(reddit.fetch(NOW))

    token, *tops = requests
    assert (token.method, str(token.url)) == ("POST", "https://www.reddit.com/api/v1/access_token")
    assert token.headers["Authorization"] == "Basic " + base64.b64encode(b"abc:xyz").decode()
    assert token.content == b"grant_type=client_credentials"
    assert [(r.url.host, r.url.path, r.url.params["t"], r.url.params["raw_json"]) for r in tops] == [
        ("oauth.reddit.com", "/r/LocalLLaMA/top", "day", "1"),
        ("oauth.reddit.com", "/r/ClaudeAI/top", "day", "1"),
    ]
    assert all(r.headers["Authorization"] == "Bearer tok" for r in tops)
    assert all("ai-news" in r.headers["User-Agent"] for r in requests)
    assert len(items) == 10


def a_reddit(handler, subreddits):
    return Reddit(
        client_id="abc",
        client_secret="xyz",
        subreddits=subreddits,
        user_agent="python:ai-news-test:0.1",
        transport=httpx.MockTransport(handler),
    )


def token_or(listing_for):
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "www.reddit.com":
            return httpx.Response(200, json={"access_token": "tok", "token_type": "bearer"})
        return listing_for(request.url.path.split("/")[2])

    return handler


def test_an_unreachable_subreddit_is_skipped_and_the_rest_still_fetched(raw, caplog):
    def listing_for(subreddit):
        if subreddit == "PrivateSub":
            return httpx.Response(403, json={"reason": "private", "error": 403})
        return httpx.Response(200, json=raw[0])

    reddit = a_reddit(token_or(listing_for), ["PrivateSub", "LocalLLaMA"])
    items = reddit.parse(reddit.fetch(NOW))

    assert len(items) == 5
    assert any("PrivateSub" in r.getMessage() for r in caplog.records)


def test_fetch_fails_when_every_subreddit_fails():
    reddit = a_reddit(token_or(lambda subreddit: httpx.Response(404)), ["Gone", "AlsoGone"])

    with pytest.raises(httpx.HTTPStatusError):
        reddit.fetch(NOW)


def times_out(request: httpx.Request) -> httpx.Response:
    raise httpx.ReadTimeout("timed out", request=request)


def not_json(request: httpx.Request) -> httpx.Response:
    return httpx.Response(200, text="<html>Our CDN is down</html>")


@pytest.mark.parametrize("failure", [times_out, not_json])
def test_a_subreddit_that_times_out_or_returns_non_json_is_skipped(raw, failure):
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "www.reddit.com":
            return httpx.Response(200, json={"access_token": "tok", "token_type": "bearer"})
        if "/r/Flaky/" in request.url.path:
            return failure(request)
        return httpx.Response(200, json=raw[0])

    reddit = a_reddit(handler, ["Flaky", "LocalLLaMA"])

    assert len(reddit.parse(reddit.fetch(NOW))) == 5
    with pytest.raises((httpx.TransportError, ValueError)):
        a_reddit(handler, ["Flaky"]).fetch(NOW)


def test_create_with_credentials_but_no_subreddits_says_what_is_missing(tmp_path, monkeypatch):
    config = a_config(tmp_path, monkeypatch, "REDDIT_CLIENT_ID=abc\nREDDIT_CLIENT_SECRET=xyz\n")

    with pytest.raises(ValueError, match=r"\[sources\.reddit\].*subreddits"):
        create(config.sources["reddit"], config)
