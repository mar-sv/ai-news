"""Contract every Source honours (ADR-0003): a changed format raises instead of going quiet.

Each Source module needs a case in DRIFT below. A new Source without one fails
``test_every_source_has_a_drift_case``, so the rule can't be skipped by accident.
"""

import importlib
import pkgutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

import ai_news.sources as sources_pkg
from ai_news.config import load_config
from ai_news.sources import anthropic
from ai_news.sources._rss import Feed
from ai_news.sources.github_trending import TrendingPage
from tests.conftest import NOW

REPO = Path(__file__).parent.parent.parent

ATOM = Feed(xml=b"<feed xmlns='http://www.w3.org/2005/Atom'><entry/></feed>", since=NOW)
RSS = Feed(xml=b"<rss version='2.0'><channel><item><title>Post</title></item></channel></rss>", since=NOW)

# Source module key -> how to feed it a document whose format has changed.
# Most Sources check structure in ``parse``; Anthropic checks it on the sitemap in ``fetch``.
DRIFT: dict[str, Callable[[Any], object]] = {
    "hackernews": lambda s: s.parse({"results": []}),
    "reddit": lambda s: s.parse([{"kind": "Listing", "payload": {}}]),
    "openai": lambda s: s.parse(ATOM),
    "deepmind": lambda s: s.parse(ATOM),
    "meta": lambda s: s.parse(ATOM),
    "latent_space": lambda s: s.parse(ATOM),
    "cursor": lambda s: s.parse(ATOM),
    "github_copilot": lambda s: s.parse(ATOM),
    "simon_willison": lambda s: s.parse(RSS),
    "claude_code": lambda s: s.parse(RSS),
    "github_trending": lambda s: s.parse(TrendingPage(html="<html><body><main/></body></html>", fetched_at=NOW)),
    "hf_daily_papers": lambda s: s.parse({"error": "moved"}),
    "anthropic": lambda s: anthropic.post_urls("<html><body/></html>"),
}


def source_modules() -> list[str]:
    return sorted(m.name for m in pkgutil.iter_modules(sources_pkg.__path__) if not m.name.startswith("_"))


def test_every_source_has_a_drift_case():
    assert source_modules() == sorted(DRIFT)


@pytest.mark.parametrize("key", sorted(DRIFT))
def test_changed_format_raises(key, monkeypatch):
    monkeypatch.setenv("REDDIT_CLIENT_ID", "id")
    monkeypatch.setenv("REDDIT_CLIENT_SECRET", "secret")
    config = load_config(REPO / "config.toml", env_file=None)
    source = importlib.import_module(f"ai_news.sources.{key}").create(config.sources[key], config)

    with pytest.raises(Exception):  # noqa: B017 - any exception marks the Source failed
        DRIFT[key](source)
