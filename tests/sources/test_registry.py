"""Source registry: load_sources builds Sources from config; fetch_all isolates them."""

import sys
import types
from pathlib import Path

import pytest

from ai_news.config import load_config
from ai_news.sources import SourceSkipped, fetch_all, load_sources
from ai_news.sources.github_trending import GitHubTrending
from ai_news.sources.hackernews import HackerNews
from tests.conftest import NOW

REPO = Path(__file__).parent.parent.parent


def a_config(tmp_path, sources_toml):
    path = tmp_path / "config.toml"
    path.write_text(f'ai_keywords = ["AI"]\n{sources_toml}', encoding="utf-8")
    return load_config(path, env_file=None)


@pytest.fixture
def fake_module(monkeypatch):
    """Install a Source module ``ai_news.sources.fake`` whose create() is given."""

    def install(create, name="Fake Source"):
        module = types.ModuleType("ai_news.sources.fake")
        module.NAME = name  # type: ignore[attr-defined]
        module.create = create  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "ai_news.sources.fake", module)

    return install


def test_shipped_config_loads_its_sources_without_fetching():
    loaded = load_sources(load_config(REPO / "config.toml", env_file=None))

    assert HackerNews in [type(s) for s in loaded.sources]
    assert GitHubTrending in [type(s) for s in loaded.sources]
    assert loaded.failed == []
    assert loaded.skipped == []


def test_unknown_source_key_is_recorded_as_failed(tmp_path):
    loaded = load_sources(a_config(tmp_path, "[sources.nope]\nenabled = true\n"))

    assert loaded.sources == []
    assert loaded.failed == ["nope"]


def test_disabled_source_is_not_loaded_and_not_reported(tmp_path):
    loaded = load_sources(a_config(tmp_path, "[sources.hackernews]\nenabled = false\n"))

    assert (loaded.sources, loaded.failed, loaded.skipped) == ([], [], [])


def test_create_failure_is_recorded_under_the_source_display_name(tmp_path, fake_module):
    def create(settings, config):
        raise RuntimeError("bad settings")

    fake_module(create)
    loaded = load_sources(a_config(tmp_path, "[sources.fake]\n"))

    assert loaded.failed == ["Fake Source"]


def test_source_raising_skipped_from_create_is_listed_with_its_reason(tmp_path, fake_module):
    def create(settings, config):
        raise SourceSkipped("no credentials")

    fake_module(create, name="Reddit")
    loaded = load_sources(a_config(tmp_path, "[sources.fake]\n"))

    assert loaded.sources == []
    assert loaded.failed == []
    assert loaded.skipped == ["Reddit (no credentials)"]


class StubSource:
    def __init__(self, name, error):
        self.name = name
        self.error = error

    def fetch(self, now):
        raise self.error

    def parse(self, raw):
        return []


def test_fetch_all_separates_skipped_from_failed_sources():
    result = fetch_all([StubSource("Reddit", SourceSkipped("rate limited")), StubSource("DeepMind", OSError())], NOW)

    assert result.skipped == ["Reddit (rate limited)"]
    assert result.failed == ["DeepMind"]
