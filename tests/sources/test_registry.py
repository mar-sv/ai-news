"""Source registry: load_sources builds Sources from config; fetch_all isolates them."""

import sys
import types
from dataclasses import replace
from datetime import datetime
from pathlib import Path

import pytest

from ai_news.config import load_config
from ai_news.sources import SourceSkipped, fetch_all, load_sources
from tests.conftest import NOW, make_item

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


def test_shipped_config_loads_every_source_without_fetching(monkeypatch):
    monkeypatch.delenv("REDDIT_CLIENT_ID", raising=False)
    monkeypatch.delenv("REDDIT_CLIENT_SECRET", raising=False)
    loaded = load_sources(load_config(REPO / "config.toml", env_file=None))

    assert [s.name for s in loaded.sources] == [
        "Hacker News",
        "Anthropic",
        "OpenAI",
        "DeepMind",
        "Meta",
        "Latent Space",
        "Cursor changelog",
        "GitHub Copilot changelog",
        "GitHub trending",
        "Claude Code releases",
        "Simon Willison",
        "HF Daily Papers",
    ]
    assert loaded.failed == []
    assert loaded.skipped == ["Reddit (no credentials)"]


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


class RawWithNotes:
    def __init__(self, items, degraded):
        self.items = items
        self.degraded = degraded


class ItemsSource:
    """Fetches the given raw result and parses it into its ``items``."""

    def __init__(self, name, raw):
        self.name = name
        self.raw = raw

    def fetch(self, now):
        return self.raw

    def parse(self, raw):
        return list(raw.items)


def test_a_degraded_note_on_the_fetch_result_is_listed_and_its_items_kept():
    item = make_item(source="Anthropic")
    result = fetch_all(
        [ItemsSource("Anthropic", RawWithNotes([item], ["sitemap flood: 60 new URLs recorded unfetched"]))], NOW
    )

    assert result.degraded == ["Anthropic (sitemap flood: 60 new URLs recorded unfetched)"]
    assert result.items == [item]
    assert result.failed == [] and result.skipped == []


def test_an_item_without_a_time_zone_fails_its_source_and_the_run_goes_on():
    naive = replace(make_item(source="HF Daily Papers"), published=datetime(2026, 12, 15, 5, 0))
    good = make_item(source="Hacker News")

    result = fetch_all(
        [
            ItemsSource("HF Daily Papers", RawWithNotes([naive], [])),
            ItemsSource("Hacker News", RawWithNotes([good], [])),
        ],
        NOW,
    )

    assert result.failed == ["HF Daily Papers"]
    assert result.items == [good]


def test_enabled_source_without_an_authority_entry_logs_a_warning(tmp_path, fake_module, caplog):
    fake_module(lambda settings, config: StubSource("Fake Source", OSError()))

    loaded = load_sources(a_config(tmp_path, '[authority]\n"Hacker News" = 1\n\n[sources.fake]\n'))

    assert len(loaded.sources) == 1
    assert any(r.levelname == "WARNING" and "Fake Source" in r.getMessage() for r in caplog.records)


def test_source_with_an_authority_entry_logs_no_warning(tmp_path, fake_module, caplog):
    fake_module(lambda settings, config: StubSource("Fake Source", OSError()))

    load_sources(a_config(tmp_path, '[authority]\n"Fake Source" = 2\n\n[sources.fake]\n'))

    assert not [r for r in caplog.records if r.levelname == "WARNING"]


def test_source_that_is_not_created_logs_no_authority_warning(tmp_path, fake_module, caplog):
    def create(settings, config):
        raise SourceSkipped("no credentials")

    fake_module(create)

    load_sources(a_config(tmp_path, '[authority]\n"Hacker News" = 1\n\n[sources.fake]\n'))

    assert not [r for r in caplog.records if r.levelname == "WARNING"]
