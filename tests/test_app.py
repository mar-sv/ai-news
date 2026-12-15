"""The run: fetch every Source in isolation -> build_digest -> render -> write (dry run)."""

from pathlib import Path

import pytest

from ai_news.anthropic_llm import AnthropicLLM
from ai_news.app import create_llm, run
from ai_news.config import load_config
from ai_news.sources import SourceSkipped
from tests.conftest import NOW, make_item

REPO = Path(__file__).parent.parent


class FakeSource:
    def __init__(self, name, items=None, error=None):
        self.name = name
        self.items = items or []
        self.error = error

    def fetch(self, now):
        if self.error:
            raise self.error
        return self.items

    def parse(self, raw):
        return list(raw)


def a_config(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text(
        """
window_hours = 36
ai_keywords = ["AI"]
[paths]
output_dir = "out"
database = "data/state.db"
""",
        encoding="utf-8",
    )
    return load_config(path, env_file=None)


def test_dry_run_writes_the_digest_html_and_a_failing_source_does_not_stop_it(tmp_path):
    config = a_config(tmp_path)
    sources = [
        FakeSource("Reddit", error=RuntimeError("503")),
        FakeSource("Hacker News", [make_item(title="Claude 9 released", url="https://example.com/c9")]),
    ]

    result = run(config, NOW, dry_run=True, sources=sources)

    assert result.output_path == tmp_path / "out" / "digest-2026-12-15.html"
    assert result.output_path is not None
    html = result.output_path.read_text(encoding="utf-8")
    assert "Claude 9 released" in html
    assert "Failed Sources: Reddit" in html
    assert result.digest.footer.failed_sources == ["Reddit"]
    assert not result.sent


def test_shipped_config_holds_the_spec_defaults():
    config = load_config(REPO / "config.toml", env_file=None)

    assert config.window_hours == 36
    assert config.pipeline.candidate_count == 30
    assert config.pipeline.pick_count == 7
    assert config.pipeline.authority_of("OpenAI") == 3
    assert config.pipeline.authority_of("Meta") == 2
    assert config.pipeline.authority_of("HF Daily Papers") == 1.5
    assert config.pipeline.authority_of("Hacker News") == 1
    assert "LLM" in config.ai_keywords
    assert config.sources["hackernews"]["min_points"] == 50


def test_secrets_come_from_the_environment_and_dotenv(tmp_path, monkeypatch):
    env = tmp_path / ".env"
    env.write_text("ANTHROPIC_API_KEY=from-dotenv\nSMTP_USER=from-dotenv\n", encoding="utf-8")
    monkeypatch.setenv("SMTP_USER", "from-env")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)

    config = load_config(REPO / "config.toml", env_file=env)

    assert config.secret("ANTHROPIC_API_KEY") == "from-dotenv"
    assert config.secret("SMTP_USER") == "from-env"
    assert config.secret("REDDIT_CLIENT_ID") is None


def test_a_skipped_source_is_listed_in_the_footer_apart_from_failed_ones(tmp_path):
    config = a_config(tmp_path)
    sources = [FakeSource("Reddit", error=SourceSkipped("no credentials")), FakeSource("Hacker News")]

    result = run(config, NOW, dry_run=True, sources=sources)

    assert result.digest.footer.skipped_sources == ["Reddit (no credentials)"]
    assert result.digest.footer.failed_sources == []
    assert "Skipped Sources: Reddit (no credentials)" in result.html


def test_authority_comes_only_from_config(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text('[authority]\n"Hacker News" = 2\n', encoding="utf-8")

    config = load_config(path, env_file=None)

    assert config.pipeline.authority == {"Hacker News": 2}
    assert config.pipeline.authority_of("OpenAI") == 1.0  # unlisted Source: the default


def test_shipped_config_names_the_model_and_loads_the_profile_verbatim():
    config = load_config(REPO / "config.toml", env_file=None)

    assert config.llm_model == "claude-sonnet-5-5"
    assert config.pipeline.profile == (REPO / "profile.md").read_text(encoding="utf-8")
    assert "open-weight" in config.pipeline.profile.lower()


def test_a_missing_profile_file_fails_loudly(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text('[llm]\nprofile = "nope.md"\n', encoding="utf-8")

    with pytest.raises(FileNotFoundError):
        load_config(path, env_file=None)


def test_the_llm_is_claude_only_when_an_api_key_is_set(tmp_path, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    assert create_llm(load_config(REPO / "config.toml", env_file=None)) is None

    env = tmp_path / ".env"
    env.write_text("ANTHROPIC_API_KEY=sk-test\n", encoding="utf-8")
    llm = create_llm(load_config(REPO / "config.toml", env_file=env))  # builds a client; makes no call

    assert isinstance(llm, AnthropicLLM)
    assert llm.model == "claude-sonnet-5-5"


def test_run_uses_the_given_llm(tmp_path):
    config = a_config(tmp_path)
    items = [make_item(title="Claude 9 released", url="https://example.com/c9")]

    class OneBigPick:
        def complete(self, system, prompt, schema):
            return '{"picks": [{"story_id": "s1", "headline": "Claude 9", "blurb": "Matters.", "big": true}]}'

    result = run(config, NOW, dry_run=True, sources=[FakeSource("Hacker News", items)], llm=OneBigPick())

    assert [p.headline for p in result.digest.big_stories] == ["Claude 9"]
    assert "Big Story" in result.html and "Matters." in result.html


def test_shipped_config_sets_the_similarity_threshold():
    config = load_config(REPO / "config.toml", env_file=None)

    assert config.pipeline.similarity_threshold == 0.85


class FixedEmbedder:
    def __init__(self, vectors):
        self.vectors = vectors

    def embed(self, texts):
        return [self.vectors[t.split("\n")[0]] for t in texts]


def test_debug_clusters_writes_each_story_with_its_items_sources_and_similarities(tmp_path):
    config = a_config(tmp_path)
    sources = [
        FakeSource("Hacker News", [make_item(source="Hacker News", title="Claude 9 is out", url="https://a.com/1")]),
        FakeSource("Reddit", [make_item(source="Reddit", title="Anthropic ships Claude 9", url="https://b.com/2")]),
    ]
    embedder = FixedEmbedder({"Claude 9 is out": [1.0, 0.0], "Anthropic ships Claude 9": [0.96, 0.28]})

    result = run(config, NOW, dry_run=True, sources=sources, embedder=embedder, debug_clusters=True)

    assert result.clusters_path == tmp_path / "out" / "clusters-2026-12-15.txt"
    assert result.clusters_path is not None
    text = result.clusters_path.read_text(encoding="utf-8")
    assert "Claude 9 is out" in text
    assert "Anthropic ships Claude 9" in text
    assert "Hacker News" in text and "Reddit" in text
    assert "0.99" in text  # each Item's cosine to the Story's mean vector


def test_without_debug_clusters_no_cluster_dump_is_written(tmp_path):
    config = a_config(tmp_path)

    result = run(config, NOW, dry_run=True, sources=[FakeSource("Hacker News", [make_item()])])

    assert result.clusters_path is None
