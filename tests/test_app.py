"""The run: fetch every Source in isolation -> build_digest -> render -> write (dry run)."""

from pathlib import Path

from ai_news.app import run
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
