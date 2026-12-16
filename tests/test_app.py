"""The run: fetch every Source in isolation -> build_digest -> render -> write (dry run)."""

from pathlib import Path

import pytest

from ai_news import app
from ai_news.anthropic_llm import AnthropicLLM
from ai_news.app import create_llm, run
from ai_news.claude_cli_llm import ClaudeCliLLM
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


class DegradedRaw(list):
    degraded = ["sitemap flood: 60 new URLs recorded unfetched"]


def test_a_partial_source_is_listed_in_the_footer_and_record_and_still_counts_as_run(tmp_path):
    config = a_config(tmp_path)
    source = FakeSource("Anthropic", DegradedRaw([make_item(source="Anthropic", title="Claude 9 released")]))

    result = run(config, NOW, dry_run=True, sources=[source, FakeSource("Reddit", error=RuntimeError("503"))])

    assert result.output_path is not None
    html = result.output_path.read_text(encoding="utf-8")
    assert "Partial Sources: Anthropic (sitemap flood: 60 new URLs recorded unfetched)" in html
    assert "Claude 9 released" in html
    assert not result.all_sources_failed
    assert read_record(result)["degraded_sources"] == ["Anthropic (sitemap flood: 60 new URLs recorded unfetched)"]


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


def llm_config(tmp_path, llm_toml, env_text=""):
    path = tmp_path / "config.toml"
    path.write_text(f"[llm]\n{llm_toml}", encoding="utf-8")
    env = tmp_path / ".env"
    env.write_text(env_text, encoding="utf-8")
    return load_config(path, env_file=env)


def test_shipped_config_uses_the_subscription_via_claude_code():
    config = load_config(REPO / "config.toml", env_file=None)

    assert config.llm_backend == "claude-cli"


def test_claude_cli_backend_builds_a_cli_llm_with_the_oauth_token(tmp_path, monkeypatch):
    monkeypatch.setattr("ai_news.app.shutil.which", lambda cmd: f"/usr/bin/{cmd}")
    config = llm_config(tmp_path, 'backend = "claude-cli"\ncommand = "claude"\n', "CLAUDE_CODE_OAUTH_TOKEN=tok\n")

    llm = create_llm(config)

    assert isinstance(llm, ClaudeCliLLM)
    assert (llm.command, llm.model, llm.oauth_token) == ("claude", "claude-sonnet-5-5", "tok")


def test_claude_cli_backend_without_the_cli_falls_back_to_score_order(tmp_path, monkeypatch):
    monkeypatch.setattr("ai_news.app.shutil.which", lambda cmd: None)

    assert create_llm(llm_config(tmp_path, 'backend = "claude-cli"\n')) is None


def test_api_backend_is_claude_only_when_an_api_key_is_set(tmp_path, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    assert create_llm(llm_config(tmp_path, 'backend = "api"\n')) is None

    llm = create_llm(llm_config(tmp_path, 'backend = "api"\n', "ANTHROPIC_API_KEY=sk-test\n"))  # makes no call

    assert isinstance(llm, AnthropicLLM)
    assert llm.model == "claude-sonnet-5-5"


def test_unknown_llm_backend_is_a_config_error(tmp_path):
    with pytest.raises(ValueError, match="backend"):
        llm_config(tmp_path, 'backend = "gpt"\n')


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


def read_record(result):
    import json

    assert result.record_path is not None
    return json.loads(result.record_path.read_text(encoding="utf-8"))


def test_a_dry_run_writes_a_run_record_with_stories_candidates_the_llm_call_and_failed_sources(tmp_path):
    config = a_config(tmp_path)
    sources = [
        FakeSource("Reddit", error=RuntimeError("503")),
        FakeSource("Lab", error=SourceSkipped("no credentials")),
        FakeSource(
            "Hacker News",
            [
                make_item(title="Claude 9 released", url="https://example.com/c9", engagement=120),
                make_item(title="Old news", url="https://example.com/old", hours_ago=30),
            ],
        ),
    ]

    class OnePick:
        def complete(self, system, prompt, schema):
            return '{"picks": [{"story_id": "s1", "headline": "Claude 9", "blurb": "Matters.", "big": false}]}'

    result = run(config, NOW, dry_run=True, sources=sources, llm=OnePick())

    assert result.record_path is not None
    assert result.record_path.parent == tmp_path / "runs"
    assert result.record_path.name.startswith("run-2026-12-15")
    record = read_record(result)
    assert record["dry_run"] is True
    assert record["failed_sources"] == ["Reddit"]
    assert record["skipped_sources"] == ["Lab (no credentials)"]
    first, second = record["stories"]
    assert first["id"] == "s1"
    assert first["score"] > second["score"] > 0
    assert first["items"][0]["title"] == "Claude 9 released"
    assert first["items"][0]["source"] == "Hacker News"
    assert first["items"][0]["url"] == "https://example.com/c9"
    assert first["items"][0]["engagement"] == 120
    assert record["candidates"] == ["s1", "s2"]
    assert record["picks"] == [{"story_id": "s1", "headline": "Claude 9", "blurb": "Matters.", "kind": "pick"}]
    assert "Claude 9 released" in record["llm"]["request"]["prompt"]
    assert "Matters." in record["llm"]["reply"]


def test_each_run_prunes_run_records_older_than_30_days(tmp_path):
    config = a_config(tmp_path)
    runs = tmp_path / "runs"
    runs.mkdir()
    old = runs / "run-2026-11-14T060000.json"  # 31 days before NOW
    old_same_second = runs / "run-2026-11-14T060000-2.json"
    recent = runs / "run-2026-11-16T060000.json"  # 29 days before NOW
    unrelated = runs / "notes.json"
    for path in (old, old_same_second, recent, unrelated):
        path.write_text("{}", encoding="utf-8")

    result = run(config, NOW, dry_run=True, sources=[FakeSource("Hacker News", [make_item()])])

    assert not old.exists() and not old_same_second.exists()
    assert recent.exists() and unrelated.exists()
    assert result.record_path is not None and result.record_path.exists()


def test_two_runs_on_one_day_keep_both_records(tmp_path):
    from datetime import timedelta

    config = a_config(tmp_path)
    first = run(config, NOW, dry_run=True, sources=[FakeSource("Hacker News", [make_item()])])
    second = run(config, NOW + timedelta(minutes=5), dry_run=True, sources=[FakeSource("Hacker News", [make_item()])])

    assert first.record_path != second.record_path
    assert first.record_path is not None and first.record_path.exists()


@pytest.mark.parametrize(
    ("sources", "all_failed"),
    [
        ([FakeSource("Reddit", error=RuntimeError("503")), FakeSource("HN", error=RuntimeError("timeout"))], True),
        (
            [FakeSource("Reddit", error=SourceSkipped("no credentials")), FakeSource("HN", error=RuntimeError("x"))],
            True,
        ),
        ([FakeSource("Reddit", error=RuntimeError("503")), FakeSource("HN")], False),  # HN ran, even with no Items
        ([FakeSource("Reddit", error=SourceSkipped("no credentials"))], False),  # skipped is not failed
    ],
    ids=["all-failed", "failed-and-skipped", "one-ran", "all-skipped"],
)
def test_the_run_is_flagged_all_sources_failed_only_when_no_source_ran_and_one_failed(tmp_path, sources, all_failed):
    result = run(a_config(tmp_path), NOW, dry_run=True, sources=sources)

    assert result.all_sources_failed is all_failed
    assert read_record(result)["all_sources_failed"] is all_failed  # the record is still written
    assert result.output_path is not None  # and so is the Digest


def test_a_source_that_fails_to_load_counts_as_failed(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text("[sources.no_such_source]\nenabled = true\n", encoding="utf-8")

    result = run(load_config(path, env_file=None), NOW, dry_run=True)

    assert result.digest.footer.failed_sources == ["no_such_source"]
    assert result.all_sources_failed


def test_the_run_record_holds_no_secrets(tmp_path):
    (tmp_path / "config.toml").write_text('[paths]\nruns_dir = "records"\n', encoding="utf-8")
    env = tmp_path / ".env"
    env.write_text("ANTHROPIC_API_KEY=sk-secret-123\nSMTP_PASSWORD=hunter2-secret\n", encoding="utf-8")
    config = load_config(tmp_path / "config.toml", env_file=env)

    class Echo:
        def complete(self, system, prompt, schema):
            return '{"picks": []}'

    result = run(config, NOW, dry_run=True, sources=[FakeSource("Hacker News", [make_item()])], llm=Echo())

    assert result.record_path is not None and result.record_path.parent == tmp_path / "records"
    text = result.record_path.read_text(encoding="utf-8")
    assert "sk-secret-123" not in text and "hunter2-secret" not in text


def test_the_run_record_shows_paper_candidates_and_paper_picks(tmp_path):
    from dataclasses import replace

    path = tmp_path / "config.toml"
    path.write_text("[candidates]\ncount = 1\npapers = 1\n[picks]\ncount = 1\npapers = 1\n", encoding="utf-8")
    news = [make_item(title="News 1", url="https://a.com/1"), make_item(title="News 2", url="https://a.com/2")]
    paper = replace(make_item(title="A paper", url="https://arxiv.org/abs/2612.00001", hours_ago=30), is_paper=True)
    paper = replace(paper, engagement=40)

    result = run(load_config(path, env_file=None), NOW, dry_run=True, sources=[FakeSource("HN", [*news, paper])])

    record = read_record(result)
    by_id = {s["id"]: s for s in record["stories"]}
    paper_ids = [i for i, s in by_id.items() if s["is_paper"]]
    assert len(paper_ids) == 1
    assert by_id[paper_ids[0]]["paper_upvotes"] == 40
    assert paper_ids[0] in record["candidates"]  # a low score, but a paper Candidate by upvotes
    assert [p for p in record["picks"] if p["kind"] == "paper"] == [
        {"story_id": paper_ids[0], "headline": "A paper", "blurb": None, "kind": "paper"}
    ]


def records(tmp_path):
    import json

    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted((tmp_path / "runs").glob("run-*.json"))]


def test_a_run_that_crashes_before_the_digest_exists_still_writes_a_minimal_record(tmp_path, monkeypatch):
    import ai_news.app

    def crash(*args, **kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(ai_news.app, "build_digest", crash)
    sources = [FakeSource("Reddit", error=RuntimeError("503")), FakeSource("Lab", error=SourceSkipped("no creds"))]

    with pytest.raises(RuntimeError, match="boom"):
        run(a_config(tmp_path), NOW, dry_run=True, sources=sources)

    [record] = records(tmp_path)
    assert record["run_at"] == NOW.isoformat()
    assert record["failed_sources"] == ["Reddit"]
    assert record["skipped_sources"] == ["Lab (no creds)"]
    assert "boom" in record["error"]


def test_a_crashed_run_record_has_the_same_shape_as_a_normal_one_with_nulls_for_the_unknown(tmp_path, monkeypatch):
    (tmp_path / "ok").mkdir()
    normal = read_record(run(a_config(tmp_path / "ok"), NOW, dry_run=True, sources=[FakeSource("HN", [make_item()])]))

    def crash(*args, **kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(app, "build_digest", crash)
    sources = [FakeSource("Anthropic", DegradedRaw([make_item(source="Anthropic")]))]
    with pytest.raises(RuntimeError, match="boom"):
        run(a_config(tmp_path), NOW, dry_run=True, sources=sources)

    [crashed] = records(tmp_path)
    assert crashed.keys() == normal.keys()
    assert crashed["date"] is None and crashed["counts"] is None
    assert crashed["send_error"] is None and crashed["all_sources_failed"] is None
    assert crashed["degraded_sources"] == ["Anthropic (sitemap flood: 60 new URLs recorded unfetched)"]


def test_a_run_that_crashes_after_the_digest_exists_writes_the_full_record_with_the_error(tmp_path):
    config = a_config(tmp_path)
    (tmp_path / "out").write_text("not a directory", encoding="utf-8")  # writing the Digest fails

    with pytest.raises(OSError):
        run(config, NOW, dry_run=True, sources=[FakeSource("Hacker News", [make_item(title="Claude 9 released")])])

    [record] = records(tmp_path)
    assert record["error"]
    assert record["stories"][0]["items"][0]["title"] == "Claude 9 released"


def test_a_normal_run_record_has_no_error(tmp_path):
    result = run(a_config(tmp_path), NOW, dry_run=True, sources=[FakeSource("Hacker News", [make_item()])])

    assert read_record(result)["error"] is None


def test_a_failed_record_write_is_logged_and_does_not_fail_the_run(tmp_path, caplog, monkeypatch):
    def broken_write(*args, **kwargs):
        raise ValueError("record not serialisable")  # not an OSError: any record problem is non-fatal

    monkeypatch.setattr(app, "write_run_record", broken_write)

    result = run(a_config(tmp_path), NOW, dry_run=True, sources=[FakeSource("Hacker News", [make_item()])])

    assert result.record_path is None
    assert result.output_path is not None and result.output_path.exists()
    assert "Could not write the run record" in caplog.text


def test_two_runs_in_the_same_second_keep_both_records(tmp_path):
    config = a_config(tmp_path)
    first = run(config, NOW, dry_run=True, sources=[FakeSource("Hacker News", [make_item()])])
    second = run(config, NOW, dry_run=True, sources=[FakeSource("Hacker News", [make_item()])])

    assert first.record_path != second.record_path
    assert len(records(tmp_path)) == 2
