"""CLI entrypoint: the run's clock is local time, so the Digest date is the local date."""

from datetime import date, datetime
from pathlib import Path
from types import SimpleNamespace

import ai_news.cli as cli
from ai_news.embedding import FastEmbedEmbedder

REPO = Path(__file__).parent.parent


def test_dry_run_uses_local_time_so_the_digest_is_dated_today(monkeypatch, tmp_path):
    seen = {}

    def fake_run(config, now, *, dry_run, **kwargs):
        seen["now"] = now
        return SimpleNamespace(output_path=tmp_path / "digest.html", all_sources_failed=False)

    monkeypatch.setattr(cli, "run", fake_run)

    assert cli.main(["--dry-run", "--config", str(REPO / "config.toml"), "--env-file", str(tmp_path / "none")]) == 0

    now = seen["now"]
    assert now.utcoffset() == datetime.now().astimezone().utcoffset()
    assert now.date() == date.today()


def test_debug_clusters_flag_reaches_the_run_with_the_production_embedder(monkeypatch, tmp_path):
    seen: dict[str, object] = {}

    def fake_run(config, now, *, dry_run, embedder, debug_clusters, **_):
        seen.update(embedder=embedder, debug_clusters=debug_clusters)
        return SimpleNamespace(
            output_path=tmp_path / "digest.html", clusters_path=tmp_path / "clusters.txt", all_sources_failed=False
        )

    monkeypatch.setattr(cli, "run", fake_run)
    args = ["--dry-run", "--debug-clusters", "--config", str(REPO / "config.toml"), "--env-file", str(tmp_path / "x")]

    assert cli.main(args) == 0

    assert seen["debug_clusters"] is True
    assert isinstance(seen["embedder"], FastEmbedEmbedder)
    assert seen["embedder"].model_name == "BAAI/bge-small-en-v1.5"
    assert seen["embedder"].cache_dir == REPO / "data" / "models"


def run_returning(monkeypatch, **result):
    seen: dict[str, object] = {}
    result.setdefault("all_sources_failed", False)

    def fake_run(config, now, *, dry_run, embedder, debug_clusters, **_):
        seen["dry_run"] = dry_run
        return SimpleNamespace(output_path=None, clusters_path=None, **result)

    monkeypatch.setattr(cli, "run", fake_run)
    return seen


def test_a_normal_run_sends_and_exits_zero(monkeypatch, tmp_path):
    seen = run_returning(monkeypatch, sent=True, send_error=None)

    assert cli.main(["--config", str(REPO / "config.toml"), "--env-file", str(tmp_path / "x")]) == 0
    assert seen["dry_run"] is False


def test_a_failed_send_exits_non_zero(monkeypatch, tmp_path):
    run_returning(monkeypatch, sent=False, send_error="connection refused")

    assert cli.main(["--config", str(REPO / "config.toml"), "--env-file", str(tmp_path / "x")]) == 1


def test_every_source_failing_exits_non_zero_even_when_the_digest_was_sent(monkeypatch, tmp_path):
    run_returning(monkeypatch, sent=True, send_error=None, all_sources_failed=True)

    assert cli.main(["--config", str(REPO / "config.toml"), "--env-file", str(tmp_path / "x")]) == 1


def test_every_source_failing_exits_non_zero_on_a_dry_run_too(monkeypatch, tmp_path):
    run_returning(monkeypatch, sent=False, send_error=None, all_sources_failed=True)

    assert cli.main(["--dry-run", "--config", str(REPO / "config.toml"), "--env-file", str(tmp_path / "x")]) == 1
