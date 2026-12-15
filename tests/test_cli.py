"""CLI entrypoint: the run's clock is local time, so the Digest date is the local date."""

from datetime import date, datetime
from pathlib import Path
from types import SimpleNamespace

import ai_news.cli as cli

REPO = Path(__file__).parent.parent


def test_dry_run_uses_local_time_so_the_digest_is_dated_today(monkeypatch, tmp_path):
    seen = {}

    def fake_run(config, now, *, dry_run, **_):
        seen["now"] = now
        return SimpleNamespace(output_path=tmp_path / "digest.html")

    monkeypatch.setattr(cli, "run", fake_run)

    assert cli.main(["--dry-run", "--config", str(REPO / "config.toml"), "--env-file", str(tmp_path / "none")]) == 0

    now = seen["now"]
    assert now.utcoffset() == datetime.now().astimezone().utcoffset()
    assert now.date() == date.today()
