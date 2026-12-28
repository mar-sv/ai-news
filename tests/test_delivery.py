"""The send path: a normal run emails the Digest through a mailer, then records its
Picks as Seen Stories. A fake mailer stands in for SMTP; nothing touches the network.
"""

import json
import sqlite3
import tomllib
from datetime import timedelta
from email.utils import parsedate_to_datetime
from pathlib import Path

import pytest

from ai_news.app import run
from ai_news.config import load_config
from ai_news.store import Store
from tests.conftest import NOW, make_item
from tests.test_app import FakeSource

REPO = Path(__file__).parent.parent


class FakeMailer:
    def __init__(self, error: Exception | None = None):
        self.sent: list[dict[str, str]] = []
        self.error = error

    def send(self, *, to: str, subject: str, html: str) -> None:
        if self.error:
            raise self.error
        self.sent.append({"to": to, "subject": subject, "html": html})


def a_config(tmp_path, recipient="reader@example.com"):
    path = tmp_path / "config.toml"
    path.write_text(
        f"""
[email]
recipient = "{recipient}"
[paths]
output_dir = "out"
database = "data/state.db"
""",
        encoding="utf-8",
    )
    return load_config(path, env_file=None)


def todays_sources():
    return [
        FakeSource(
            "Hacker News",
            [
                make_item(title="Claude 9 released", url="https://example.com/c9"),
                make_item(title="New GPU benchmark", url="https://example.com/gpu"),
            ],
        )
    ]


def seen_headlines(config):
    store = Store(config.database)
    try:
        return [s.headline for s in store.seen_stories(since=NOW - timedelta(days=365))]
    finally:
        store.close()


def test_a_normal_run_emails_the_digest_to_the_configured_recipient(tmp_path):
    config = a_config(tmp_path)
    mailer = FakeMailer()

    result = run(config, NOW, dry_run=False, sources=todays_sources(), mailer=mailer)

    assert result.sent
    [email] = mailer.sent
    assert email["to"] == "reader@example.com"
    assert email["subject"] == "AI Digest — 2026-12-15"
    assert "Claude 9 released" in email["html"]
    assert email["html"] == result.html


def test_after_a_successful_send_the_picks_are_seen_and_not_sent_again(tmp_path):
    config = a_config(tmp_path)
    run(config, NOW, dry_run=False, sources=todays_sources(), mailer=FakeMailer())

    assert sorted(seen_headlines(config)) == ["Claude 9 released", "New GPU benchmark"]

    tomorrow = run(config, NOW + timedelta(hours=1), dry_run=False, sources=todays_sources(), mailer=FakeMailer())
    assert tomorrow.digest.picks == []


def test_a_failed_send_records_nothing_and_reports_the_failure(tmp_path):
    config = a_config(tmp_path)

    result = run(config, NOW, dry_run=False, sources=todays_sources(), mailer=FakeMailer(OSError("refused")))

    assert not result.sent
    assert result.send_error is not None and "refused" in result.send_error
    assert seen_headlines(config) == []


def test_if_recording_seen_stories_fails_after_sending_it_is_logged_and_raised(tmp_path, monkeypatch, caplog):
    config = a_config(tmp_path)
    mailer = FakeMailer()

    def broken(self, picks, sent_at):
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(Store, "add_seen_stories", broken)

    with pytest.raises(sqlite3.OperationalError):
        run(config, NOW, dry_run=False, sources=todays_sources(), mailer=mailer)

    assert len(mailer.sent) == 1
    assert "Digest sent but Seen Stories not recorded: database is locked" in caplog.text
    # The run record is still written, showing the email went out and why the run failed.
    [path] = (tmp_path / "runs").glob("run-*.json")
    record = json.loads(path.read_text(encoding="utf-8"))
    assert record["sent"] is True
    assert "database is locked" in record["error"]


def test_a_dry_run_sends_nothing_and_records_nothing(tmp_path):
    config = a_config(tmp_path)
    mailer = FakeMailer()

    result = run(config, NOW, dry_run=True, sources=todays_sources(), mailer=mailer)

    assert mailer.sent == []
    assert not result.sent
    assert seen_headlines(config) == []


def test_without_a_recipient_the_send_fails_and_nothing_is_recorded(tmp_path):
    config = a_config(tmp_path, recipient="")
    mailer = FakeMailer()

    result = run(config, NOW, dry_run=False, sources=todays_sources(), mailer=mailer)

    assert not result.sent
    assert mailer.sent == []
    assert seen_headlines(config) == []


def test_without_smtp_settings_the_send_fails_cleanly(tmp_path, monkeypatch):
    for name in ("SMTP_HOST", "SMTP_PORT", "SMTP_USER", "SMTP_PASSWORD"):
        monkeypatch.delenv(name, raising=False)
    config = a_config(tmp_path)

    result = run(config, NOW, dry_run=False, sources=todays_sources())

    assert not result.sent
    assert result.send_error is not None and "SMTP_HOST" in result.send_error
    assert seen_headlines(config) == []


def test_shipped_config_sets_a_14_day_novelty_window_and_a_recipient_key():
    config = load_config(REPO / "config.toml", env_file=None)

    assert config.pipeline.novelty_days == 14
    assert "recipient" in tomllib.loads((REPO / "config.toml").read_text(encoding="utf-8"))["email"]


class FakeSmtp:
    """Records the SMTP conversation instead of opening a connection."""

    instances: list["FakeSmtp"] = []

    def __init__(self, host, port, timeout=None, context=None):
        self.host, self.port, self.context = host, port, context
        self.calls: list[str] = []
        self.messages = []
        FakeSmtp.instances.append(self)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.calls.append("quit")

    def starttls(self, context=None):
        assert context is not None
        self.calls.append("starttls")

    def login(self, user, password):
        self.calls.append(f"login {user} {password}")

    def send_message(self, message):
        self.calls.append("send")
        self.messages.append(message)


def smtp_mailer(port):
    from ai_news.delivery import SmtpMailer

    FakeSmtp.instances = []
    return SmtpMailer("smtp.example.com", port, "me@example.com", "app-pass", smtp=FakeSmtp, smtp_ssl=FakeSmtp)


def test_smtp_mailer_upgrades_to_tls_before_logging_in_and_sends_html():
    smtp_mailer(587).send(to="reader@example.com", subject="AI Digest — 2026-12-15", html="<p>Hi</p>")

    [conn] = FakeSmtp.instances
    assert (conn.host, conn.port) == ("smtp.example.com", 587)
    assert conn.calls == ["starttls", "login me@example.com app-pass", "send", "quit"]
    [message] = conn.messages
    assert message["Subject"] == "AI Digest — 2026-12-15"
    assert message["From"] == "me@example.com"
    assert message["To"] == "reader@example.com"
    assert parsedate_to_datetime(message["Date"]).tzinfo is not None
    assert message["Message-ID"].startswith("<") and message["Message-ID"].endswith(">")
    assert "<p>Hi</p>" in message.get_body(preferencelist=("html",)).get_content()


def test_smtp_mailer_uses_implicit_tls_on_port_465():
    smtp_mailer(465).send(to="reader@example.com", subject="s", html="<p>Hi</p>")

    [conn] = FakeSmtp.instances
    assert conn.context is not None
    assert conn.calls == ["login me@example.com app-pass", "send", "quit"]


def test_the_mailer_is_configured_from_smtp_env_settings(tmp_path, monkeypatch):
    from ai_news.delivery import create_mailer

    env = tmp_path / ".env"
    env.write_text("SMTP_HOST=smtp.gmail.com\nSMTP_PORT=587\nSMTP_USER=me@example.com\nSMTP_PASSWORD=pw\n")
    for name in ("SMTP_HOST", "SMTP_PORT", "SMTP_USER", "SMTP_PASSWORD"):
        monkeypatch.delenv(name, raising=False)

    mailer = create_mailer(load_config(REPO / "config.toml", env_file=env))

    assert (mailer.host, mailer.port, mailer.user, mailer.password) == ("smtp.gmail.com", 587, "me@example.com", "pw")


class CannedLLM:
    """Returns one canned JSON reply; records each prompt it is shown."""

    def __init__(self, reply: str):
        self.reply = reply
        self.prompts: list[str] = []

    def complete(self, system, prompt, schema):
        self.prompts.append(prompt)
        return self.reply


def test_a_big_story_the_llm_flags_is_recorded_as_seen_after_a_successful_send(tmp_path):
    config = a_config(tmp_path)
    big_and_pick = CannedLLM(
        '{"picks": [{"story_ids": ["s1"], "headline": "Claude 9 is here", "blurb": "Big.", "big": true},'
        ' {"story_ids": ["s2"], "headline": "GPUs benchmarked", "blurb": "Fast.", "big": false}]}'
    )

    result = run(config, NOW, dry_run=False, sources=todays_sources(), mailer=FakeMailer(), llm=big_and_pick)

    assert result.sent
    assert [p.headline for p in result.digest.big_stories] == ["Claude 9 is here"]
    assert sorted(seen_headlines(config)) == ["Claude 9 is here", "GPUs benchmarked"]


def test_every_story_in_a_combined_pick_is_seen_after_a_successful_send(tmp_path):
    config = a_config(tmp_path)
    combined = CannedLLM(
        '{"picks": [{"story_ids": ["s1", "s2"], "headline": "Both at once", "blurb": "Big.", "big": false}]}'
    )
    first = run(config, NOW, dry_run=False, sources=todays_sources(), mailer=FakeMailer(), llm=combined)

    second = run(config, NOW + timedelta(hours=1), dry_run=False, sources=todays_sources(), mailer=FakeMailer())

    assert first.sent
    assert seen_headlines(config) == ["Both at once", "Both at once"]
    assert len(second.digest.seen) == 2
    assert second.digest.candidates == []


def test_the_llm_is_shown_only_candidates_that_are_not_seen_stories(tmp_path):
    config = a_config(tmp_path)
    run(config, NOW, dry_run=False, sources=todays_sources()[:1], mailer=FakeMailer())  # both Stories now seen
    sources = todays_sources()
    sources[0].items.append(make_item(title="Fresh open-weight model", url="https://example.com/fresh"))
    llm = CannedLLM('{"picks": []}')

    run(config, NOW + timedelta(hours=1), dry_run=False, sources=sources, mailer=FakeMailer(), llm=llm)

    [prompt] = llm.prompts
    assert "Fresh open-weight model" in prompt
    assert "Claude 9 released" not in prompt and "New GPU benchmark" not in prompt


def test_an_anthropic_post_sent_one_day_is_dropped_as_a_seen_story_when_re_emitted_the_next(tmp_path):
    """Day 2 the Anthropic Source re-emits the stored post (still inside the window); its
    Item URL must match the Seen Story's canonical URLs so it is not sent again."""
    from ai_news.sources.anthropic import AnthropicSource
    from tests.sources.test_anthropic import POST_URL, SITEMAP, SITEMAP_URL, FakeWeb, without

    config = a_config(tmp_path)
    day1 = NOW
    day2 = NOW + timedelta(hours=12)
    page = (
        '<html><head><meta property="og:title" content="Introducing Claude 9"/>'
        f'<meta property="article:published_time" content="{(day1 - timedelta(hours=2)).isoformat()}"/>'
        "</head></html>"
    )
    # Seed run: known URLs recorded, nothing emitted.
    AnthropicSource(config.database, get=FakeWeb(sitemap=without(SITEMAP, POST_URL))).fetch(day1 - timedelta(days=1))

    mailer = FakeMailer()
    first = run(
        config,
        day1,
        dry_run=False,
        sources=[AnthropicSource(config.database, get=FakeWeb(pages={POST_URL: page}))],
        mailer=mailer,
    )
    assert first.sent
    assert "Introducing Claude 9" in mailer.sent[0]["html"]

    web = FakeWeb(pages={POST_URL: page})
    second = run(config, day2, dry_run=False, sources=[AnthropicSource(config.database, get=web)], mailer=mailer)

    assert web.requested == [SITEMAP_URL]  # sitemap only: re-emitted from the store
    assert [i.url for s in second.digest.seen for i in s.items] == [POST_URL]
    assert "Introducing Claude 9" not in mailer.sent[1]["html"]
