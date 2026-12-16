"""One run: fetch -> build_digest -> render -> write (dry run) or send -> record Seen Stories
-> write the run record."""

from __future__ import annotations

import logging
import shutil
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from ai_news.anthropic_llm import AnthropicLLM
from ai_news.claude_cli_llm import ClaudeCliLLM
from ai_news.clustering import format_clusters
from ai_news.config import Config
from ai_news.delivery import DeliveryError, Mailer, create_mailer, subject_for
from ai_news.embedding import Embedder
from ai_news.llm import LLM
from ai_news.models import Digest
from ai_news.pipeline import build_digest
from ai_news.render import render
from ai_news.run_record import prune_run_records, write_failed_run_record, write_run_record
from ai_news.sources import Source, fetch_all, load_sources
from ai_news.store import Store

log = logging.getLogger(__name__)


@dataclass
class RunResult:
    digest: Digest
    html: str
    output_path: Path | None = None
    sent: bool = False
    send_error: str | None = None  # why sending failed; the CLI then exits non-zero
    clusters_path: Path | None = None
    record_path: Path | None = None
    # No enabled Source ran successfully and at least one failed; the CLI then exits non-zero.
    # Skipped Sources (e.g. Reddit without credentials) are not failures, so a run where
    # every Source was skipped is not "all failed"; failed + skipped with none fetched is.
    all_sources_failed: bool = False


def run(
    config: Config,
    now: datetime,
    *,
    dry_run: bool,
    sources: Sequence[Source] | None = None,
    embedder: Embedder | None = None,
    debug_clusters: bool = False,
    llm: LLM | None = None,
    mailer: Mailer | None = None,
) -> RunResult:
    failed: list[str] = []
    skipped: list[str] = []
    degraded: list[str] = []
    result: RunResult | None = None
    error: str | None = None
    try:
        if sources is None:
            loaded = load_sources(config)
            sources, failed, skipped = loaded.sources, loaded.failed, loaded.skipped
        sources = list(sources)
        fetched = fetch_all(sources, now)
        failed += fetched.failed
        skipped += fetched.skipped
        degraded += fetched.degraded

        store = Store(config.database)
        try:
            digest = build_digest(fetched.items, now, store, embedder=embedder, llm=llm, settings=config.pipeline)
            digest.footer.failed_sources = failed
            digest.footer.skipped_sources = skipped
            digest.footer.degraded_sources = degraded

            html = render(digest)
            fetched_ok = len(sources) - len(fetched.failed) - len(fetched.skipped)
            result = RunResult(digest=digest, html=html, all_sources_failed=bool(failed) and fetched_ok == 0)
            if result.all_sources_failed:
                log.error("Every enabled Source failed: %s", ", ".join(failed))
            if debug_clusters:
                result.clusters_path = write_clusters(digest, config.output_dir)
                log.info("Wrote Story clusters to %s", result.clusters_path)
            if dry_run:
                result.output_path = write_html(html, config.output_dir, digest)
                log.info("Dry run: wrote %s", result.output_path)
            else:
                send(result, config, mailer, store, now)
        finally:
            store.close()
    except BaseException as e:
        error = f"{type(e).__name__}: {e}"
        raise
    finally:
        # Every run leaves a record, even one that crashed.
        record(result, config, now, dry_run=dry_run, failed=failed, skipped=skipped, degraded=degraded, error=error)
    assert result is not None  # set on every path that does not raise
    return result


def record(
    result: RunResult | None,
    config: Config,
    now: datetime,
    *,
    dry_run: bool,
    failed: list[str],
    skipped: list[str],
    degraded: list[str],
    error: str | None = None,
) -> None:
    """Write the run record and prune old ones. A failure here is logged, never fatal.

    Without a ``result`` (the run crashed before the Digest existed) most fields are null.
    """
    try:
        if result is None:
            path = write_failed_run_record(
                config.runs_dir, now, dry_run=dry_run, failed=failed, skipped=skipped, degraded=degraded, error=error
            )
        else:
            path = result.record_path = write_run_record(
                result.digest,
                config.runs_dir,
                now,
                dry_run=dry_run,
                sent=result.sent,
                send_error=result.send_error,
                all_sources_failed=result.all_sources_failed,
                error=error,
            )
        log.info("Wrote run record %s", path)
        prune_run_records(config.runs_dir, now)
    except Exception:
        # Broad on purpose: the email may already have gone out; a record problem must not fail the run.
        log.exception("Could not write the run record to %s", config.runs_dir)


def create_llm(config: Config) -> LLM | None:
    """Claude via the configured backend, or None (Picks fall back to score order).

    ``claude-cli`` needs the Claude Code CLI on the PATH (or ``[llm] command``) and uses the
    subscription; ``api`` needs ``ANTHROPIC_API_KEY``.
    """
    if config.llm_backend == "claude-cli":
        if shutil.which(config.claude_command) is None:
            log.warning("Claude Code CLI %r not found: Picks will be the top Stories by score", config.claude_command)
            return None
        return ClaudeCliLLM(
            command=config.claude_command,
            model=config.llm_model,
            oauth_token=config.secret("CLAUDE_CODE_OAUTH_TOKEN"),
        )
    api_key = config.secret("ANTHROPIC_API_KEY")
    if api_key is None:
        log.warning("ANTHROPIC_API_KEY is not set: Picks will be the top Stories by score")
        return None
    return AnthropicLLM(api_key=api_key, model=config.llm_model)


def send(result: RunResult, config: Config, mailer: Mailer | None, store: Store, now: datetime) -> None:
    """Email the Digest; only after a successful send record its Picks as Seen Stories."""
    digest = result.digest
    try:
        if not config.recipient:
            raise DeliveryError(f"No recipient: set [email] recipient in {config.path}")
        mailer = mailer or create_mailer(config)
        mailer.send(to=config.recipient, subject=subject_for(digest.date), html=result.html)
    except Exception as e:
        result.send_error = str(e) or type(e).__name__
        log.error("Sending the Digest failed: %s", result.send_error)
        return
    result.sent = True
    log.info("Sent the Digest to %s", config.recipient)
    try:
        store.add_seen_stories(digest.big_stories + digest.picks + digest.paper_picks, sent_at=now)
    except Exception as e:
        log.error("Digest sent but Seen Stories not recorded: %s", e)
        raise


def write_html(html: str, output_dir: Path, digest: Digest) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"digest-{digest.date.isoformat()}.html"
    path.write_text(html, encoding="utf-8")
    return path


def write_clusters(digest: Digest, output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"clusters-{digest.date.isoformat()}.txt"
    path.write_text(format_clusters(digest.stories), encoding="utf-8")
    return path
