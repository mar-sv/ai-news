"""Command-line entrypoint: ``uv run ai-news`` (sends) or ``uv run ai-news --dry-run``.

Exits 1 if every enabled Source failed (dry run included) or sending failed; else 0.
"""

from __future__ import annotations

import argparse
import logging
from datetime import datetime
from pathlib import Path

from ai_news.app import create_llm, run
from ai_news.config import DEFAULT_CONFIG, DEFAULT_ENV_FILE, load_config
from ai_news.embedding import FastEmbedEmbedder


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="ai-news", description="Build the daily AI news Digest.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="TOML config file")
    parser.add_argument("--env-file", type=Path, default=DEFAULT_ENV_FILE, help="dotenv file with secrets")
    parser.add_argument("--dry-run", action="store_true", help="write the HTML Digest to a file, send nothing")
    parser.add_argument(
        "--debug-clusters", action="store_true", help="also write each Story with its Items and similarities"
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="debug logging")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    config = load_config(args.config, env_file=args.env_file)
    # Local time: the Digest is dated by the local day it is sent on.
    result = run(
        config,
        datetime.now().astimezone(),
        dry_run=args.dry_run,
        embedder=FastEmbedEmbedder(cache_dir=config.model_cache),
        llm=create_llm(config),
        debug_clusters=args.debug_clusters,
    )
    if args.dry_run:
        print(result.output_path)
    if args.debug_clusters:
        print(result.clusters_path)
    if result.all_sources_failed:
        return 1  # no Source ran: the Digest (sent or written) is empty
    if not args.dry_run and not result.sent:
        return 1  # sending failed: nothing was recorded as seen
    return 0
