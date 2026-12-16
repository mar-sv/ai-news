"""Config: one TOML file for everything tunable; secrets from env / ``.env``.

Each ``[sources.<key>]`` table is handed as-is to that Source's ``create``, so a Source
reads its own settings without changes here.
"""

from __future__ import annotations

import os
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from dotenv import dotenv_values

from ai_news.llm import DEFAULT_MODEL
from ai_news.pipeline import PipelineSettings

DEFAULT_CONFIG = Path("config.toml")
DEFAULT_ENV_FILE = Path(".env")
DEFAULT_PROFILE = "profile.md"
LLM_BACKENDS = ("claude-cli", "api")


@dataclass(frozen=True)
class Config:
    path: Path
    pipeline: PipelineSettings
    ai_keywords: list[str]
    output_dir: Path
    database: Path
    recipient: str  # [email] recipient; empty means not set
    sources: Mapping[str, dict[str, Any]]
    runs_dir: Path = Path("runs")  # [paths] runs_dir: one JSON run record per run
    secrets: Mapping[str, str] = field(default_factory=dict, repr=False)
    llm_model: str = DEFAULT_MODEL
    llm_backend: str = "claude-cli"  # [llm] backend: "claude-cli" (subscription) or "api" (API key)
    claude_command: str = "claude"  # [llm] command: path to the Claude Code CLI
    model_cache: Path = Path("data/models")  # where fastembed keeps its model; set by load_config

    @property
    def window_hours(self) -> float:
        return self.pipeline.window_hours

    def secret(self, name: str) -> str | None:
        """A secret from the environment, falling back to ``.env``. Empty counts as missing."""
        return self.secrets.get(name) or None


def load_config(path: str | Path = DEFAULT_CONFIG, env_file: str | Path | None = DEFAULT_ENV_FILE) -> Config:
    path = Path(path).resolve()
    with path.open("rb") as f:
        raw = tomllib.load(f)
    base = path.parent
    llm = raw.get("llm", {})
    backend = str(llm.get("backend", "claude-cli"))
    if backend not in LLM_BACKENDS:
        raise ValueError(f"[llm] backend must be one of {', '.join(LLM_BACKENDS)}, not {backend!r}")
    candidates, picks = raw.get("candidates", {}), raw.get("picks", {})

    pipeline = PipelineSettings(
        window_hours=float(raw.get("window_hours", 36)),
        authority={k: float(v) for k, v in raw.get("authority", {}).items()},
        candidate_count=int(candidates.get("count", 30)),
        paper_candidate_count=int(candidates.get("papers", 10)),
        pick_count=int(picks.get("count", 7)),
        paper_pick_count=int(picks.get("papers", 2)),
        similarity_threshold=float(raw.get("similarity_threshold", 0.85)),
        profile=_profile(base, llm.get("profile")),
        novelty_days=float(raw.get("novelty_days", 14)),
    )
    paths = raw.get("paths", {})
    database = base / paths.get("database", "data/ai-news.db")
    return Config(
        path=path,
        pipeline=pipeline,
        ai_keywords=list(raw.get("ai_keywords", [])),
        output_dir=base / paths.get("output_dir", "out"),
        database=database,
        runs_dir=base / paths.get("runs_dir", "runs"),
        recipient=str(raw.get("email", {}).get("recipient", "")).strip(),
        sources=raw.get("sources", {}),
        secrets=_secrets(env_file),
        llm_model=str(llm.get("model", DEFAULT_MODEL)),
        llm_backend=backend,
        claude_command=str(llm.get("command", "claude")),
        model_cache=base / paths["model_cache"] if "model_cache" in paths else database.parent / "models",
    )


def _profile(base: Path, configured: str | None) -> str:
    """The Profile's text, verbatim. A configured file must exist; the default may be absent."""
    path = base / (configured or DEFAULT_PROFILE)
    if configured is None and not path.is_file():
        return ""
    return path.read_text(encoding="utf-8")


def _secrets(env_file: str | Path | None) -> dict[str, str]:
    from_file: dict[str, str] = {}
    if env_file is not None and Path(env_file).is_file():
        from_file = {k: v for k, v in dotenv_values(env_file).items() if v is not None}
    return {**from_file, **os.environ}
