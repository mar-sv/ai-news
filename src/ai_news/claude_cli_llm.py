"""LLM backed by Claude Code in headless mode (`claude -p`), billed to a Claude subscription.

On a server, authenticate once with `claude setup-token` and put the token in
``CLAUDE_CODE_OAUTH_TOKEN`` (env or `.env`). ``ANTHROPIC_API_KEY`` is removed from the child's
environment, so the call always goes through the subscription, never pay-per-token API billing.
"""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
from collections.abc import Callable, Mapping
from typing import Any

from ai_news.llm import DEFAULT_MODEL

TIMEOUT_SECONDS = 300.0  # CLI start-up plus one call; keeps an unattended cron run from hanging
API_BILLING_VARS = ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN")

Runner = Callable[..., subprocess.CompletedProcess[str]]


class ClaudeCliLLM:
    """``LLM`` that runs one isolated `claude -p` call: no tools, no settings, no MCP, no session.

    The reply is constrained to ``schema`` with ``--json-schema``. A non-zero exit, an error
    result or a reply without JSON raises, and the pipeline falls back to score-ranked Picks.
    """

    def __init__(
        self,
        command: str = "claude",
        model: str = DEFAULT_MODEL,
        oauth_token: str | None = None,
        runner: Runner = subprocess.run,
        timeout: float = TIMEOUT_SECONDS,
    ) -> None:
        self.command = command
        self.model = model
        self.oauth_token = oauth_token
        self.runner = runner
        self.timeout = timeout

    def complete(self, system: str, prompt: str, schema: Mapping[str, Any]) -> str:
        args = [
            self.command,
            "-p",
            "--output-format",
            "json",
            "--json-schema",
            json.dumps(dict(schema)),
            "--system-prompt",
            system,
            "--model",
            self.model,
            "--tools",
            "",
            "--setting-sources",
            "",
            "--strict-mcp-config",
            "--disable-slash-commands",
            "--no-session-persistence",
        ]
        completed = self.runner(
            args,
            input=prompt,  # stdin: the Candidate list can be long for a command line
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=self.timeout,
            env=self._env(),
            cwd=tempfile.gettempdir(),  # away from any repo, so no project CLAUDE.md is loaded
        )
        if completed.returncode != 0:
            detail = (completed.stderr or completed.stdout or "").strip()[-500:]
            raise RuntimeError(f"claude exited with {completed.returncode}: {detail}")
        reply = json.loads(completed.stdout)
        if reply.get("is_error") or reply.get("subtype") != "success":
            raise RuntimeError(f"claude returned an error: {str(reply.get('result'))[:500]}")
        if reply.get("structured_output") is not None:
            return json.dumps(reply["structured_output"])
        text = reply.get("result")
        if not text:
            raise RuntimeError("claude returned no structured output or text")
        return str(text)

    def _env(self) -> dict[str, str]:
        env = {k: v for k, v in os.environ.items() if k not in API_BILLING_VARS}
        if self.oauth_token:
            env["CLAUDE_CODE_OAUTH_TOKEN"] = self.oauth_token
        return env
