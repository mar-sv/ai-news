"""Production LLM: one Claude Messages call with structured output (JSON Schema)."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import anthropic

DEFAULT_MODEL = "claude-sonnet-5-5"
MAX_TOKENS = 16000


class AnthropicLLM:
    """``LLM`` backed by the Anthropic SDK.

    The reply is constrained to ``schema`` with ``output_config.format``. Server-side
    refusal fallback is on (``fallbacks: "default"``), so a safety-classifier decline is
    retried on a fallback model inside the same call. Any remaining refusal, truncation
    or API error raises, and the pipeline falls back to score-ranked Picks.
    """

    def __init__(self, api_key: str, model: str = DEFAULT_MODEL, client: anthropic.Anthropic | None = None) -> None:
        self.model = model
        self.client = client or anthropic.Anthropic(api_key=api_key)

    def complete(self, system: str, prompt: str, schema: Mapping[str, Any]) -> str:
        response = self.client.beta.messages.create(
            model=self.model,
            max_tokens=MAX_TOKENS,
            system=system,
            messages=[{"role": "user", "content": prompt}],
            output_config={"format": {"type": "json_schema", "schema": dict(schema)}},
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        )
        if response.stop_reason != "end_turn":
            raise RuntimeError(f"Claude stopped with {response.stop_reason!r}, not end_turn")
        text = "".join(block.text for block in response.content if block.type == "text")
        if not text:
            raise RuntimeError("Claude returned no text")
        return text
