"""LLM interface used by the pipeline to choose Picks (#3)."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Protocol

DEFAULT_MODEL = "claude-sonnet-5-5"


class LLM(Protocol):
    def complete(self, system: str, prompt: str, schema: Mapping[str, Any]) -> str:
        """Return the model's reply: JSON text meant to match the JSON Schema ``schema``.

        Implementations should use the provider's structured output so the reply follows
        ``schema``, but the pipeline still parses and validates it, and falls back to
        score-ranked Picks if this raises or the reply is unusable.
        """
        ...
