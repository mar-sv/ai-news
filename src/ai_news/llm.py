"""LLM interface used by the pipeline to choose Picks (#4)."""

from __future__ import annotations

from typing import Protocol


class LLM(Protocol):
    def complete(self, system: str, prompt: str) -> str:
        """Return the model's raw text reply. The pipeline parses and validates it, and
        falls back to score-ranked Picks if this raises or the reply is unusable."""
        ...
