"""Embedder interface used by the pipeline to cluster Items into Stories (#4)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Protocol

DEFAULT_MODEL = "BAAI/bge-small-en-v1.5"


class Embedder(Protocol):
    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        """One vector per text, in the same order."""
        ...


class FastEmbedEmbedder:
    """Production embedder: local CPU ONNX via fastembed, no PyTorch.

    The model is downloaded and loaded on the first ``embed`` call, not on construction,
    so building one is cheap.
    """

    def __init__(self, model_name: str = DEFAULT_MODEL) -> None:
        self.model_name = model_name
        self._model: Any = None

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        if self._model is None:
            from fastembed import TextEmbedding

            self._model = TextEmbedding(model_name=self.model_name)
        return [vector.tolist() for vector in self._model.embed(list(texts))]
