"""Embedder interface used by the pipeline to cluster Items into Stories (#4)."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Protocol

DEFAULT_MODEL = "BAAI/bge-small-en-v1.5"


class Embedder(Protocol):
    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        """One vector per text, in the same order."""
        ...


class FastEmbedEmbedder:
    """Production embedder: local CPU ONNX via fastembed, no PyTorch.

    The model is downloaded and loaded on the first ``embed`` call, not on construction,
    so building one is cheap. It is kept in ``cache_dir`` (config ``[paths] model_cache``)
    rather than fastembed's default under the system temp dir, which may be cleaned
    between runs and force a re-download. ``model_factory`` defaults to
    ``fastembed.TextEmbedding``; tests inject a fake.
    """

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        cache_dir: Path | None = None,
        model_factory: Callable[..., Any] | None = None,
    ) -> None:
        self.model_name = model_name
        self.cache_dir = cache_dir
        self._model_factory = model_factory
        self._model: Any = None

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        if self._model is None:
            factory = self._model_factory
            if factory is None:
                from fastembed import TextEmbedding

                factory = TextEmbedding
            cache_dir = None if self.cache_dir is None else str(self.cache_dir)
            self._model = factory(model_name=self.model_name, cache_dir=cache_dir)
        return [vector.tolist() for vector in self._model.embed(list(texts))]
