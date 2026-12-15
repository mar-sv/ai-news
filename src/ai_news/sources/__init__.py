"""Sources: one module per Source, all behind the same interface.

A Source module in this package named ``<key>`` (matching ``[sources.<key>]`` in the
config) must expose ``create(settings: dict, config: Config) -> Source``. Modules are
discovered by name, so adding a Source never edits this file.

HTTP stays in ``fetch``; ``parse(raw)`` is pure and tested against saved fixtures.
"""

from __future__ import annotations

import importlib
import logging
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import datetime
from typing import TYPE_CHECKING, Any, Protocol

from ai_news.models import Item

if TYPE_CHECKING:
    from ai_news.config import Config

log = logging.getLogger(__name__)


class Source(Protocol):
    name: str  # display name, also the key into the Authority table

    def fetch(self, now: datetime) -> Any:
        """Do the HTTP and return the raw response for ``parse``."""
        ...

    def parse(self, raw: Any) -> list[Item]:
        """Turn a raw response into Items. No I/O."""
        ...


@dataclass
class FetchResult:
    items: list[Item] = field(default_factory=list)
    failed: list[str] = field(default_factory=list)


def load_sources(config: Config) -> tuple[list[Source], list[str]]:
    """Build every enabled Source. Returns (sources, names of Sources that failed to load)."""
    sources: list[Source] = []
    failed: list[str] = []
    for key, settings in config.sources.items():
        if not settings.get("enabled", True):
            continue
        try:
            module = importlib.import_module(f"{__name__}.{key}")
            sources.append(module.create(settings, config))
        except Exception:
            log.exception("Source %s could not be created", key)
            failed.append(key)
    return sources, failed


def fetch_all(sources: Iterable[Source], now: datetime) -> FetchResult:
    """Fetch and parse each Source in isolation: one failure is recorded, the run goes on."""
    result = FetchResult()
    for source in sources:
        try:
            items = source.parse(source.fetch(now))
        except Exception:
            log.exception("Source %s failed", source.name)
            result.failed.append(source.name)
            continue
        log.info("Source %s: %d items", source.name, len(items))
        result.items.extend(items)
    return result
