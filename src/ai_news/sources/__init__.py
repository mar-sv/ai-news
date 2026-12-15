"""Sources: one module per Source, all behind the same interface.

A Source module in this package named ``<key>`` (matching ``[sources.<key>]`` in the
config) must expose:

- ``NAME: str``: the display name, also the key into the Authority table. Failures and
  skips are reported under it.
- ``create(settings: dict, config: Config) -> Source``.

Modules are discovered by name, so adding a Source never edits this file.

A Source that cannot run for an expected reason (e.g. missing credentials) raises
``SourceSkipped("<reason>")`` from ``create`` or ``fetch``; it is listed under
"Skipped Sources" in the Digest footer instead of "Failed Sources".

A Source that runs but covers only part of what it should (e.g. some pages could not be
loaded) still succeeds, and says so with a ``degraded: list[str]`` attribute on the
object ``fetch`` returns; each reason is listed under "Partial Sources" in the footer and
in the run record. The Source still counts as having run for the exit-code rule.

Every Item's ``published`` must be timezone-aware; a Source returning a naive one is
recorded as failed, so one Source's bad date cannot crash the run.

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


class SourceSkipped(Exception):
    """Raised by a Source's ``create`` or ``fetch`` when it deliberately does not run.

    The message is the reason shown in the footer, e.g. ``"no credentials"``.
    """


@dataclass
class LoadResult:
    sources: list[Source] = field(default_factory=list)
    failed: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)


@dataclass
class FetchResult:
    items: list[Item] = field(default_factory=list)
    failed: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    degraded: list[str] = field(default_factory=list)  # "<Source> (<reason>)"; those Sources still ran


def skip_label(name: str, skipped: SourceSkipped) -> str:
    reason = str(skipped)
    return f"{name} ({reason})" if reason else name


def load_sources(config: Config) -> LoadResult:
    """Build every enabled Source; a Source that fails or skips is recorded, not raised."""
    result = LoadResult()
    for key, settings in config.sources.items():
        if not settings.get("enabled", True):
            continue
        name = key
        try:
            module = importlib.import_module(f"{__name__}.{key}")
            name = getattr(module, "NAME", key)
            result.sources.append(module.create(settings, config))
        except SourceSkipped as skipped:
            log.info("Source %s skipped: %s", name, skipped)
            result.skipped.append(skip_label(name, skipped))
            continue
        except Exception:
            log.exception("Source %s could not be created", name)
            result.failed.append(name)
            continue
        if name not in config.pipeline.authority:
            log.warning(
                "Source %s has no entry in the [authority] table; using the default Authority %s",
                name,
                config.pipeline.default_authority,
            )
    return result


def fetch_all(sources: Iterable[Source], now: datetime) -> FetchResult:
    """Fetch and parse each Source in isolation: one failure is recorded, the run goes on."""
    result = FetchResult()
    for source in sources:
        try:
            raw = source.fetch(now)
            items = source.parse(raw)
            naive = [i for i in items if i.published.tzinfo is None or i.published.utcoffset() is None]
            if naive:
                raise ValueError(f"{len(naive)} Items without a time zone, e.g. {naive[0].url}")
        except SourceSkipped as skipped:
            log.info("Source %s skipped: %s", source.name, skipped)
            result.skipped.append(skip_label(source.name, skipped))
            continue
        except Exception:
            log.exception("Source %s failed", source.name)
            result.failed.append(source.name)
            continue
        log.info("Source %s: %d items", source.name, len(items))
        result.items.extend(items)
        for reason in getattr(raw, "degraded", None) or []:
            log.warning("Source %s partial: %s", source.name, reason)
            result.degraded.append(f"{source.name} ({reason})")
    return result
