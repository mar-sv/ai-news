"""Text helpers shared by Source modules."""

from __future__ import annotations

import html
import re

_TAG = re.compile(r"<[^>]+>")
_SPACE = re.compile(r"\s+")


def plain_text(markup: str | None) -> str | None:
    """HTML fragment to one line of plain text: tags dropped, entities decoded. Empty gives None."""
    if not markup:
        return None
    return unescaped(_TAG.sub(" ", markup))


def unescaped(text: str | None) -> str | None:
    """Entities decoded and whitespace collapsed, but ``<...>`` kept: for titles that are text, not markup."""
    if not text:
        return None
    return _SPACE.sub(" ", html.unescape(text)).strip() or None
