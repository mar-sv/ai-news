"""AI keyword filter shared by Sources that need one (Hacker News, GitHub trending)."""

from __future__ import annotations

import re
from collections.abc import Iterable


class KeywordFilter:
    """Case-insensitive whole-word match; a plural ``s``/``es`` suffix also matches."""

    def __init__(self, keywords: Iterable[str]) -> None:
        alternatives = "|".join(re.escape(k) for k in keywords if k)
        self._pattern = (
            re.compile(rf"(?<!\w)(?:{alternatives})(?:s|es)?(?!\w)", re.IGNORECASE)
            if alternatives
            else None
        )

    def matches(self, *texts: str | None) -> bool:
        if self._pattern is None:
            return False
        return any(t and self._pattern.search(t) for t in texts)
