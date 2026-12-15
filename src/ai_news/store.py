"""The single SQLite file holding all state.

Tables are added by the features that need them (Seen Stories, known Anthropic URLs).
"""

from __future__ import annotations

import sqlite3
from pathlib import Path


class Store:
    def __init__(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(path)

    def close(self) -> None:
        self.conn.close()
