"""Reddit: top posts of the day from the subreddits in config, via app-only OAuth.

All subreddits together are one Source (GLOSSARY: Source), so a crosspost of the same
link into several subreddits counts once toward Distinct Sources.
"""

from __future__ import annotations

import logging
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

import httpx

from ai_news.models import Item
from ai_news.sources import SourceSkipped

if TYPE_CHECKING:
    from ai_news.config import Config

log = logging.getLogger(__name__)

NAME = "Reddit"
SITE = "https://www.reddit.com"
TOKEN_URL = "https://www.reddit.com/api/v1/access_token"
TOP_URL = "https://oauth.reddit.com/r/{}/top"
SUMMARY_CHARS = 300


class Reddit:
    name = NAME

    def __init__(
        self,
        client_id: str,
        client_secret: str,
        subreddits: list[str],
        user_agent: str,
        limit: int = 25,
        timeout: float = 30,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.client_id = client_id
        self.client_secret = client_secret
        self.subreddits = subreddits
        self.user_agent = user_agent
        self.limit = limit
        self.timeout = timeout
        self.transport = transport  # tests inject httpx.MockTransport

    def fetch(self, now: datetime) -> Any:
        """One app-only token, then one Listing per subreddit, in config order.

        A subreddit that fails (HTTP error such as private/banned/renamed, timeout, dropped
        connection, non-JSON body) is logged and left out; the Source fails only if every
        subreddit does.
        """
        headers = {"User-Agent": self.user_agent}
        with httpx.Client(headers=headers, timeout=self.timeout, transport=self.transport) as client:
            response = client.post(
                TOKEN_URL,
                data={"grant_type": "client_credentials"},
                auth=(self.client_id, self.client_secret),
            )
            response.raise_for_status()
            client.headers["Authorization"] = f"Bearer {response.json()['access_token']}"
            listings = []
            error: Exception | None = None
            for subreddit in self.subreddits:
                # raw_json=1: otherwise Reddit HTML-escapes &, < and > in titles, text and URLs.
                # With it the text arrives as written, so parse must not decode entities.
                params: dict[str, str | int] = {"t": "day", "limit": self.limit, "raw_json": 1}
                try:
                    response = client.get(TOP_URL.format(subreddit), params=params)
                    response.raise_for_status()
                    listings.append(response.json())
                except (httpx.HTTPStatusError, httpx.TransportError, ValueError) as e:
                    log.warning("Reddit: r/%s skipped: %r", subreddit, e)
                    error = e
        if error is not None and not listings:
            raise error
        return listings

    def parse(self, raw: Any) -> list[Item]:
        """``raw`` is a list of Listing responses, one per subreddit."""
        items = []
        for listing in raw:
            for child in listing["data"]["children"]:
                post = child["data"]
                permalink = SITE + post["permalink"]
                items.append(
                    Item(
                        source=NAME,
                        title=_one_line(post["title"]),
                        url=permalink if post.get("is_self") else _absolute(post["url"]),
                        published=datetime.fromtimestamp(post["created_utc"], UTC),
                        summary=_snippet(post.get("selftext")),
                        engagement=post["score"],
                        discussion_url=permalink,
                    )
                )
        return items


def _absolute(url: str) -> str:
    """A crosspost of a self post carries its parent's permalink as a relative url."""
    return SITE + url if url.startswith("/") else url


def _one_line(text: str) -> str:
    return " ".join(text.split())


def _snippet(markdown: str | None) -> str | None:
    text = _one_line(markdown or "")
    if len(text) <= SUMMARY_CHARS:
        return text or None
    return text[: SUMMARY_CHARS - 1].rstrip() + "…"


def create(settings: dict[str, Any], config: Config) -> Reddit:
    client_id = config.secret("REDDIT_CLIENT_ID")
    client_secret = config.secret("REDDIT_CLIENT_SECRET")
    if not client_id or not client_secret:
        raise SourceSkipped("no credentials")
    missing = [key for key in ("subreddits", "user_agent") if not settings.get(key)]
    if missing:
        raise ValueError(f"[sources.reddit] in config.toml needs: {', '.join(missing)}")
    return Reddit(
        client_id=client_id,
        client_secret=client_secret,
        subreddits=list(settings["subreddits"]),
        user_agent=str(settings["user_agent"]),
        limit=int(settings.get("posts_per_subreddit", 25)),
    )
