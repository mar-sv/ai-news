"""Reddit: top posts of the day from the subreddits in config, via app-only OAuth.

All subreddits together are one Source (GLOSSARY: Source), so a crosspost of the same
link into several subreddits counts once toward Distinct Sources.
"""

from __future__ import annotations

import html
import logging
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

import httpx

from ai_news.models import Item
from ai_news.sources import SourceSkipped
from ai_news.sources._text import unescaped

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

        A subreddit that answers with an HTTP error (private, banned, renamed) is logged
        and left out; the Source fails only if every subreddit does.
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
            error: httpx.HTTPStatusError | None = None
            for subreddit in self.subreddits:
                # raw_json=1: otherwise Reddit HTML-escapes &, < and > in titles, text and URLs.
                params: dict[str, str | int] = {"t": "day", "limit": self.limit, "raw_json": 1}
                response = client.get(TOP_URL.format(subreddit), params=params)
                try:
                    response.raise_for_status()
                except httpx.HTTPStatusError as e:
                    log.warning("Reddit: r/%s skipped: HTTP %s", subreddit, response.status_code)
                    error = e
                    continue
                listings.append(response.json())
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
                        title=unescaped(post["title"]) or post["title"],
                        url=permalink if post.get("is_self") else _absolute(html.unescape(post["url"])),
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


def _snippet(markdown: str | None) -> str | None:
    text = unescaped(markdown)
    if text is None or len(text) <= SUMMARY_CHARS:
        return text
    return text[: SUMMARY_CHARS - 1].rstrip() + "…"


def create(settings: dict[str, Any], config: Config) -> Reddit:
    client_id = config.secret("REDDIT_CLIENT_ID")
    client_secret = config.secret("REDDIT_CLIENT_SECRET")
    if not client_id or not client_secret:
        raise SourceSkipped("no credentials")
    return Reddit(
        client_id=client_id,
        client_secret=client_secret,
        subreddits=list(settings["subreddits"]),
        user_agent=str(settings["user_agent"]),
        limit=int(settings.get("posts_per_subreddit", 25)),
    )
