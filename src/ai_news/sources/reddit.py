"""Reddit: top posts of the day from a list of subreddits, via app-only OAuth.

All subreddits together are one Source (GLOSSARY: Source), so a crosspost of the same
link into several subreddits counts once toward Distinct Sources.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

import httpx

from ai_news.models import Item
from ai_news.sources import SourceSkipped

if TYPE_CHECKING:
    from ai_news.config import Config

NAME = "Reddit"
SITE = "https://www.reddit.com"
TOKEN_URL = "https://www.reddit.com/api/v1/access_token"
TOP_URL = "https://oauth.reddit.com/r/{}/top"
# Reddit asks for "<platform>:<app id>:<version> (by /u/<user>)"; set your own in config.
DEFAULT_USER_AGENT = "python:ai-news-digest:0.1 (personal daily AI news digest)"
SUMMARY_CHARS = 300
DEFAULT_SUBREDDITS = ["LocalLLaMA", "MachineLearning", "singularity", "OpenAI", "ClaudeAI"]


class Reddit:
    name = NAME

    def __init__(
        self,
        client_id: str,
        client_secret: str,
        subreddits: list[str],
        user_agent: str = DEFAULT_USER_AGENT,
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
        """One app-only token, then one Listing per subreddit, in config order."""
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
            for subreddit in self.subreddits:
                response = client.get(TOP_URL.format(subreddit), params={"t": "day", "limit": self.limit})
                response.raise_for_status()
                listings.append(response.json())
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
                        title=post["title"],
                        url=permalink if post.get("is_self") else post["url"],
                        published=datetime.fromtimestamp(post["created_utc"], UTC),
                        summary=_snippet(post.get("selftext")),
                        engagement=post["score"],
                        discussion_url=permalink,
                    )
                )
        return items


def _snippet(text: str | None) -> str | None:
    text = " ".join((text or "").split())
    if len(text) <= SUMMARY_CHARS:
        return text or None
    return text[: SUMMARY_CHARS - 1].rstrip() + "…"


def create(settings: dict[str, Any], config: Config) -> Reddit:
    client_id = config.secret("REDDIT_CLIENT_ID")
    client_secret = config.secret("REDDIT_CLIENT_SECRET")
    if not client_id or not client_secret:
        raise SourceSkipped("no credentials")
    return Reddit(
        client_id=client_id,
        client_secret=client_secret,
        subreddits=list(settings.get("subreddits", DEFAULT_SUBREDDITS)),
        user_agent=str(settings.get("user_agent", DEFAULT_USER_AGENT)),
        limit=int(settings.get("posts_per_subreddit", 25)),
    )
