"""Render seam: Digest -> HTML. Checks content and links, not exact markup."""

from dataclasses import replace
from datetime import date
from html.parser import HTMLParser

from ai_news.models import Digest, Footer, Pick, Story
from ai_news.render import render
from tests.conftest import make_item


class Page(HTMLParser):
    """Collects visible text, (link text, href) pairs and heading texts."""

    def __init__(self, html: str) -> None:
        super().__init__()
        self.text_parts: list[str] = []
        self.links: list[tuple[str, str]] = []
        self.tags: set[str] = set()
        self.headings: list[str] = []
        self._href: str | None = None
        self._heading: list[str] | None = None
        self._link_text: list[str] = []
        self.feed(html)

    def handle_starttag(self, tag, attrs):
        self.tags.add(tag)
        if tag in ("h1", "h2", "h3"):
            self._heading = []
        if tag == "a":
            self._href = dict(attrs).get("href")
            self._link_text = []

    def handle_endtag(self, tag):
        if tag in ("h1", "h2", "h3") and self._heading is not None:
            self.headings.append(" ".join("".join(self._heading).split()))
            self._heading = None
        if tag == "a" and self._href is not None:
            self.links.append((" ".join("".join(self._link_text).split()), self._href))
            self._href = None

    def handle_data(self, data):
        self.text_parts.append(data)
        if self._heading is not None:
            self._heading.append(data)
        if self._href is not None:
            self._link_text.append(data)

    @property
    def text(self) -> str:
        return " ".join(" ".join(self.text_parts).split())


def a_digest(**footer) -> Digest:
    seed = make_item(source="OpenAI", url="https://openai.com/index/launch", title="Model X & friends")
    hn = make_item(
        source="Hacker News",
        url="https://openai.com/index/launch",
        engagement=812,
        discussion_url="https://news.ycombinator.com/item?id=1",
    )
    reddit = make_item(source="Reddit", url="https://reddit.com/r/LocalLLaMA/comments/x", engagement=95)
    story = Story(items=[seed, hn, reddit], distinct_sources=3)
    return Digest(
        date=date(2026, 12, 15),
        picks=[Pick(story=story, headline="Model X ships")],
        footer=Footer(**footer),
    )


def test_pick_headline_links_to_the_seed_item():
    page = Page(render(a_digest()))

    assert ("Model X ships", "https://openai.com/index/launch") in page.links


def test_other_items_are_listed_as_source_and_engagement():
    page = Page(render(a_digest()))

    assert ("Hacker News · 812", "https://news.ycombinator.com/item?id=1") in page.links
    assert ("Reddit · 95", "https://reddit.com/r/LocalLLaMA/comments/x") in page.links


def test_blurb_is_shown_when_present():
    digest = a_digest()
    digest.picks[0].blurb = "Why it matters: it is fast."

    assert "Why it matters: it is fast." in Page(render(digest)).text


def test_footer_lists_failed_sources_and_counts():
    page = Page(
        render(a_digest(failed_sources=["Reddit", "DeepMind"], item_count=214, story_count=160, candidate_count=30))
    )

    assert "Reddit" in page.text and "DeepMind" in page.text
    assert "214 Items" in page.text
    assert "160 Stories" in page.text
    assert "30 Candidates" in page.text


def test_footer_notes_are_shown():
    page = Page(render(a_digest(notes=["No LLM: Picks are the top Stories by score."])))

    assert "No LLM: Picks are the top Stories by score." in page.text


def test_digest_with_no_picks_still_renders():
    page = Page(render(Digest(date=date(2026, 12, 15), footer=Footer(item_count=3))))

    assert "2026-12-15" in page.text
    assert "No Picks today" in page.text
    assert "3 Items" in page.text


def test_html_is_self_contained_and_escapes_headlines():
    digest = a_digest()
    digest.picks[0].headline = "Model <X> & co"
    html = render(digest)
    page = Page(html)

    assert not page.tags & {"link", "script", "style"}
    assert ("Model <X> & co", "https://openai.com/index/launch") in page.links
    assert "<!DOCTYPE html>" in html or "<!doctype html>" in html.lower()


def test_footer_lists_skipped_sources():
    page = Page(render(a_digest(skipped_sources=["Reddit (no credentials)"])))

    assert "Skipped Sources: Reddit (no credentials)" in page.text


def test_footer_lists_partial_sources():
    page = Page(render(a_digest(degraded_sources=["Anthropic (gave up loading https://www.anthropic.com/news/x)"])))

    assert "Partial Sources: Anthropic (gave up loading https://www.anthropic.com/news/x)" in page.text


def test_a_link_that_is_not_http_or_https_is_shown_as_plain_text():
    digest = a_digest()
    evil = make_item(source="Reddit", url="javascript:alert(1)", engagement=5)
    digest.picks[0].story.items[0] = replace(digest.picks[0].story.items[0], url="javascript:alert(document.cookie)")
    digest.picks[0].story.items.append(evil)
    page = Page(render(digest))

    assert not any(href.lower().startswith("javascript:") for _, href in page.links)
    assert "Model X ships" in page.text
    assert "Reddit · 5" in page.text
    assert ("Hacker News · 812", "https://news.ycombinator.com/item?id=1") in page.links


def test_big_stories_come_first_with_a_badge_and_their_blurb():
    digest = a_digest()
    big_seed = make_item(source="Anthropic", url="https://anthropic.com/news/big", title="Big one")
    digest.big_stories = [Pick(story=Story(items=[big_seed]), headline="Claude 9 ships", blurb="It changes things.")]
    page = Page(render(digest))

    assert ("Claude 9 ships", "https://anthropic.com/news/big") in page.links
    assert "It changes things." in page.text
    assert "Big Story" in page.text
    assert page.text.index("Big Story") < page.text.index("Claude 9 ships") < page.text.index("Model X ships")
    assert page.text.count("Big Story") == 1


def test_a_digest_with_only_big_stories_does_not_say_no_picks():
    big_seed = make_item(source="Anthropic", url="https://anthropic.com/news/big", title="Big one")
    digest = Digest(date=date(2026, 12, 15), big_stories=[Pick(story=Story(items=[big_seed]), headline="Big")])

    assert "No Picks today" not in Page(render(digest)).text


def a_paper_pick() -> Pick:
    hf = make_item(
        source="HF Daily Papers",
        url="https://arxiv.org/abs/2612.22942",
        title="Track Action Model",
        engagement=23,
        discussion_url="https://huggingface.co/papers/2612.22942",
    )
    return Pick(story=Story(items=[hf]), headline="A point tracker becomes a robot policy", blurb="Cheap to train.")


def test_paper_picks_get_a_papers_section_after_the_picks_and_before_the_footer():
    digest = a_digest(item_count=214)
    digest.paper_picks = [a_paper_pick()]
    page = Page(render(digest))

    assert ("A point tracker becomes a robot policy", "https://arxiv.org/abs/2612.22942") in page.links
    assert ("HF Daily Papers · 23", "https://huggingface.co/papers/2612.22942") in page.links
    assert "Cheap to train." in page.text
    assert "Papers" in page.headings
    text = page.text
    assert text.index("Model X ships") < text.index("Papers") < text.index("A point tracker") < text.index("214 Items")


def test_the_papers_section_is_omitted_without_paper_picks():
    assert "Papers" not in Page(render(a_digest())).headings
