"""Pipeline seam: novelty. A Story matching a Seen Story sent within the novelty window
is dropped, by any shared canonical URL or by mean-vector similarity at the clustering
threshold. Seen Stories are recorded by sending an earlier day's Digest.
"""

from collections.abc import Sequence
from datetime import timedelta

from ai_news.pipeline import PipelineSettings, build_digest
from tests.conftest import NOW, make_item
from tests.test_llm_picks import FakeLLM, pick

SETTINGS = PipelineSettings(authority={"Hacker News": 1, "Reddit": 1}, similarity_threshold=0.85, novelty_days=14)


class FakeEmbedder:
    def __init__(self, vectors: dict[str, list[float]]):
        self.vectors = vectors

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        return [self.vectors[t.split("\n")[0]] for t in texts]


def send_earlier(store, days_ago, items, embedder=None):
    """Build the Digest of ``days_ago`` days back and record its Picks as sent then."""
    then = NOW - timedelta(days=days_ago)
    shifted = [make_item(source=i.source, url=i.url, title=i.title, hours_ago=days_ago * 24 + 1) for i in items]
    digest = build_digest(shifted, then, store, embedder=embedder, settings=SETTINGS)
    store.add_seen_stories(digest.big_stories + digest.picks, sent_at=then)


def headlines(digest):
    return [p.headline for p in digest.picks]


def test_a_story_sharing_a_url_with_one_seen_10_days_ago_is_dropped(store):
    send_earlier(store, 10, [make_item(url="https://example.com/launch", title="Claude 9 is out")])
    today = [
        make_item(source="Reddit", url="https://www.example.com/launch/", title="Claude 9 discussion"),
        make_item(url="https://example.com/other", title="Something new"),
    ]

    digest = build_digest(today, NOW, store, settings=SETTINGS)

    assert headlines(digest) == ["Something new"]
    assert [s.seed.title for s in digest.seen] == ["Claude 9 discussion"]


def test_a_story_similar_to_one_seen_10_days_ago_is_dropped_though_its_urls_differ(store):
    vectors = {
        "Claude 9 is out": [1.0, 0.0, 0.0],
        "Anthropic ships Claude 9": [2.0, 0.2, 0.0],  # cosine ~0.995; not unit length
        "New GPU benchmark": [0.0, 1.0, 0.0],
    }
    embedder = FakeEmbedder(vectors)
    send_earlier(store, 10, [make_item(url="https://a.example.com/1", title="Claude 9 is out")], embedder)
    today = [
        make_item(source="Reddit", url="https://b.example.com/2", title="Anthropic ships Claude 9"),
        make_item(url="https://c.example.com/3", title="New GPU benchmark"),
    ]

    digest = build_digest(today, NOW, store, embedder=embedder, settings=SETTINGS)

    assert headlines(digest) == ["New GPU benchmark"]
    assert digest.footer.story_count == 2  # Seen Stories still count as Stories; just not Candidates
    assert digest.footer.candidate_count == 1


def test_a_story_below_the_similarity_threshold_is_kept(store):
    vectors = {"Claude 9 is out": [1.0, 0.0], "Claude 9 benchmarks": [0.8, 0.6]}  # cosine 0.8 < 0.85
    embedder = FakeEmbedder(vectors)
    send_earlier(store, 10, [make_item(url="https://a.example.com/1", title="Claude 9 is out")], embedder)

    digest = build_digest(
        [make_item(url="https://b.example.com/2", title="Claude 9 benchmarks")],
        NOW,
        store,
        embedder=embedder,
        settings=SETTINGS,
    )

    assert headlines(digest) == ["Claude 9 benchmarks"]


def test_a_story_seen_20_days_ago_is_kept(store):
    vectors = {"Claude 9 is out": [1.0, 0.0]}
    embedder = FakeEmbedder(vectors)
    send_earlier(store, 20, [make_item(url="https://example.com/launch", title="Claude 9 is out")], embedder)

    digest = build_digest(
        [make_item(url="https://example.com/launch", title="Claude 9 is out")],
        NOW,
        store,
        embedder=embedder,
        settings=SETTINGS,
    )

    assert headlines(digest) == ["Claude 9 is out"]
    assert digest.seen == []


def test_the_novelty_window_comes_from_settings(store):
    send_earlier(store, 10, [make_item(url="https://example.com/launch", title="Claude 9 is out")])
    settings = PipelineSettings(novelty_days=7)

    digest = build_digest([make_item(url="https://example.com/launch")], NOW, store, settings=settings)

    assert len(digest.picks) == 1


def test_build_digest_never_writes_the_store(store):
    send_earlier(store, 10, [make_item(url="https://example.com/launch", title="Claude 9 is out")])
    before = store.seen_stories(since=NOW - timedelta(days=365))

    build_digest([make_item(url="https://example.com/new", title="Fresh")], NOW, store, settings=SETTINGS)

    assert store.seen_stories(since=NOW - timedelta(days=365)) == before
    assert [s.headline for s in before] == ["Claude 9 is out"]


def test_each_combined_story_is_seen_with_its_own_urls_and_vector(store):
    # Cosine 0.8 to each other: a mean vector would describe neither.
    embedder = FakeEmbedder({"Official": [1.0, 0.0], "Coverage": [0.8, 0.6]})
    items = [make_item(url="https://a.example.com", title="Official"), make_item(url="https://b.com", title="Coverage")]
    llm = FakeLLM({"picks": [pick("s1", also=["s2"])]})
    digest = build_digest(items, NOW, store, embedder=embedder, llm=llm, settings=SETTINGS)

    store.add_seen_stories(digest.picks, sent_at=NOW)

    seen = store.seen_stories(since=NOW)
    assert {tuple(s.canonical_urls): s.vector for s in seen} == {
        tuple(s.canonical_urls): s.vector for s in digest.stories
    }
    assert sorted(s.vector or [] for s in seen) == [[0.8, 0.6], [1.0, 0.0]]


def test_a_seen_story_keeps_its_headline_urls_vector_distinct_sources_and_sent_time(store):
    embedder = FakeEmbedder({"Claude 9 is out": [1.0, 0.5]})
    items = [
        make_item(source="Hacker News", url="https://example.com/launch", title="Claude 9 is out"),
        make_item(source="Reddit", url="https://example.com/launch?utm_source=x", title="Claude 9 is out"),
    ]
    send_earlier(store, 3, items, embedder)

    [seen] = store.seen_stories(since=NOW - timedelta(days=14))

    assert seen.headline == "Claude 9 is out"
    assert seen.canonical_urls == ["https://example.com/launch"]
    assert seen.vector == [1.0, 0.5]
    assert seen.distinct_sources == 2
    assert seen.sent_at == NOW - timedelta(days=3)
    assert isinstance(seen.id, int)
