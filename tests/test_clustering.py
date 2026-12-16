"""Pipeline seam: embedding clustering of Items into Stories.

A fake embedder maps each Item's title (the first line of its embed text) to a fixed
vector, so each test decides which Items are similar.
"""

from collections.abc import Sequence
from dataclasses import replace

import pytest

from ai_news.pipeline import PipelineSettings, build_digest
from tests.conftest import NOW, make_item

SETTINGS = PipelineSettings(authority={"OpenAI": 3, "Hacker News": 1, "Reddit": 1}, similarity_threshold=0.85)


class FakeEmbedder:
    def __init__(self, vectors: dict[str, list[float]]):
        self.vectors = vectors
        self.texts: list[str] = []

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        self.texts += texts
        return [self.vectors[t.split("\n")[0]] for t in texts]


def digest_of(items, store, vectors, settings=SETTINGS):
    return build_digest(items, NOW, store, embedder=FakeEmbedder(vectors), llm=None, settings=settings)


def test_similar_items_from_different_sources_merge_and_raise_distinct_sources(store):
    items = [
        make_item(source="Hacker News", url="https://news.example.com/a", title="Claude 9 is out"),
        make_item(source="Reddit", url="https://blog.example.com/b", title="Anthropic ships Claude 9"),
    ]
    vectors = {"Claude 9 is out": [1.0, 0.0, 0.0], "Anthropic ships Claude 9": [0.95, 0.1, 0.0]}

    digest = digest_of(items, store, vectors)

    assert digest.footer.story_count == 1
    story = digest.stories[0]
    assert len(story.items) == 2
    assert story.distinct_sources == 2


def test_dissimilar_items_stay_separate_stories(store):
    items = [
        make_item(source="Hacker News", url="https://a.example.com/x", title="Claude 9 is out"),
        make_item(source="Reddit", url="https://b.example.com/y", title="New GPU benchmark"),
    ]
    vectors = {"Claude 9 is out": [1.0, 0.0, 0.0], "New GPU benchmark": [0.0, 1.0, 0.0]}

    digest = digest_of(items, store, vectors)

    assert digest.footer.story_count == 2
    assert all(s.distinct_sources == 1 for s in digest.stories)


def test_the_higher_authority_item_becomes_the_seed_even_if_published_later(store):
    items = [
        make_item(source="Hacker News", url="https://news.example.com/a", hours_ago=10, title="HN: Claude 9"),
        make_item(source="OpenAI", url="https://openai.com/index/x", hours_ago=2, title="Lab: Claude 9"),
        make_item(source="Reddit", url="https://reddit.example.com/c", hours_ago=12, title="Reddit: Claude 9"),
    ]
    vectors = {"HN: Claude 9": [1.0, 0.0], "Lab: Claude 9": [0.99, 0.05], "Reddit: Claude 9": [0.98, 0.1]}

    story = digest_of(items, store, vectors).stories[0]

    assert story.seed.source == "OpenAI"
    # Then Authority ties broken by published time: the earlier Reddit Item first.
    assert [i.source for i in story.items] == ["OpenAI", "Reddit", "Hacker News"]


def test_a_similarity_exactly_at_the_threshold_joins(store):
    settings = PipelineSettings(similarity_threshold=0.8)
    items = [
        make_item(source="Hacker News", url="https://a.example.com/x", hours_ago=2, title="first"),
        make_item(source="Reddit", url="https://b.example.com/y", hours_ago=1, title="second"),
    ]
    # cosine([1, 0], [0.8, 0.6]) = 0.8
    vectors = {"first": [1.0, 0.0], "second": [0.8, 0.6]}

    assert digest_of(items, store, vectors, settings).footer.story_count == 1


def test_a_similarity_just_below_the_threshold_stays_apart(store):
    settings = PipelineSettings(similarity_threshold=0.8)
    items = [
        make_item(source="Hacker News", url="https://a.example.com/x", hours_ago=2, title="first"),
        make_item(source="Reddit", url="https://b.example.com/y", hours_ago=1, title="second"),
    ]
    # cosine([1, 0], [0.79, 0.6131]) ~= 0.79
    vectors = {"first": [1.0, 0.0], "second": [0.79, 0.6131]}

    assert digest_of(items, store, vectors, settings).footer.story_count == 2


def test_the_story_mean_vector_updates_on_join_and_is_exposed(store):
    settings = PipelineSettings(similarity_threshold=0.9)
    items = [
        make_item(source="Hacker News", url="https://a.example.com/x", hours_ago=3, title="a"),
        make_item(source="Reddit", url="https://b.example.com/y", hours_ago=2, title="b"),
        make_item(source="Lobsters", url="https://c.example.com/z", hours_ago=1, title="c"),
    ]
    # b is at 0.902 to a and joins. c is only 0.82 to a, but 0.93 to the mean of a and b.
    vectors = {"a": [1.0, 0.0], "b": [0.9, 0.43], "c": [0.8192, 0.5736]}

    digest = digest_of(items, store, vectors, settings)

    assert digest.footer.story_count == 1
    assert digest.stories[0].vector == pytest.approx([0.9064, 0.3345], abs=1e-4)


def test_an_item_joins_the_most_similar_story(store):
    items = [
        make_item(source="OpenAI", url="https://openai.com/index/one", title="one"),
        make_item(source="OpenAI", url="https://openai.com/index/two", title="two"),
        make_item(source="Reddit", url="https://reddit.example.com/r", title="closer to two"),
    ]
    vectors = {"one": [1.0, 0.0], "two": [0.0, 1.0], "closer to two": [0.5, 0.86]}
    settings = PipelineSettings(authority={"OpenAI": 3}, similarity_threshold=0.5)

    stories = digest_of(items, store, vectors, settings).stories

    two = next(s for s in stories if s.seed.title == "two")
    assert [i.title for i in two.items] == ["two", "closer to two"]


def test_url_identical_items_stay_together_even_when_their_titles_differ(store):
    url = "https://example.com/launch"
    items = [
        make_item(source="Hacker News", url=url, title="a launch"),
        make_item(source="Reddit", url=url, title="something unrelated"),
    ]
    vectors = {"a launch": [1.0, 0.0], "something unrelated": [0.0, 1.0]}

    assert digest_of(items, store, vectors).footer.story_count == 1


def test_items_are_embedded_from_title_plus_the_first_200_summary_characters(store):
    embedder = FakeEmbedder({"Claude 9": [1.0, 0.0]})
    item = replace(make_item(title="Claude 9"), summary="x" * 500)

    build_digest([item], NOW, store, embedder=embedder, llm=None, settings=SETTINGS)

    assert embedder.texts == ["Claude 9\n" + "x" * 200]


def test_stories_get_ids_stable_within_a_run(store):
    items = [make_item(url=f"https://example.com/{n}", hours_ago=n, title=f"t{n}") for n in range(3)]
    vectors = {f"t{n}": [float(n == k) for k in range(3)] for n in range(3)}

    stories = digest_of(items, store, vectors).stories

    assert [s.id for s in stories] == ["s1", "s2", "s3"]
    assert [s.seed.title for s in stories] == ["t0", "t1", "t2"]


def test_each_item_carries_its_similarity_to_the_story(store):
    items = [
        make_item(source="Hacker News", url="https://a.example.com/x", hours_ago=2, title="a"),
        make_item(source="Reddit", url="https://b.example.com/y", hours_ago=1, title="b"),
    ]
    vectors = {"a": [1.0, 0.0], "b": [0.0, 1.0]}
    settings = PipelineSettings(similarity_threshold=0.0)

    story = digest_of(items, store, vectors, settings).stories[0]

    # The mean is at 45 degrees to both.
    assert story.similarities == pytest.approx([0.7071, 0.7071], abs=1e-4)


def test_an_embedder_returning_the_wrong_number_of_vectors_fails_clearly(store):
    class ShortEmbedder:
        def embed(self, texts: Sequence[str]) -> list[list[float]]:
            return [[1.0, 0.0]]

    items = [make_item(url="https://example.com/a"), make_item(url="https://example.com/b")]

    with pytest.raises(AssertionError, match="embedder returned 1 vectors for 2 Items"):
        build_digest(items, NOW, store, embedder=ShortEmbedder(), llm=None, settings=SETTINGS)
