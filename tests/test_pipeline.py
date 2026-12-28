"""Pipeline seam: build_digest(items, now, store, embedder, llm) -> Digest.

No embedder is wired yet (#4) and these tests pass no LLM, so Stories come from
canonical-URL merging and Picks come from the no-LLM fallback. LLM Picks: test_llm_picks.py.
"""

import pytest

from ai_news.pipeline import PipelineSettings, build_digest
from tests.conftest import NOW, make_item

SETTINGS = PipelineSettings(authority={"OpenAI": 3, "Hacker News": 1, "Reddit": 1})


def digest_of(items, store, settings=SETTINGS):
    return build_digest(items, NOW, store, embedder=None, llm=None, settings=settings)


def pick_urls(digest):
    return [p.story.seed.url for p in digest.picks]


def test_items_older_than_the_window_are_dropped(store):
    fresh = make_item(url="https://example.com/fresh", hours_ago=35)
    stale = make_item(url="https://example.com/stale", hours_ago=48)

    digest = digest_of([fresh, stale], store)

    assert pick_urls(digest) == ["https://example.com/fresh"]
    assert digest.footer.item_count == 1


SAME_STORY_URLS = [
    ("https://example.com/post", "https://WWW.Example.COM/post"),
    ("https://example.com/post", "https://example.com/post/"),
    ("https://example.com/post", "https://example.com/post#comments"),
    ("https://example.com/post", "http://example.com/post"),
    ("https://example.com/post", "https://example.com/post?utm_source=hn&utm_medium=x"),
    ("https://example.com/post?id=3", "https://example.com/post?gclid=x&id=3&fbclid=abc"),
    ("https://arxiv.org/abs/2412.01234", "https://arxiv.org/pdf/2412.01234v2"),
    ("https://arxiv.org/abs/2412.01234v1", "https://arxiv.org/pdf/2412.01234.pdf"),
    ("https://arxiv.org/abs/2412.01234", "https://huggingface.co/papers/2412.01234"),
    ("https://github.com/Foo/Bar", "https://github.com/foo/bar"),
    ("https://github.com/Foo/Bar/issues", "https://www.github.com/foo/bar/issues"),
]


def test_a_github_repo_story_keeps_the_link_as_the_source_gave_it(store):
    digest = digest_of(
        [
            make_item(source="Hacker News", url="https://github.com/Foo/Bar"),
            make_item(source="Reddit", url="https://github.com/foo/bar"),
        ],
        store,
    )

    assert [i.url for i in digest.picks[0].story.items] == ["https://github.com/Foo/Bar", "https://github.com/foo/bar"]


@pytest.mark.parametrize(("a", "b"), SAME_STORY_URLS)
def test_url_identical_items_merge_into_one_story(store, a, b):
    digest = digest_of([make_item(source="Hacker News", url=a), make_item(source="Reddit", url=b)], store)

    assert digest.footer.story_count == 1
    assert len(digest.picks[0].story.items) == 2


@pytest.mark.parametrize(
    ("a", "b"),
    [
        ("https://example.com/post?id=3", "https://example.com/post?id=4"),
        ("https://example.com/a", "https://other.com/a"),
        ("https://arxiv.org/abs/2412.01234", "https://arxiv.org/abs/2412.01235"),
        # Only the owner and repo are case-insensitive on GitHub; file paths are not.
        ("https://github.com/foo/bar/blob/main/README.md", "https://github.com/foo/bar/blob/main/readme.md"),
        ("https://example.com/Post", "https://example.com/post"),
    ],
)
def test_different_urls_stay_separate_stories(store, a, b):
    digest = digest_of([make_item(url=a), make_item(url=b)], store)

    assert digest.footer.story_count == 2


def test_reposts_within_one_source_count_as_one_distinct_source(store):
    url = "https://example.com/launch"
    items = [
        make_item(source="Reddit", url=url, title="r/LocalLLaMA post"),
        make_item(source="Reddit", url=url, title="r/OpenAI crosspost"),
        make_item(source="Reddit", url=url, title="r/singularity crosspost"),
        make_item(source="Hacker News", url=url),
    ]

    story = digest_of(items, store).picks[0].story

    assert len(story.items) == 4
    assert story.distinct_sources == 2


def test_more_distinct_sources_rank_higher(store):
    single = make_item(source="Hacker News", url="https://example.com/single")
    covered = [
        make_item(source="Hacker News", url="https://example.com/covered"),
        make_item(source="Reddit", url="https://example.com/covered"),
    ]

    digest = digest_of([single, *covered], store)

    assert pick_urls(digest) == ["https://example.com/covered", "https://example.com/single"]


def test_higher_authority_story_outranks_an_otherwise_equal_one(store):
    forum = make_item(source="Hacker News", url="https://example.com/forum")
    lab = make_item(source="OpenAI", url="https://openai.com/index/launch")

    digest = digest_of([forum, lab], store)

    assert pick_urls(digest) == ["https://openai.com/index/launch", "https://example.com/forum"]
    assert digest.picks[0].story.authority == 3


def test_story_authority_is_the_max_over_its_items(store):
    url = "https://openai.com/index/launch"
    items = [make_item(source="Hacker News", url=url), make_item(source="OpenAI", url=url)]

    story = digest_of(items, store).picks[0].story

    assert story.authority == 3
    assert story.seed.source == "OpenAI"


def test_score_halves_every_24_hours_of_age(store):
    fresh = make_item(source="Hacker News", url="https://example.com/fresh", hours_ago=0)
    day_old = make_item(source="Hacker News", url="https://example.com/day-old", hours_ago=24)

    digest = digest_of([day_old, fresh], store)

    # One Distinct Source, Authority 1: (3*1 + 1) = 4, then 4 * 0.5 after a day.
    assert [p.story.score for p in digest.picks] == [pytest.approx(4.0), pytest.approx(2.0)]


def test_age_is_taken_from_the_newest_item(store):
    url = "https://example.com/developing"
    items = [
        make_item(source="Hacker News", url=url, hours_ago=30),
        make_item(source="Hacker News", url=url, hours_ago=6),
    ]

    story = digest_of(items, store).picks[0].story

    assert story.age_hours == pytest.approx(6)
    assert story.score == pytest.approx(4 * 0.5 ** (6 / 24))


def test_top_60_stories_become_candidates_and_top_7_become_picks(store):
    items = [make_item(url=f"https://example.com/{n}", hours_ago=n / 3, title=f"Story {n}") for n in range(70)]

    digest = digest_of(items, store)

    assert digest.footer.story_count == 70
    assert digest.footer.candidate_count == 60
    assert [s.seed.title for s in digest.candidates] == [f"Story {n}" for n in range(60)]
    assert [p.headline for p in digest.picks] == [f"Story {n}" for n in range(7)]
    assert all(p.blurb is None for p in digest.picks)


def test_quiet_day_yields_a_digest_with_no_picks(store):
    digest = digest_of([], store)

    assert digest.picks == []
    assert digest.footer.item_count == 0


def test_without_an_llm_the_footer_says_picks_are_by_score(store):
    digest = digest_of([make_item()], store)

    assert any("top Stories by score" in note for note in digest.footer.notes)


@pytest.mark.parametrize("bad_url", ["https://a.com:99999/x", "https://[bad/x"])
def test_an_unparseable_url_does_not_stop_the_run(store, bad_url):
    items = [make_item(url=bad_url, title="Odd link"), make_item(url="https://example.com/ok", title="Fine")]

    digest = digest_of(items, store)

    assert digest.footer.story_count == 2
    assert {p.headline for p in digest.picks} == {"Odd link", "Fine"}


def test_a_ref_query_param_is_kept_because_it_can_change_the_page(store):
    items = [
        make_item(url="https://github.com/o/r/tree/x?ref=main"),
        make_item(url="https://github.com/o/r/tree/x"),
    ]

    assert digest_of(items, store).footer.story_count == 2
