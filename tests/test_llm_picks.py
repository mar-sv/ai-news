"""Pipeline seam with a fake LLM: Claude chooses the Picks using the Profile.

Candidate ids are ``s1``, ``s2``, ... in score order, so a canned reply can name them.
"""

import json

import pytest

from ai_news.pipeline import PipelineSettings, build_digest
from tests.conftest import NOW, make_item

PROFILE = "# My interests\n\n- agents & AI tooling\n- skip: funding rounds\n"
SETTINGS = PipelineSettings(authority={"OpenAI": 3, "Hacker News": 1, "Reddit": 1}, profile=PROFILE)


class FakeLLM:
    """Returns a canned reply (a dict is sent as JSON) or raises; records each call."""

    def __init__(self, reply=None, error=None):
        self.reply = reply
        self.error = error
        self.calls = []

    def complete(self, system, prompt, schema):
        self.calls.append({"system": system, "prompt": prompt, "schema": schema})
        if self.error:
            raise self.error
        return self.reply if isinstance(self.reply, str) else json.dumps(self.reply)


def pick(story_id, headline=None, blurb="Why it matters.", big=False, also=()):
    """A Pick of one Story, or of several when ``also`` names more."""
    headline = headline or f"Headline {story_id}"
    return {"story_ids": [story_id, *also], "headline": headline, "blurb": blurb, "big": big}


def ranked_items(n):
    """``n`` single-Item Stories; Story k (1-based) is titled "Story k" and ranks k-th."""
    return [make_item(url=f"https://example.com/{k}", hours_ago=k, title=f"Story {k}") for k in range(1, n + 1)]


def digest_with(store, llm, items=None, settings=SETTINGS):
    return build_digest(ranked_items(10) if items is None else items, NOW, store, llm=llm, settings=settings)


def seed_titles(picks):
    return [p.story.seed.title for p in picks]


def test_the_llm_chooses_picks_with_its_headlines_and_blurbs_in_its_order(store):
    llm = FakeLLM({"picks": [pick("s3", "Third, rewritten", "It matters."), pick("s1")]})

    digest = digest_with(store, llm)

    assert seed_titles(digest.picks) == ["Story 3", "Story 1"]
    assert digest.picks[0].headline == "Third, rewritten"
    assert digest.picks[0].blurb == "It matters."
    assert digest.big_stories == []
    assert not any("by score" in note for note in digest.footer.notes)


def test_a_pick_flagged_big_goes_only_to_big_stories(store):
    llm = FakeLLM({"picks": [pick("s2"), pick("s5", big=True), pick("s1")]})

    digest = digest_with(store, llm)

    assert seed_titles(digest.big_stories) == ["Story 5"]
    assert seed_titles(digest.picks) == ["Story 2", "Story 1"]


def test_unknown_and_duplicate_story_ids_are_ignored(store):
    llm = FakeLLM({"picks": [pick("s99"), pick("s2"), pick("bogus"), pick("s2", "Again"), pick("s4")]})

    digest = digest_with(store, llm)

    assert seed_titles(digest.picks) == ["Story 2", "Story 4"]
    assert digest.picks[0].headline == "Headline s2"


def test_at_most_seven_picks_are_kept_counting_big_stories(store):
    llm = FakeLLM({"picks": [pick("s1", big=True)] + [pick(f"s{k}") for k in range(2, 11)]})

    digest = digest_with(store, llm)

    assert len(digest.big_stories) + len(digest.picks) == 7
    assert seed_titles(digest.picks) == [f"Story {k}" for k in range(2, 8)]


def test_with_no_candidates_the_llm_is_not_called(store):
    llm = FakeLLM({"picks": []})

    digest = digest_with(store, llm, items=[])

    assert llm.calls == []
    assert digest.picks == [] and digest.big_stories == []
    assert digest.footer.notes == []
    assert digest.llm_request == {} and digest.llm_reply is None


def test_an_arxiv_link_from_an_ordinary_source_is_ordinary_news(store):
    llm = FakeLLM({"picks": [pick("s1")]})

    digest = digest_with(store, llm, items=[make_item(url="https://arxiv.org/abs/2612.00001", title="A paper")])

    assert seed_titles(digest.picks) == ["A paper"]
    assert "paper pick" not in llm.calls[0]["system"].lower()
    assert "paper" not in json.dumps(llm.calls[0]["schema"])


def test_zero_picks_is_a_valid_quiet_day_not_a_failure(store):
    digest = digest_with(store, FakeLLM({"picks": []}))

    assert digest.picks == []
    assert digest.big_stories == []
    assert digest.footer.notes == []


@pytest.mark.parametrize(
    "llm",
    [
        FakeLLM(error=RuntimeError("529 overloaded")),
        FakeLLM("Sure! Here are the picks: s1, s2"),
        FakeLLM({"choices": ["s1"]}),
        FakeLLM("[]"),
    ],
    ids=["error", "not-json", "wrong-shape", "not-an-object"],
)
def test_llm_failure_falls_back_to_top_seven_by_score_and_says_so(store, llm):
    digest = digest_with(store, llm)

    assert seed_titles(digest.picks) == [f"Story {k}" for k in range(1, 8)]
    assert [p.headline for p in digest.picks] == [f"Story {k}" for k in range(1, 8)]
    assert all(p.blurb is None for p in digest.picks)
    assert digest.big_stories == []
    assert any("LLM call failed" in note for note in digest.footer.notes)


def test_without_an_llm_picks_are_by_score_and_the_footer_says_no_llm(store):
    digest = digest_with(store, None)

    assert seed_titles(digest.picks) == [f"Story {k}" for k in range(1, 8)]
    assert any("No LLM configured" in note for note in digest.footer.notes)


def test_the_llm_gets_the_profile_verbatim_and_every_candidate(store):
    llm = FakeLLM({"picks": []})

    digest_with(store, llm)

    [call] = llm.calls
    assert PROFILE in call["prompt"]
    assert all(f'"Story {k}"' in call["prompt"] for k in range(1, 11))
    assert "quality over quota" in call["system"].lower()
    assert "big story" in call["system"].lower()
    assert call["schema"]["properties"]["picks"]["type"] == "array"


def candidates_sent(call):
    """The Candidate list the LLM was shown (the JSON between the <candidates> tags)."""
    body = call["prompt"].split("<candidates>", 1)[1].split("</candidates>", 1)[0]
    return {c["id"]: c for c in json.loads(body)}


def test_each_candidate_is_described_with_plain_facts_and_no_score(store):
    url = "https://openai.com/index/model-x"
    long_summary = "Model X is out. " * 40
    items = [
        make_item(source="OpenAI", url=url, title="Introducing Model X", summary=long_summary),
        make_item(source="Hacker News", url=url, title="Model X (openai.com)", engagement=812, hours_ago=5),
        make_item(source="Reddit", url=url, title="Model X just dropped"),
        make_item(source="Hacker News", url="https://example.com/minor", title="A minor thing", hours_ago=20.4),
    ]
    llm = FakeLLM({"picks": []})

    digest_with(store, llm, items=items)

    sent = candidates_sent(llm.calls[0])
    big, minor = sent["s1"], sent["s2"]
    assert big["title"] == "Introducing Model X"
    assert [(i["source"], i["title"]) for i in big["items"]] == [
        ("OpenAI", "Introducing Model X"),
        ("Hacker News", "Model X (openai.com)"),
        ("Reddit", "Model X just dropped"),
    ]
    assert big["items"][0]["summary"].startswith("Model X is out.")
    assert len(big["items"][0]["summary"]) <= 200
    assert [i["engagement"] for i in big["items"]] == [None, 812, None]
    assert (big["age_hours"], minor["age_hours"]) == (1, 20)  # of the newest Item, in whole hours
    assert set(big) == {"id", "title", "age_hours", "items"}
    system = llm.calls[0]["system"].lower()
    assert "engagement" in system and "age_hours" in system
    assert "seen trending" in system  # its Items have no real date
    assert "score" not in system and "big_candidate" not in system


@pytest.mark.parametrize("missing", [None, "", "   "])
def test_a_missing_or_blank_headline_becomes_the_seed_title_and_blurb_none(store, missing):
    entry = {"story_ids": ["s2"], "big": False}
    if missing is not None:
        entry |= {"headline": missing, "blurb": missing}

    digest = digest_with(store, FakeLLM({"picks": [entry]}))

    [only] = digest.picks
    assert only.headline == "Story 2"
    assert only.blurb is None


def same_event_items():
    """One event from two Sources under different URLs: s1 is OpenAI's post, s2 is news, s3 is Hacker News."""
    return [
        make_item(source="OpenAI", url="https://openai.com/index/model-x", title="Introducing Model X", hours_ago=9),
        make_item(source="Reddit", url="https://example.com/other", title="Other news", hours_ago=2),
        make_item(source="Hacker News", url="https://blog.example.com/x", title="Model X", hours_ago=8, engagement=398),
    ]


def test_stories_about_the_same_event_become_one_pick_led_by_the_highest_authority(store):
    # The LLM names the Hacker News Story first; the official post still leads.
    llm = FakeLLM({"picks": [pick("s3", "Model X is out", also=["s1"]), pick("s2")]})

    digest = digest_with(store, llm, items=same_event_items())

    combined, other = digest.picks
    assert combined.headline == "Model X is out"
    assert [i.title for i in combined.story.items] == ["Introducing Model X", "Model X"]
    assert combined.story.distinct_sources == 2
    assert combined.story.authority == 3
    assert combined.story.age_hours == pytest.approx(8)
    assert [s.id for s in combined.stories] == ["s1", "s3"]
    assert seed_titles([other]) == ["Other news"]
    assert [len(s.items) for s in digest.stories] == [1, 1, 1]  # the run's own Stories are left as they were


def test_with_equal_authority_the_higher_scoring_story_leads(store):
    digest = digest_with(store, FakeLLM({"picks": [pick("s4", also=["s2"])]}))

    assert [s.id for s in digest.picks[0].stories] == ["s2", "s4"]


def test_a_combined_pick_uses_one_slot(store):
    entries = [pick("s1", also=["s2", "s3"])] + [pick(f"s{k}") for k in range(4, 11)]

    digest = digest_with(store, FakeLLM({"picks": entries}))

    assert [[s.id for s in p.stories] for p in digest.picks] == [["s1", "s2", "s3"]] + [[f"s{k}"] for k in range(4, 10)]


def test_bad_ids_in_a_combined_pick_are_ignored_and_the_rest_kept(store, caplog):
    entries = [
        pick("s1"),
        pick("s99", "Kept", also=["s2", "s2", "s1", 7, "s3"]),
        pick("s1", "Nothing left", also=["bogus"]),
    ]

    digest = digest_with(store, FakeLLM({"picks": entries}))

    assert [(p.headline, [s.id for s in p.stories]) for p in digest.picks] == [
        ("Headline s1", ["s1"]),
        ("Kept", ["s2", "s3"]),
    ]
    assert "s99" in caplog.text


@pytest.mark.parametrize("ids", [None, "s2", [], {"id": "s2"}], ids=["missing", "string", "empty", "object"])
def test_a_pick_without_a_list_of_ids_is_dropped(store, ids):
    digest = digest_with(store, FakeLLM({"picks": [{**pick("s1"), "story_ids": ids}, pick("s3")]}))

    assert seed_titles(digest.picks) == ["Story 3"]


def test_the_llm_is_told_to_combine_the_same_event_only(store):
    llm = FakeLLM({"picks": []})

    digest_with(store, llm)

    system = llm.calls[0]["system"].lower()
    assert "same event" in system and "follow-up" in system
    assert "different repos" in system and "roundup" in system  # the real Claude once bundled two repos
    entry = llm.calls[0]["schema"]["properties"]["picks"]["items"]
    assert entry["properties"]["story_ids"]["type"] == "array"
    assert "story_ids" in entry["required"]


def test_fallback_picks_are_not_combined(store):
    digest = digest_with(store, None, items=same_event_items())

    assert [len(p.stories) for p in digest.picks] == [1, 1, 1]
