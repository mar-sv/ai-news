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


def pick(story_id, headline=None, blurb="Why it matters.", big=False):
    return {"story_id": story_id, "headline": headline or f"Headline {story_id}", "blurb": blurb, "big": big}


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
    assert "paper" not in llm.calls[0]["system"].lower()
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
    assert "final big call" in call["system"].lower()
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
    assert "score" not in system and "big_candidate" not in system


@pytest.mark.parametrize("missing", [None, "", "   "])
def test_a_missing_or_blank_headline_becomes_the_seed_title_and_blurb_none(store, missing):
    entry = {"story_id": "s2", "big": False}
    if missing is not None:
        entry |= {"headline": missing, "blurb": missing}

    digest = digest_with(store, FakeLLM({"picks": [entry]}))

    [only] = digest.picks
    assert only.headline == "Story 2"
    assert only.blurb is None
