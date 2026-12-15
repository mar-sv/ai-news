"""Pipeline seam: paper Stories become Candidates by upvotes and reach the Paper Picks.

Candidate ids are ``s1``, ``s2``, ... in score order, so a canned reply can name them.
"""

from dataclasses import replace
from pathlib import Path

from ai_news.config import load_config
from ai_news.pipeline import PipelineSettings, build_digest
from tests.conftest import NOW, make_item
from tests.test_llm_picks import FakeLLM, candidates_sent, pick, seed_titles

SETTINGS = PipelineSettings(authority={"OpenAI": 3, "HF Daily Papers": 1.5, "Hacker News": 1})


def news(n):
    """``n`` single-Item OpenAI Stories, "News 1".."News n", each outscoring any paper below."""
    return [
        make_item(source="OpenAI", url=f"https://openai.com/{k}", hours_ago=k, title=f"News {k}")
        for k in range(1, n + 1)
    ]


def paper(arxiv_id, upvotes, hours_ago=30, title=None):
    item = make_item(
        source="HF Daily Papers",
        url=f"https://arxiv.org/abs/{arxiv_id}",
        hours_ago=hours_ago,
        title=title or f"Paper {arxiv_id}",
        engagement=upvotes,
    )
    return replace(item, is_paper=True)


def digest_with(store, items, llm=None, settings=SETTINGS):
    return build_digest(items, NOW, store, llm=llm, settings=settings)


def test_a_paper_story_with_a_low_score_still_becomes_a_candidate_and_paper_pick(store):
    items = news(35) + [paper("2612.00001", upvotes=40)]

    digest = digest_with(store, items)

    assert len(digest.candidates) == 31
    assert digest.candidates[-1].seed.title == "Paper 2612.00001"
    assert seed_titles(digest.paper_picks) == ["Paper 2612.00001"]
    assert digest.footer.candidate_count == 31


def test_the_top_ten_paper_stories_by_upvotes_join_the_candidates_without_duplicates(store):
    # The most upvoted paper also outscores the news (fresh, and an arXiv link from Hacker
    # News joins it), so it is a top-30 Candidate and only 9 papers are added.
    hot = [paper("2612.00099", upvotes=50, hours_ago=1), make_item(url="https://arxiv.org/pdf/2612.00099v1")]
    papers = [paper(f"2612.{k:05d}", upvotes=k) for k in range(1, 13)]
    items = news(35) + hot + papers

    digest = digest_with(store, items)

    extra = [s.seed.title for s in digest.candidates[30:]]
    assert extra == [f"Paper 2612.{k:05d}" for k in range(12, 3, -1)]
    assert any(s.seed.title == "Paper 2612.00099" for s in digest.candidates[:30])
    assert len({s.id for s in digest.candidates}) == len(digest.candidates) == 39


def test_the_llm_input_marks_paper_stories(store):
    llm = FakeLLM({"picks": [], "paper_picks": []})

    digest_with(store, news(2) + [paper("2612.00001", upvotes=5)], llm)

    sent = candidates_sent(llm.calls[0])
    assert [sent[k]["paper"] for k in ("s1", "s2", "s3")] == [False, False, True]
    assert "paper picks" in llm.calls[0]["system"].lower()
    assert llm.calls[0]["schema"]["properties"]["paper_picks"]["type"] == "array"


def papers_day():
    """s1-s3 news, s4-s6 papers (upvotes 30, 20, 10)."""
    return news(3) + [paper("2612.00001", 30), paper("2612.00002", 20), paper("2612.00003", 10)]


def test_the_llm_chooses_up_to_two_paper_picks_with_its_headlines(store):
    reply = {
        "picks": [pick("s1")],
        "paper_picks": [pick("s6", "Small paper, big idea", "It matters."), pick("s4"), pick("s5")],
    }

    digest = digest_with(store, papers_day(), FakeLLM(reply))

    assert seed_titles(digest.picks) == ["News 1"]
    assert seed_titles(digest.paper_picks) == ["Paper 2612.00003", "Paper 2612.00001"]
    assert digest.paper_picks[0].headline == "Small paper, big idea"
    assert digest.paper_picks[0].blurb == "It matters."
    assert digest.footer.notes == []


def test_a_paper_pick_that_is_already_a_pick_is_rejected(store):
    reply = {"picks": [pick("s4"), pick("s1")], "paper_picks": [pick("s4"), pick("s5")]}

    digest = digest_with(store, papers_day(), FakeLLM(reply))

    assert seed_titles(digest.picks) == ["Paper 2612.00001", "News 1"]
    assert seed_titles(digest.paper_picks) == ["Paper 2612.00002"]


def test_paper_picks_with_unknown_duplicate_or_non_paper_ids_are_ignored(store):
    reply = {"picks": [], "paper_picks": [pick("s99"), pick("s2"), pick("s5"), pick("s5"), pick("s6")]}

    digest = digest_with(store, papers_day(), FakeLLM(reply))

    assert seed_titles(digest.paper_picks) == ["Paper 2612.00002", "Paper 2612.00003"]


def test_a_paper_pick_flagged_big_goes_only_to_big_stories(store):
    reply = {"picks": [pick("s1")], "paper_picks": [pick("s5", big=True), pick("s4")]}

    digest = digest_with(store, papers_day(), FakeLLM(reply))

    assert seed_titles(digest.big_stories) == ["Paper 2612.00002"]
    assert seed_titles(digest.paper_picks) == ["Paper 2612.00001"]


def test_a_reply_without_paper_picks_keeps_its_picks_and_has_no_paper_picks(store):
    digest = digest_with(store, papers_day(), FakeLLM({"picks": [pick("s2")]}))

    assert seed_titles(digest.picks) == ["News 2"]
    assert digest.paper_picks == []
    assert digest.footer.notes == []


def test_paper_picks_that_are_not_a_list_make_the_reply_unusable(store):
    digest = digest_with(store, papers_day(), FakeLLM({"picks": [pick("s2")], "paper_picks": "s4"}))

    assert any("LLM call failed" in note for note in digest.footer.notes)


def test_when_the_llm_fails_paper_picks_are_the_top_two_paper_candidates_by_upvotes(store):
    # Upvotes, not score: the 10-upvote paper is the freshest, so it scores highest.
    items = news(10) + [paper("2612.00001", 30), paper("2612.00002", 20, hours_ago=29), paper("2612.00003", 10, 2)]

    digest = digest_with(store, items, FakeLLM(error=RuntimeError("529 overloaded")))

    assert seed_titles(digest.paper_picks) == ["Paper 2612.00001", "Paper 2612.00002"]
    assert all(p.blurb is None and p.headline == p.story.seed.title for p in digest.paper_picks)
    assert any("LLM call failed" in note for note in digest.footer.notes)


def test_fallback_paper_picks_skip_papers_already_among_the_fallback_picks(store):
    # Few Candidates: every Story, papers included, is a fallback Pick except the last.
    items = news(4) + [paper("2612.00001", 30, hours_ago=1), paper("2612.00002", 20), paper("2612.00003", 10)]
    settings = replace(SETTINGS, pick_count=5)

    digest = digest_with(store, items, None, settings)

    assert "Paper 2612.00001" in seed_titles(digest.picks)
    assert seed_titles(digest.paper_picks) == ["Paper 2612.00002", "Paper 2612.00003"]


def test_paper_candidate_and_paper_pick_counts_come_from_config(tmp_path):
    shipped = load_config(Path(__file__).parent.parent / "config.toml", env_file=None)
    path = tmp_path / "config.toml"
    path.write_text("[candidates]\npapers = 4\n\n[picks]\npapers = 1\n", encoding="utf-8")
    custom = load_config(path, env_file=None)

    assert (shipped.pipeline.paper_candidate_count, shipped.pipeline.paper_pick_count) == (10, 2)
    assert (custom.pipeline.paper_candidate_count, custom.pipeline.paper_pick_count) == (4, 1)
