"""End-to-end graph behaviour with a fake LLM and fake jobs API."""
import uuid

from langgraph.types import Command

from agent.graph import build_graph
from agent.schemas import MarketBrief
from agent.state import initial_state


def _cfg():
    return {"configurable": {"thread_id": str(uuid.uuid4())}}


def test_clear_request_skips_clarification(fake_llm, fake_jobs):
    g, cfg = build_graph(), _cfg()
    out = g.invoke(initial_state({"role": "Data Analyst", "location": "Bangalore"}), cfg)
    assert "__interrupt__" not in out
    assert out["clarification_round"] == 0
    brief = MarketBrief.model_validate(out["brief"])
    assert brief.run_notes.questions_and_answers == []
    assert out["brief_markdown"].startswith("# Talent Market Brief")


def test_ambiguous_request_pauses_and_resumes_same_thread(fake_llm, fake_jobs):
    g, cfg = build_graph(), _cfg()
    out = g.invoke(initial_state({"role": "Engineer", "location": "Texas"}), cfg)
    intr = out["__interrupt__"][0].value
    assert 1 <= len(intr["questions"]) <= 3
    assert g.get_state(cfg).next == ("clarify",)          # paused at the checkpoint, not finished
    assert fake_jobs["calls"] == []                        # nothing fetched before the human answered

    out = g.invoke(Command(resume=["Software", "Austin only"]), cfg)   # same thread_id
    assert "__interrupt__" not in out
    assert out["qa_log"][0] == {"question": "Which discipline?", "answer": "Software"}
    assert out["brief"]["run_notes"]["questions_and_answers"][1]["answer"] == "Austin only"


def test_vague_answers_stop_after_two_rounds(monkeypatch, fake_llm, fake_jobs):
    fake_llm.clear_after_answers = False                   # LLM keeps saying "unclear"
    g, cfg = build_graph(), _cfg()
    g.invoke(initial_state({"role": "Engineer", "location": "Texas"}), cfg)
    g.invoke(Command(resume="not sure"), cfg)
    out = g.invoke(Command(resume="whatever"), cfg)
    assert "__interrupt__" not in out                      # proceeded on assumptions
    assert out["clarification_round"] == 2
    assert any("ambiguous after 2" in n for n in out["notes"])


def test_too_few_postings_broadens_at_most_twice(fake_llm, fake_jobs):
    fake_jobs["per_query"] = 3                             # never reaches MIN_POSTINGS
    g, cfg = build_graph(), _cfg()
    out = g.invoke(initial_state({"role": "Data Analyst", "location": "Bangalore"}), cfg)
    assert out["search_attempt"] == 2
    assert {q["attempt"] for q in out["search_log"]} == {0, 1, 2}
    assert out["search_log"][-1]["args"]["where"] == "Karnataka"   # retry 2 widens the location
    assert any("Only" in lim for lim in out["brief"]["limitations"])


def test_more_than_200_postings_are_batched(fake_llm, fake_jobs, monkeypatch):
    fake_jobs["per_query"] = 100
    g, cfg = build_graph(), _cfg()
    out = g.invoke(initial_state({"role": "Data Analyst", "location": "Bangalore"}), cfg)
    n = len(out["postings"])
    assert n == 300                                         # > 200: must be batched
    assert len(out["batch_results"]) >= 2                  # fanned out with Send
    assert out["stats"]["skills"]["top_skills"][0]["postings"] <= n   # never double-counted


def test_llm_outage_still_produces_a_brief(fake_llm, fake_jobs):
    """LLM down: clarity falls back to questions; after answers + rounds, the rest runs on fallbacks."""
    fake_llm.fail = True
    g, cfg = build_graph(), _cfg()
    out = g.invoke(initial_state({"role": "Data Analyst", "location": "Bangalore"}), cfg)
    out = g.invoke(Command(resume=["Data Analyst", "Bangalore"]), cfg)
    out = g.invoke(Command(resume=["Data Analyst", "Bangalore"]), cfg)
    assert "brief" in out
    assert out["brief"]["run_notes"]["errors"]


def test_unanchored_llm_numbers_are_replaced_by_facts(fake_llm, fake_jobs):
    g, cfg = build_graph(), _cfg()
    out = g.invoke(initial_state({"role": "Data Analyst", "location": "Bangalore"}), cfg)
    statements = [i["statement"] for i in out["brief"]["insights"]]
    assert not any("999" in s for s in statements)          # fake LLM invented 999; it was rejected


def test_api_errors_do_not_crash(fake_llm, fake_jobs):
    fake_jobs["per_query"], fake_jobs["error"] = 0, "Adzuna unavailable after 3 attempts (HTTP 503)"
    g, cfg = build_graph(), _cfg()
    out = g.invoke(initial_state({"role": "Data Analyst", "location": "Bangalore"}), cfg)
    assert out["brief"]["demand"]["relevant_postings"] == 0
    assert any("503" in e for e in out["brief"]["run_notes"]["errors"])
