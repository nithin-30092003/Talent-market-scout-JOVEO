"""Shared test fixtures: a scripted fake LLM and a fake Adzuna API. No network, no cost."""
import itertools
import sys
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent import llm  # noqa: E402
from agent.schemas import (BatchSkills, BriefDraft, ClarityAssessment, InsightDraft,  # noqa: E402
                           PostingSkills, SearchPlan)
from services.job_service import JobSearchResult  # noqa: E402

_ids = itertools.count(1)


def make_postings(n: int, title: str = "Data Analyst", salary: float | None = 900000,
                  employer_pool: int = 7) -> list[dict]:
    out = []
    for _ in range(n):
        i = next(_ids)
        out.append({"id": str(i), "title": title, "employer": f"Employer {i % employer_pool}",
                    "location": f"Bangalore office {i}", "description": "Strong SQL, Postgres and Power BI. Python a plus.",
                    "salary_min": salary, "salary_max": salary, "salary_is_predicted": False,
                    "salary_currency": "INR", "created": "2026-12-10T00:00:00Z",
                    "url": f"https://example.org/{i}", "country": "in"})
    return out


class FakeLLM:
    """Returns scripted structured outputs; records calls so tests can assert on them."""

    def __init__(self, clear_after_answers=True, fail=False):
        self.clear_after_answers = clear_after_answers
        self.fail = fail
        self.calls = []

    def structured(self, schema):
        fake = self

        class _R:
            def invoke(self, messages):
                fake.calls.append(schema.__name__)
                if fake.fail:
                    raise RuntimeError("LLM down")
                text = messages[-1].content
                if schema is ClarityAssessment:
                    vague = text.lower().startswith("role: engineer") and not (
                        fake.clear_after_answers and "Answers to earlier" in text)
                    return ClarityAssessment(
                        is_clear=not vague, role="Software Engineer" if "Engineer" in text else "Data Analyst",
                        where="Austin" if "Texas" in text else "Bangalore",
                        country_code="us" if "Texas" in text else "in",
                        questions=["Which discipline?", "Whole state or a city?"] if vague else [])
                if schema is SearchPlan:
                    return SearchPlan(primary_title="Data Analyst", title_variants=["Business Data Analyst", "Analytics Data Analyst"],
                                      broader_titles=["Business Analyst"], country_code="in",
                                      where="Bangalore", broader_where="Karnataka")
                if schema is BatchSkills:
                    ids = [line[1:line.index("]")] for line in text.splitlines() if line.startswith("[")]
                    return BatchSkills(postings=[PostingSkills(posting_id=i, skills=["SQL", "Postgres", "PostgreSQL", "power bi"])
                                                 for i in ids])
                if schema is BriefDraft:
                    return BriefDraft(summary="Demand is steady.",
                                      insights=[InsightDraft(fact_ids=["F1"], statement="There are 999 postings."),
                                                InsightDraft(fact_ids=["S1"], statement="SQL is the most requested skill.")],
                                      suggested_job_title="Data Analyst",
                                      practical_recommendations=["Lead with SQL."],
                                      hiring_outlook="Competitive", outlook_reason="Many employers are hiring.")
                raise AssertionError(schema)
        return _R()

    def tool_model(self, tools):
        fake = self

        class _T:
            def invoke(self, messages):
                fake.calls.append("tool_model")
                if fake.fail:
                    raise RuntimeError("LLM down")
                text = messages[-1].content
                titles = eval(text.split("Titles: ")[1].split("\n")[0])  # test-only parsing of our own prompt
                where = text.split("Location: ")[1].split("\n")[0]
                where = None if where.startswith("null") else where
                return AIMessage(content="", tool_calls=[
                    {"name": "search_job_postings", "id": f"c{k}", "args": {"what": t, "country": "in", "where": where, "max_results": 100}}
                    for k, t in enumerate(titles)])
        return _T()


@pytest.fixture
def fake_llm(monkeypatch):
    fake = FakeLLM()
    monkeypatch.setattr(llm, "structured", fake.structured)
    monkeypatch.setattr(llm, "tool_model", fake.tool_model)
    return fake


@pytest.fixture
def fake_jobs(monkeypatch):
    """Configurable fake for the Adzuna search: per_query = postings returned per call."""
    state = {"per_query": 40, "calls": [], "error": None}

    def _search(what, country, where=None, max_days_old=30, max_results=100):
        state["calls"].append({"what": what, "where": where})
        n = min(state["per_query"], max_results)
        return JobSearchResult(postings=make_postings(n, title=what.title()), total_available=n * 3,
                               pages_fetched=1, error=state["error"])

    monkeypatch.setattr("tools.adzuna_tool.search_jobs", _search)
    return state
