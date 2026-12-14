"""Routing functions for conditional edges. Pure functions of state: easy to test and explain."""
from langgraph.types import Send

from agent.state import AgentState
from config.settings import settings


def route_after_clarity(state: AgentState) -> str:
    """Decision 1 — Request clear? -> plan_search, else pause in `clarify`.
    (assess_clarity forces is_clear=True after 2 rounds, so this cannot loop forever.)"""
    return "plan_search" if state["clarity"]["is_clear"] else "clarify"


def route_after_fetch_agent(state: AgentState) -> str:
    """Run the tools only if the model actually requested calls (all might be duplicates)."""
    last = state["messages"][-1]
    return "tools" if getattr(last, "tool_calls", None) else "collect"


def route_after_collect(state: AgentState):
    """Decision 2 — Enough postings?
    - too few and retries left -> broaden (then fetch again)
    - otherwise -> fan out one `analyse_batch` per batch with Send (parallel), or straight
      to `merge` when there is nothing to analyse.
    """
    postings = state.get("postings", [])
    if len(postings) < settings.min_postings and state.get("search_attempt", 0) < settings.max_broaden_retries:
        return "broaden"
    if not postings:
        return "merge"
    size = settings.analysis_batch_size
    return [Send("analyse_batch", {"batch_id": i // size, "postings": postings[i:i + size]})
            for i in range(0, len(postings), size)]
