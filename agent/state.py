"""Typed graph state.

Every node reads from and writes to this one dict. Fields marked with a reducer
(operator.add / add_messages) are *appended to* when a node returns them;
all other fields are *overwritten*.
"""
import operator
from typing import Annotated, Any, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages


class AgentState(TypedDict, total=False):
    # --- Step 1: intake ---------------------------------------------------
    request: dict              # role, location, seniority, work_mode, currency, notes (+ clarifications)
    user_id: str               # key for long-term preferences in the Store

    # --- Step 2: clarity + human-in-the-loop -----------------------------
    clarity: dict              # latest ClarityAssessment (is_clear, questions, interpreted role/location, country)
    clarification_round: int   # how many times we have paused to ask (capped at 2)
    qa_log: Annotated[list[dict], operator.add]   # every question asked + answer given, for run notes

    # --- Step 3: plan + fetch + broaden ----------------------------------
    search_plan: dict          # SearchPlan: titles, country, where, broader options, date range, target
    search_attempt: int        # 0 = first fetch, 1..2 = broadening retries
    search_log: Annotated[list[dict], operator.add]  # every query run: attempt, args, fetched, error
    messages: Annotated[list[AnyMessage], add_messages]  # tool-calling conversation (AIMessage -> ToolMessages)
    postings: list[dict]       # unique, relevant postings collected so far (overwritten after each dedupe)
    total_available: int       # Adzuna's own match count for the primary query (market-size signal)

    # --- Step 4: analysis -------------------------------------------------
    batch_results: Annotated[list[dict], operator.add]  # one entry per parallel batch (Send API)
    stats: dict                # deterministic demand / pay / skills statistics + facts table

    # --- Step 5: output ---------------------------------------------------
    brief: dict                # MarketBrief.model_dump()
    brief_markdown: str

    # --- cross-cutting ----------------------------------------------------
    notes: Annotated[list[str], operator.add]    # assumptions and limitations, surfaced in run notes
    errors: Annotated[list[str], operator.add]   # non-fatal errors (API failures, LLM fallbacks)


def initial_state(request: dict[str, Any], user_id: str = "default") -> AgentState:
    return {
        "request": request,
        "user_id": user_id,
        "clarification_round": 0,
        "search_attempt": 0,
        "postings": [],
        "total_available": 0,
    }
