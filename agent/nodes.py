"""Graph nodes. Each node takes the state and returns only the fields it changes.

Rule of thumb used throughout: the LLM *decides and words things* (is the request clear,
which queries to run, which skills a posting mentions, how to phrase the brief); Python
*counts and checks* (dedupe, salary maths, skill counts, confidence). Every LLM call has a
deterministic fallback, so an LLM or API failure degrades the brief instead of crashing the run.
"""
import logging
import re
import uuid
from datetime import datetime, timezone

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.store.base import BaseStore
from langgraph.types import interrupt

from agent import llm
from agent.prompts import ANALYSE_SYSTEM, BRIEF_SYSTEM, CLARITY_SYSTEM, FETCH_SYSTEM, PLAN_SYSTEM
from agent.report import render_markdown
from agent.schemas import (BatchSkills, BriefDraft, ClarityAssessment, HiringOutlook, Insight, InsightDraft,
                           MarketBrief, Recommendations, RunNotes, SalaryBand, SearchPlan, SourcePosting)
from agent.state import AgentState
from config.settings import settings
from services import market_analyzer as ma
from services.data_cleaner import dedupe, filter_relevant
from services.job_service import COUNTRY_CURRENCY
from tools.adzuna_tool import search_job_postings

log = logging.getLogger(__name__)

MAX_CLARIFY_ROUNDS = 2
MAX_TOOL_CALLS_PER_ATTEMPT = 4
PREFS_NS = "user_prefs"


# ======================================================================= 1. intake
def intake(state: AgentState, *, store: BaseStore | None = None) -> dict:
    """Clean the raw request and fill gaps from long-term preferences (LangGraph Store)."""
    req = {k: (v.strip() if isinstance(v, str) else v) for k, v in (state.get("request") or {}).items()}
    req = {k: v for k, v in req.items() if v not in ("", None, "Any", "Auto")}
    notes = []
    if store is not None and not req.get("currency"):
        item = store.get((PREFS_NS, state.get("user_id", "default")), "defaults")
        if item and item.value.get("currency"):
            req["currency"] = item.value["currency"]
            notes.append(f"Currency '{req['currency']}' taken from your saved preferences.")
    return {"request": req, "notes": notes}


# ======================================================================= 2. clarity + HITL
def _request_text(state: AgentState) -> str:
    req = dict(state["request"])
    clar = req.pop("clarifications", [])
    lines = [f"{k}: {v}" for k, v in req.items()]
    if clar:
        lines.append("Answers to earlier clarifying questions:")
        lines += [f"- Q: {qa['question']}\n  A: {qa['answer']}" for qa in clar]
    return "\n".join(lines)


def assess_clarity(state: AgentState) -> dict:
    """LLM decides whether the request is searchable; the router acts on `clarity.is_clear`."""
    rounds = state.get("clarification_round", 0)
    try:
        result: ClarityAssessment = llm.structured(ClarityAssessment).invoke(
            [SystemMessage(CLARITY_SYSTEM), HumanMessage(_request_text(state))])
        errors = []
    except Exception as exc:  # LLM down: ask generic questions rather than guess
        errors = [f"Clarity check failed ({type(exc).__name__}); asked generic questions."]
        req = state["request"]
        result = ClarityAssessment(
            is_clear=False, role=req.get("role", ""), where=req.get("location"), country_code="",
            questions=["What exact job title should I search for?",
                       "Which country and city should I search in?"])

    clarity = result.model_dump()
    clarity["country_code"] = (clarity.get("country_code") or "").lower()
    if clarity["country_code"] not in COUNTRY_CURRENCY:
        clarity["is_clear"] = False
        if not clarity["questions"]:
            clarity["questions"] = [f"Which country should I search? Supported: {', '.join(sorted(COUNTRY_CURRENCY))}."]
    if not clarity["is_clear"] and not clarity["questions"]:
        clarity["questions"] = ["Could you describe the role and location more specifically?"]

    notes = []
    if not clarity["is_clear"] and rounds >= MAX_CLARIFY_ROUNDS:
        # Vague answers twice: stop asking, proceed on stated assumptions.
        if clarity["country_code"] not in COUNTRY_CURRENCY:
            clarity["country_code"] = "gb"
            clarity["assumptions"].append("Country could not be determined; defaulted to 'gb'.")
        clarity["is_clear"] = True
        notes.append(f"Request still ambiguous after {rounds} clarification rounds; proceeded on assumptions.")
    notes += [f"Assumption: {a}" for a in clarity["assumptions"]]
    return {"clarity": clarity, "notes": notes, "errors": errors}


def clarify(state: AgentState) -> dict:
    """HUMAN-IN-THE-LOOP. `interrupt()` saves the checkpoint and pauses the run.

    The caller resumes with `graph.invoke(Command(resume=answers), same_thread_config)`;
    LangGraph then re-runs this node from the top and `interrupt()` returns `answers`.
    Nothing before `interrupt()` has side effects, so the re-run is safe.
    """
    questions = state["clarity"]["questions"]
    answers = interrupt({"questions": questions, "round": state.get("clarification_round", 0) + 1})

    if isinstance(answers, dict):
        vals = [answers.get(q, answers.get(str(i), "")) for i, q in enumerate(questions)]
    elif isinstance(answers, (list, tuple)):
        vals = list(answers) + [""] * (len(questions) - len(answers))
    else:
        vals = [str(answers)] + [""] * (len(questions) - 1)
    qa = [{"question": q, "answer": (str(a).strip() or "(no answer)")} for q, a in zip(questions, vals)]

    request = dict(state["request"])
    request["clarifications"] = request.get("clarifications", []) + qa
    return {"qa_log": qa, "request": request,
            "clarification_round": state.get("clarification_round", 0) + 1}


# ======================================================================= 3. plan / fetch / broaden
def plan_search(state: AgentState) -> dict:
    c = state["clarity"]
    prompt = (f"{_request_text(state)}\n\nInterpreted role: {c['role']}\n"
              f"Country code: {c['country_code']}\nLocation within country: {c['where'] or '(whole country)'}")
    try:
        plan: SearchPlan = llm.structured(SearchPlan).invoke([SystemMessage(PLAN_SYSTEM), HumanMessage(prompt)])
        errors = []
    except Exception as exc:
        errors = [f"Search planning failed ({type(exc).__name__}); used a minimal plan."]
        plan = SearchPlan(primary_title=c["role"], title_variants=[], broader_titles=[],
                          country_code=c["country_code"], where=c["where"], broader_where=None)
    plan_d = plan.model_dump()
    plan_d["country_code"] = c["country_code"]          # the clarity step owns the country decision
    plan_d["title_variants"] = plan_d["title_variants"][:3]
    plan_d["broader_titles"] = plan_d["broader_titles"][:3]
    req = state["request"]
    unfiltered = [f"{k.replace('_', ' ')} '{req[k]}'" for k in ("seniority", "work_mode") if req.get(k)]
    notes = [f"Adzuna cannot filter by {' or '.join(unfiltered)}: the brief covers postings of all levels "
             "and work modes; these preferences are noted for context only."] if unfiltered else []
    return {"search_plan": plan_d, "errors": errors, "notes": notes}


def _strategy(plan: dict, attempt: int) -> tuple[list[str], str | None, str]:
    """What each attempt searches: titles and location. Attempt 0 = as planned."""
    if attempt == 0:
        return [plan["primary_title"], *plan["title_variants"]], plan["where"], "Search the planned titles in the requested location."
    if attempt == 1:
        return plan["broader_titles"] or plan["title_variants"], plan["where"], \
            "Too few results: search adjacent titles, keep the requested location."
    return [plan["primary_title"], *plan["broader_titles"]][:3], plan.get("broader_where"), \
        "Still too few: widen the location (null = whole country)."


def _query_key(args: dict) -> tuple:
    return ((args.get("what") or "").lower().strip(), (args.get("where") or "").lower().strip(), args.get("country"))


def fetch_agent(state: AgentState) -> dict:
    """The model decides which tool calls to make for this attempt (tool calling)."""
    plan, attempt = state["search_plan"], state.get("search_attempt", 0)
    titles, where, why = _strategy(plan, attempt)
    done = {_query_key(q["args"]) for q in state.get("search_log", [])}
    prompt = (f"Strategy (attempt {attempt}): {why}\nTitles: {titles}\nCountry code: {plan['country_code']}\n"
              f"Location: {where or 'null (whole country)'}\nmax_days_old: {plan['max_days_old']}\n"
              f"Already run: {[list(k) for k in done] or 'none'}")
    try:
        ai = llm.tool_model([search_job_postings]).invoke([SystemMessage(FETCH_SYSTEM), HumanMessage(prompt)])
        calls = list(getattr(ai, "tool_calls", []) or [])
    except Exception as exc:
        log.warning("fetch_agent LLM failed: %s", exc)
        calls = []
    note = []
    if not calls:  # model failed or refused: run the plan deterministically
        note = [f"Attempt {attempt}: model made no tool calls; searched planned titles directly."]
        calls = [{"name": "search_job_postings", "id": f"call_{uuid.uuid4().hex[:8]}",
                  "args": {"what": t, "country": plan["country_code"], "where": where}} for t in titles]

    # Guardrails on what the model asked for: right tool, right country, capped volume, no repeats.
    clean, seen = [], set(done)
    for call in calls:
        if call.get("name") != "search_job_postings":
            continue
        args = dict(call.get("args") or {})
        args["country"] = plan["country_code"]
        args["max_days_old"] = int(args.get("max_days_old") or plan["max_days_old"])
        args["max_results"] = max(10, min(int(args.get("max_results") or 50), 100))
        key = _query_key(args)
        if not args.get("what") or key in seen:
            continue
        seen.add(key)
        clean.append({"name": call["name"], "args": args, "id": call.get("id") or f"call_{uuid.uuid4().hex[:8]}",
                      "type": "tool_call"})
    clean = clean[:MAX_TOOL_CALLS_PER_ATTEMPT]
    return {"messages": [AIMessage(content="", tool_calls=clean)], "notes": note}


def collect(state: AgentState) -> dict:
    """Merge tool results, dedupe, drop irrelevant titles. Deterministic."""
    msgs = state.get("messages", [])
    last_ai = max((i for i, m in enumerate(msgs) if isinstance(m, AIMessage)), default=-1)
    tool_msgs = [m for m in msgs[last_ai + 1:] if isinstance(m, ToolMessage)]
    attempt = state.get("search_attempt", 0)

    new, logs, errors = [], [], []
    total_available = state.get("total_available", 0)
    for m in tool_msgs:
        art = m.artifact or {}
        if not art:  # tool raised: ToolNode turned the exception into an error message
            errors.append(f"Tool error: {str(m.content)[:200]}")
            continue
        new += art["postings"]
        logs.append({"attempt": attempt, "args": art["query"], "fetched": len(art["postings"]),
                     "available": art["total_available"], "error": art["error"]})
        if art["error"]:
            errors.append(f"Adzuna error for '{art['query']['what']}': {art['error']}")
        if attempt == 0 and not total_available:
            total_available = art["total_available"]  # primary query = market-size signal

    plan = state["search_plan"]
    titles = [plan["primary_title"], *plan["title_variants"]]
    if attempt >= 1:
        titles += plan["broader_titles"]
    unique, n_dupes = dedupe(state.get("postings", []) + new)
    relevant, n_irrelevant = filter_relevant(unique, titles)
    relevant = relevant[: settings.max_postings]
    notes = [f"Attempt {attempt}: fetched {len(new)} postings; removed {n_dupes} duplicates and "
             f"{n_irrelevant} with unrelated titles; {len(relevant)} unique relevant postings so far."]
    return {"postings": relevant, "search_log": logs, "errors": errors, "notes": notes,
            "total_available": total_available}


def broaden(state: AgentState) -> dict:
    attempt = state.get("search_attempt", 0) + 1
    titles, where, why = _strategy(state["search_plan"], attempt)
    return {"search_attempt": attempt,
            "notes": [f"Only {len(state.get('postings', []))} postings (< {settings.min_postings} target); "
                      f"retry {attempt}/{settings.max_broaden_retries}: {why} Titles={titles}, location={where or 'whole country'}."]}


# ======================================================================= 4. analysis
def analyse_batch(payload: dict) -> dict:
    """Runs once per batch, in parallel (dispatched with Send). Input is the Send payload, not full state."""
    postings = payload["postings"]
    text = "\n\n".join(f"[{p['id']}] {p.get('title') or ''}\n{(p.get('description') or '')[:700]}" for p in postings)
    error = None
    try:
        out: BatchSkills = llm.structured(BatchSkills).invoke(
            [SystemMessage(ANALYSE_SYSTEM), HumanMessage(f"{len(postings)} postings:\n\n{text}")])
        by_id = {ps.posting_id.strip("[] "): ps.skills for ps in out.postings}
    except Exception as exc:
        by_id, error = {}, f"Batch {payload['batch_id']}: LLM skill extraction failed ({type(exc).__name__}); used keyword matching."
    missing = 0
    for p in postings:  # postings the model skipped (or all, on failure) get the dictionary extractor
        if p["id"] not in by_id:
            missing += 1
            by_id[p["id"]] = ma.keyword_skills(f"{p.get('title')} {p.get('description')}")
    return {"batch_results": [{"batch_id": payload["batch_id"], "skills": by_id,
                               "keyword_fallback": missing, "error": error}]}


def merge(state: AgentState) -> dict:
    """Combine batch outputs and compute every number in the brief."""
    postings = state.get("postings", [])
    skills_by_posting, errors, fallback = {}, [], 0
    for b in state.get("batch_results", []):
        skills_by_posting.update(b["skills"])
        fallback += b["keyword_fallback"]
        if b["error"]:
            errors.append(b["error"])
    plan = state["search_plan"]
    geo = next((q["args"]["where"] or "whole country" for q in state.get("search_log", [])
                if (q["args"]["where"] or None) != (plan["where"] or None)), None)
    demand = ma.demand_stats(postings)
    comp = ma.compensation_stats(postings)
    skills = ma.skills_stats(postings, skills_by_posting)
    facts = ma.build_facts(demand, comp, skills, state.get("total_available", 0), plan["max_days_old"], geo)
    notes = [f"Skills for {fallback} postings came from keyword matching, not the LLM."] if fallback else []
    return {"stats": {"demand": demand, "compensation": comp, "skills": skills, "facts": facts,
                      "broadened_geo": geo, "batches": len(state.get("batch_results", []))},
            "errors": errors, "notes": notes}


# ======================================================================= 5. brief
_NUM = re.compile(r"\d[\d,]*(?:\.\d+)?")


def _numbers(text: str) -> set[str]:
    return {n.replace(",", "").rstrip(".") for n in _NUM.findall(text)}


def _numbers_ok(text: str, source: str) -> bool:
    """Every number the LLM wrote must appear in the facts it cited."""
    return _numbers(text) <= _numbers(source)


def _fallback_draft(state: AgentState, facts: list[dict]) -> BriefDraft:
    n = state["stats"]["demand"]["relevant_postings"]
    return BriefDraft(
        summary=" ".join(f["text"] for f in facts[:2]) or "No relevant postings were found.",
        insights=[InsightDraft(fact_ids=[f["id"]], statement=f["text"]) for f in facts[:5]],
        suggested_job_title=state["search_plan"]["primary_title"],
        practical_recommendations=["Review the evidence below before sharing; the brief was assembled without LLM wording."],
        hiring_outlook="Competitive" if n >= settings.min_postings else "Hard to fill",
        outlook_reason=f"Rule-based fallback: {n} relevant postings found.")


def write_brief(state: AgentState) -> dict:
    stats, plan, clarity = state["stats"], state["search_plan"], state["clarity"]
    facts = stats["facts"]
    fact_by_id = {f["id"]: f for f in facts}
    fact_text = "\n".join(f"{f['id']} [n={f['n']}, {f['confidence']}]: {f['text']}" for f in facts)
    top_titles = ", ".join(t["title"] for t in stats["demand"]["top_titles"])
    errors = []
    try:
        draft: BriefDraft = llm.structured(BriefDraft).invoke([
            SystemMessage(BRIEF_SYSTEM),
            HumanMessage(f"Role: {clarity['role']}\nLocation: {plan['where'] or 'whole country'}, "
                         f"{plan['country_code'].upper()}\nMost common posted titles: {top_titles}\n\nFACTS:\n{fact_text}")])
    except Exception as exc:
        errors.append(f"Brief writing failed ({type(exc).__name__}); used rule-based wording.")
        draft = _fallback_draft(state, facts)

    # --- insights: confidence + counts come from the cited facts, never from the LLM
    insights = []
    for d in draft.insights:
        cited = [fact_by_id[i] for i in d.fact_ids if i in fact_by_id]
        if not cited:
            continue
        src = " ".join(f["text"] for f in cited)
        statement = d.statement if _numbers_ok(d.statement, src) else src  # untraceable number -> use the fact itself
        weakest = min(cited, key=lambda f: f["n"])
        insights.append(Insight(statement=statement, confidence=weakest["confidence"],
                                supporting_postings=weakest["n"], evidence=[f"{f['id']}: {f['text']}" for f in cited]))
    if not insights:
        insights = [Insight(statement=f["text"], confidence=f["confidence"], supporting_postings=f["n"],
                            evidence=[f"{f['id']}: {f['text']}"]) for f in facts[:5]]
    all_src = " ".join(f["text"] for f in facts)
    summary = draft.summary if _numbers_ok(draft.summary, all_src) else _fallback_draft(state, facts).summary
    reason = draft.outlook_reason if _numbers_ok(draft.outlook_reason, all_src) else \
        f"{draft.outlook_reason.split('(')[0].strip()} (see insights for the figures)."

    # --- recommendations: salary band = middle 50% of disclosed pay (deterministic)
    comp = stats["compensation"]
    band, band_note = None, None
    if comp.get("median") is not None and comp["postings_with_disclosed_pay"] >= 3:
        band = SalaryBand(currency=comp["currency"], low=comp["p25"], high=comp["p75"],
                          basis=f"Middle 50% of {comp['postings_with_disclosed_pay']} postings with disclosed pay "
                                f"({ma.confidence_for(comp['postings_with_disclosed_pay'])} confidence).")
    else:
        band_note = (f"Not enough disclosed salaries ({comp['postings_with_disclosed_pay']}) to recommend a band; "
                     "use a salary survey or the client's internal bands.")
    top_skills = [s["skill"] for s in stats["skills"]["top_skills"][:5]]

    # --- limitations and run notes
    n = stats["demand"]["relevant_postings"]
    req_cur = state["request"].get("currency")
    limitations = ["Adzuna returns only the first ~500 characters of each description, so skill counts are a lower bound.",
                   "Job postings measure employer demand, not the size of the talent pool.",
                   "Salaries are advertised ranges, not accepted offers."]
    if n < settings.min_postings:
        limitations.append(f"Only {n} relevant postings found after {state.get('search_attempt', 0)} broadening retries "
                           f"(target {settings.min_postings}); treat findings as directional.")
    if comp["disclosure_rate_pct"] < 30:
        limitations.append(f"Only {comp['disclosure_rate_pct']}% of postings disclose pay, so pay figures may not be representative.")
    if stats.get("broadened_geo"):
        limitations.append(f"Search widened to '{stats['broadened_geo']}': some postings are outside the requested location.")
    if req_cur and comp.get("currency") and req_cur.upper() != comp["currency"]:
        limitations.append(f"Requested currency {req_cur} but this market's postings are in {comp['currency']}; "
                           "figures are kept in the local currency (no unsourced exchange rate applied).")

    postings = state.get("postings", [])
    brief = MarketBrief(
        role=clarity["role"],
        location=f"{plan['where'] or 'All regions'}, {plan['country_code'].upper()}",
        generated_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        summary=summary,
        demand=stats["demand"], compensation=comp, skills=stats["skills"],
        insights=insights,
        recommendations=Recommendations(suggested_job_title=draft.suggested_job_title, salary_band=band,
                                        salary_band_note=band_note, top_skills=top_skills,
                                        practical=draft.practical_recommendations),
        hiring_outlook=HiringOutlook(rating=draft.hiring_outlook, reason=reason),
        limitations=limitations,
        run_notes=RunNotes(
            questions_and_answers=state.get("qa_log", []),
            postings_fetched=sum(q["fetched"] for q in state.get("search_log", [])),
            postings_analysed=n,
            search_attempts=state.get("search_attempt", 0) + 1,
            queries=[{"attempt": q["attempt"], **q["args"], "fetched": q["fetched"], "error": q["error"]}
                     for q in state.get("search_log", [])],
            assumptions=state.get("notes", []),
            errors=state.get("errors", []) + errors,
            confidence_thresholds=ma.CONFIDENCE_RULE),
        sources=[SourcePosting(id=p.get("id"), title=p.get("title"), employer=p.get("employer"),
                               location=p.get("location"), created=p.get("created"), url=p.get("url"),
                               salary=_salary_label(p)) for p in postings],
    )
    return {"brief": brief.model_dump(), "errors": errors}


def _salary_label(p: dict) -> str | None:
    if p.get("salary_is_predicted") or not (p.get("salary_min") or p.get("salary_max")):
        return None
    lo, hi = p.get("salary_min"), p.get("salary_max")
    return f"{p.get('salary_currency') or ''} {lo:,.0f}-{hi:,.0f}" if lo and hi and lo != hi else \
        f"{p.get('salary_currency') or ''} {(lo or hi):,.0f}"


def render(state: AgentState, *, store: BaseStore | None = None) -> dict:
    """Markdown view of the brief + remember the user's currency for next time."""
    brief = MarketBrief.model_validate(state["brief"])
    cur = state["request"].get("currency") or brief.compensation.get("currency")
    if store is not None and cur:
        store.put((PREFS_NS, state.get("user_id", "default")), "defaults", {"currency": cur})
    return {"brief_markdown": render_markdown(brief)}
