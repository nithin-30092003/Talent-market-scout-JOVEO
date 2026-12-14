"""Streamlit UI: request form -> (optional) clarification pause -> market brief.

The graph and its MemorySaver checkpointer live in st.cache_resource, so they survive
Streamlit reruns; the thread_id lives in st.session_state, so the resume after the
user answers continues the *same* paused run.
"""
import json
import uuid

import streamlit as st
from langgraph.types import Command

from agent.graph import build_graph
from agent.state import initial_state

st.set_page_config(page_title="Talent Market Scout", page_icon="🔎", layout="wide")

STEP_LABELS = {
    "intake": "Reading request", "assess_clarity": "Checking the request is clear",
    "plan_search": "Planning the search", "fetch_agent": "Choosing searches (tool calling)",
    "tools": "Fetching postings from Adzuna", "collect": "Removing duplicates and irrelevant postings",
    "broaden": "Too few postings: broadening the search", "analyse_batch": "Extracting skills (batch)",
    "merge": "Computing demand, pay and skills statistics", "write_brief": "Writing the brief",
    "render": "Formatting",
}


@st.cache_resource
def get_graph():
    return build_graph()


graph = get_graph()
ss = st.session_state
ss.setdefault("thread_id", None)
ss.setdefault("pending", None)      # interrupt payload while paused
ss.setdefault("result", None)
ss.setdefault("qa", [])


def run(payload):
    """Stream the graph so the user sees each node as it runs; stops at an interrupt or the end."""
    cfg = {"configurable": {"thread_id": ss.thread_id}}
    with st.status("Running agent…", expanded=True) as status:
        for chunk in graph.stream(payload, cfg, stream_mode="updates"):
            for node, update in chunk.items():
                if node == "__interrupt__":
                    continue
                msg = STEP_LABELS.get(node, node)
                if node == "collect" and update and update.get("notes"):
                    msg += f" — {update['notes'][-1]}"
                st.write("✓ " + msg)
        state = graph.get_state(cfg)
        if state.interrupts:
            ss.pending = state.interrupts[0].value
            status.update(label="Paused: the agent needs your input", state="running")
        else:
            ss.pending, ss.result = None, state.values
            status.update(label="Brief ready", state="complete", expanded=False)


st.title("🔎 Talent Market Scout")
st.caption("Turns a hiring request into an evidence-backed market brief from live Adzuna job postings: "
           "volume, pay, skills and hiring outlook. Every number links back to real postings.")

with st.form("request"):
    c1, c2 = st.columns(2)
    role = c1.text_input("Job role *", placeholder="e.g. Data Analyst")
    location = c2.text_input("Location *", placeholder="e.g. Bangalore, India")
    c3, c4, c5 = st.columns(3)
    seniority = c3.selectbox("Seniority", ["Any", "Entry", "Mid-level", "Senior", "Lead / Principal"])
    work_mode = c4.selectbox("Work mode", ["Any", "On-site", "Hybrid", "Remote"])
    currency = c5.selectbox("Currency", ["Auto", "INR", "USD", "GBP", "EUR", "AUD", "CAD", "SGD"])
    notes = st.text_area("Other requirements (optional)", height=68)
    submitted = st.form_submit_button("Generate market brief", type="primary")

if submitted:
    if not role.strip() or not location.strip():
        st.error("Please enter both a role and a location.")
    else:
        ss.thread_id, ss.pending, ss.result, ss.qa = str(uuid.uuid4()), None, None, []
        req = {"role": role, "location": location, "seniority": seniority, "work_mode": work_mode,
               "currency": currency, "notes": notes}
        run(initial_state(req))

if ss.pending:
    st.info("🤔 I need a little more information before searching.")
    with st.form("clarify"):
        answers = [st.text_input(q, key=f"ans_{ss.thread_id}_{ss.pending['round']}_{i}")
                   for i, q in enumerate(ss.pending["questions"])]
        if st.form_submit_button("Continue", type="primary"):
            ss.qa.append(dict(zip(ss.pending["questions"], answers)))
            run(Command(resume=answers))          # same thread_id -> resumes the paused checkpoint
            st.rerun()

if ss.result and ss.result.get("brief"):
    brief, md = ss.result["brief"], ss.result["brief_markdown"]
    o = brief["hiring_outlook"]
    colour = {"Favourable": "green", "Competitive": "orange", "Hard to fill": "red"}[o["rating"]]
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Relevant postings", brief["demand"]["relevant_postings"])
    comp = brief["compensation"]
    m2.metric("Median pay (annual)", f"{comp['currency']} {comp['median']:,.0f}" if comp.get("median") else "n/a")
    m3.metric("Pay disclosed", f"{comp['disclosure_rate_pct']}%")
    m4.markdown(f"**Hiring outlook**  \n:{colour}[**{o['rating']}**]")

    tab_brief, tab_json, tab_sources, tab_trace = st.tabs(["📄 Brief", "🧾 JSON", "🔗 Source postings", "🛠 Run trace"])
    with tab_brief:
        st.markdown(md.split("\n## Source postings")[0])
    with tab_json:
        st.json(brief, expanded=False)
    with tab_sources:
        st.dataframe(brief["sources"], use_container_width=True,
                     column_config={"url": st.column_config.LinkColumn("url")})
    with tab_trace:
        st.json({"search_plan": ss.result.get("search_plan"), "queries": brief["run_notes"]["queries"],
                 "notes": ss.result.get("notes"), "errors": ss.result.get("errors")})

    slug = brief["role"].lower().replace(" ", "_")
    d1, d2 = st.columns(2)
    d1.download_button("⬇ Download JSON", json.dumps(brief, indent=2, ensure_ascii=False), f"{slug}_brief.json", "application/json")
    d2.download_button("⬇ Download Markdown", md, f"{slug}_brief.md", "text/markdown")
