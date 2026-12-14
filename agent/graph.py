"""The LangGraph StateGraph: nodes, edges and the two routing decisions.

    START -> intake -> assess_clarity --clear--> plan_search -> fetch_agent --calls--> tools -> collect
                          ^     |                                  ^                         |
                          |   unclear                              |        too few, retries left
                          |     v                                  +------- broaden <--------+
                          +-- clarify (interrupt)                                            |
                                                        enough / retries used up: Send x N   v
                                                analyse_batch (parallel) -> merge -> write_brief -> render -> END
"""
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode
from langgraph.store.memory import InMemoryStore

from agent import nodes
from agent.routing import route_after_clarity, route_after_collect, route_after_fetch_agent
from agent.state import AgentState
from tools.adzuna_tool import search_job_postings


def build_graph(checkpointer=None, store=None):
    g = StateGraph(AgentState)

    g.add_node("intake", nodes.intake)
    g.add_node("assess_clarity", nodes.assess_clarity)
    g.add_node("clarify", nodes.clarify)                 # human-in-the-loop pause
    g.add_node("plan_search", nodes.plan_search)
    g.add_node("fetch_agent", nodes.fetch_agent)         # LLM chooses tool calls
    g.add_node("tools", ToolNode([search_job_postings]))  # executes them
    g.add_node("collect", nodes.collect)                 # dedupe + relevance
    g.add_node("broaden", nodes.broaden)
    g.add_node("analyse_batch", nodes.analyse_batch)     # fan-out target for Send
    g.add_node("merge", nodes.merge)
    g.add_node("write_brief", nodes.write_brief)
    g.add_node("render", nodes.render)

    g.add_edge(START, "intake")
    g.add_edge("intake", "assess_clarity")
    g.add_conditional_edges("assess_clarity", route_after_clarity, ["clarify", "plan_search"])
    g.add_edge("clarify", "assess_clarity")              # re-check: answers may still be vague
    g.add_edge("plan_search", "fetch_agent")
    g.add_conditional_edges("fetch_agent", route_after_fetch_agent, ["tools", "collect"])
    g.add_edge("tools", "collect")
    g.add_conditional_edges("collect", route_after_collect, ["broaden", "analyse_batch", "merge"])
    g.add_edge("broaden", "fetch_agent")
    g.add_edge("analyse_batch", "merge")                 # merge waits for every batch
    g.add_edge("merge", "write_brief")
    g.add_edge("write_brief", "render")
    g.add_edge("render", END)

    return g.compile(checkpointer=checkpointer or MemorySaver(), store=store or InMemoryStore())


graph = build_graph()
