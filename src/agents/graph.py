"""LangGraph wiring: Planner → Researcher → Critic ⇄ Researcher → Writer."""

from __future__ import annotations

from typing import Any

from langgraph.graph import END, START, StateGraph

from src.agents.critic import critic_node, route_after_critic
from src.agents.planner import planner_node
from src.agents.researcher import researcher_node
from src.agents.state import ResearchState
from src.agents.writer import writer_node
from src.config import get_settings


def build_graph():
    graph = StateGraph(ResearchState)
    graph.add_node("planner", planner_node)
    graph.add_node("researcher", researcher_node)
    graph.add_node("critic", critic_node)
    graph.add_node("writer", writer_node)

    graph.add_edge(START, "planner")
    graph.add_edge("planner", "researcher")
    graph.add_edge("researcher", "critic")
    graph.add_conditional_edges(
        "critic",
        route_after_critic,
        {"researcher": "researcher", "writer": "writer"},
    )
    graph.add_edge("writer", END)
    return graph.compile()


class ResearchCrew:
    """High-level interface for running the multi-agent research pipeline."""

    def __init__(self) -> None:
        self.settings = get_settings()
        self.graph = build_graph()

    def run(self, question: str) -> dict[str, Any]:
        initial: ResearchState = {
            "question": question,
            "sub_tasks": [],
            "evidence": [],
            "notes": [],
            "critique": {},
            "needs_more_research": False,
            "loop_count": 0,
            "report": "",
            "sources": [],
            "trace": [],
            "tokens_est": 0,
            "cost_est_usd": 0.0,
        }
        final = self.graph.invoke(initial)
        return {
            "question": final.get("question", question),
            "sub_tasks": final.get("sub_tasks", []),
            "report": final.get("report", ""),
            "sources": sorted(set(final.get("sources") or [])),
            "evidence": final.get("evidence", []),
            "notes": final.get("notes", []),
            "critique": final.get("critique", {}),
            "loop_count": final.get("loop_count", 0),
            "trace": final.get("trace", []),
            "tokens_est": final.get("tokens_est", 0),
            "cost_est_usd": final.get("cost_est_usd", 0.0),
            "llm_provider": self.settings.llm_provider,
        }


def run_research(question: str) -> dict[str, Any]:
    return ResearchCrew().run(question)
