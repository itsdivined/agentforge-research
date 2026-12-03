"""Tests for graph routing and agent visitation order."""

from __future__ import annotations

from src.agents.critic import route_after_critic
from src.agents.graph import ResearchCrew, build_graph
from src.agents.state import ResearchState


def test_build_graph_compiles():
    graph = build_graph()
    assert graph is not None


def test_route_after_critic_loops_when_needed():
    state: ResearchState = {
        "question": "q",
        "needs_more_research": True,
        "loop_count": 1,
    }
    assert route_after_critic(state) == "researcher"


def test_route_after_critic_goes_to_writer():
    state: ResearchState = {
        "question": "q",
        "needs_more_research": False,
        "loop_count": 1,
    }
    assert route_after_critic(state) == "writer"


def test_research_run_visits_all_agents():
    result = ResearchCrew().run(
        "How do multi-agent critique loops improve research quality?"
    )
    agents = [step["agent"] for step in result["trace"]]
    assert "planner" in agents
    assert "researcher" in agents
    assert "critic" in agents
    assert "writer" in agents
    # Planner first, writer last
    assert agents[0] == "planner"
    assert agents[-1] == "writer"


def test_critic_can_trigger_extra_research_pass():
    result = ResearchCrew().run(
        "How do multi-agent critique loops improve research quality compared to RAG?"
    )
    agents = [step["agent"] for step in result["trace"]]
    # Mock critic requests a second research pass on the first review
    assert agents.count("researcher") >= 2
    assert agents.count("critic") >= 2
    assert result["loop_count"] >= 1
