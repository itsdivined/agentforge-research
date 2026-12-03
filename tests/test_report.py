"""Tests for final report shape and knowledge search."""

from __future__ import annotations

from src.agents.graph import run_research
from src.knowledge.search import get_knowledge_search


def test_report_is_markdown_with_sources():
    result = run_research(
        "What is the difference between RAG and multi-agent research systems?"
    )
    report = result["report"]
    assert isinstance(report, str)
    assert len(report) > 100
    assert "#" in report
    assert result["sources"], "expected at least one source"
    assert "## Sources" in report or any(
        f"[{s}]" in report or s in report for s in result["sources"]
    )


def test_result_includes_usage_and_plan():
    result = run_research("Why track token cost in multi-agent systems?")
    assert result["sub_tasks"]
    assert result["tokens_est"] > 0
    assert "llm_provider" in result
    assert isinstance(result["trace"], list)
    assert len(result["trace"]) >= 4


def test_knowledge_search_finds_local_docs():
    search = get_knowledge_search()
    hits = search.search_local("LangGraph critique loop shared state")
    assert hits, "expected keyword hits from sample_docs"
    assert all(h.origin == "local" for h in hits)


def test_web_stub_returns_deterministic_hits():
    search = get_knowledge_search()
    hits = search.search_web_stub("multi-agent research")
    assert len(hits) == 2
    assert all(h.origin == "web" for h in hits)
    assert hits[0].source.startswith("web:")
