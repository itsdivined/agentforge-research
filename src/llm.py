"""LLM providers: mock (default), OpenAI, Ollama."""

from __future__ import annotations

import json
import re
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from src.config import get_settings


class MockLLM:
    """Deterministic offline LLM used for demos and tests (no API keys)."""

    def invoke(self, messages: list) -> AIMessage:
        system = ""
        user = ""
        for msg in messages:
            if isinstance(msg, SystemMessage):
                system = str(msg.content)
            elif isinstance(msg, HumanMessage):
                user = str(msg.content)

        role = _detect_role(system)
        if role == "planner":
            return AIMessage(content=_mock_plan(user))
        if role == "researcher":
            return AIMessage(content=_mock_research_notes(user))
        if role == "critic":
            return AIMessage(content=_mock_critique(user))
        if role == "writer":
            return AIMessage(content=_mock_report(user))
        return AIMessage(content=f"Acknowledged: {user[:400]}")


def _detect_role(system: str) -> str:
    lower = system.lower()
    for role in ("planner", "researcher", "critic", "writer"):
        if role in lower:
            return role
    return "generic"


def _mock_plan(user: str) -> str:
    question = _extract_field(user, "question") or user.strip()
    tasks = [
        f"Define key concepts related to: {question}",
        f"Compare approaches or trade-offs for: {question}",
        f"Summarize practical implications and risks for: {question}",
    ]
    return json.dumps({"sub_tasks": tasks}, indent=2)


def _mock_research_notes(user: str) -> str:
    evidence = _extract_field(user, "evidence") or "No evidence provided."
    task = _extract_field(user, "task") or "general research"
    return (
        f"### Notes for: {task}\n"
        f"Synthesized from available evidence:\n{evidence[:1200]}\n"
        "Confidence: medium (mock provider)."
    )


def _mock_critique(user: str) -> str:
    evidence = user.lower()
    loop = 0
    match = re.search(r"loop_count:\s*(\d+)", user, re.I)
    if match:
        loop = int(match.group(1))

    thin = ("no evidence" in evidence) or (evidence.count("[") < 2)
    # First pass always requests one more research cycle so demos show the critique loop.
    if loop < 1:
        reason = (
            "Evidence is thin or poorly cited. Gather more sources for uncovered sub-tasks."
            if thin
            else "Coverage is incomplete on trade-offs. Re-research remaining sub-tasks with fresh sources."
        )
        return json.dumps(
            {
                "approved": False,
                "needs_more_research": True,
                "feedback": reason,
            }
        )
    return json.dumps(
        {
            "approved": True,
            "needs_more_research": False,
            "feedback": "Claims are adequately supported after the follow-up research pass.",
        }
    )


def _mock_report(user: str) -> str:
    question = _extract_field(user, "question") or "Research question"
    plan = _extract_field(user, "plan") or ""
    evidence = _extract_field(user, "evidence") or ""
    critique = _extract_field(user, "critique") or ""

    return f"""# Research Report

## Question
{question}

## Executive Summary
This report was produced by AgentForge's Planner → Researcher → Critic → Writer pipeline
(mock LLM mode). The agents decomposed the question, gathered local evidence, ran a critique
pass, and synthesized the findings below.

## Findings
{evidence[:2000] if evidence else "Evidence was limited; see Sources for indexed documents."}

## Plan Coverage
{plan[:800] if plan else "See agent trace for sub-tasks."}

## Critique Notes
{critique[:500] if critique else "Approved after review."}

## Sources
Sources are listed in the structured run result and typically include local knowledge files
such as `[multi_agent_systems.md]` and `[langgraph_orchestration.md]`.

## Confidence
Medium — generated with the offline mock provider for reproducible demos.
"""


def _extract_field(text: str, field: str) -> str:
    pattern = rf"{field}:\s*(.*?)(?:\n(?:[a-z_]+):|$)"
    match = re.search(pattern, text, re.I | re.S)
    if match:
        return match.group(1).strip()
    return ""


def get_llm() -> Any:
    settings = get_settings()
    if settings.llm_provider == "openai" and settings.openai_api_key:
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model="gpt-4o-mini",
            api_key=settings.openai_api_key,
            temperature=0,
        )
    if settings.llm_provider == "ollama":
        from langchain_community.chat_models import ChatOllama

        return ChatOllama(
            base_url=settings.ollama_base_url,
            model=settings.ollama_model,
            temperature=0,
        )
    return MockLLM()


def llm_invoke(system: str, user: str) -> str:
    llm = get_llm()
    result = llm.invoke(
        [SystemMessage(content=system), HumanMessage(content=user)]
    )
    return str(result.content)
