"""Planner agent — decomposes the research question."""

from __future__ import annotations

import json
import re
from typing import Any

from src.agents.prompts import PLANNER_SYSTEM
from src.agents.state import ResearchState
from src.llm import llm_invoke


def planner_node(state: ResearchState) -> dict[str, Any]:
    question = state["question"]
    raw = llm_invoke(PLANNER_SYSTEM, f"question: {question}")
    sub_tasks = _parse_sub_tasks(raw, question)
    tokens = max(40, len(raw) // 4)
    return {
        "sub_tasks": sub_tasks,
        "tokens_est": state.get("tokens_est", 0) + tokens,
        "cost_est_usd": round(state.get("cost_est_usd", 0.0) + tokens * 0.000002, 6),
        "trace": [
            {
                "agent": "planner",
                "action": "created_plan",
                "detail": f"{len(sub_tasks)} sub-tasks",
                "tokens_est": tokens,
            }
        ],
    }


def _parse_sub_tasks(raw: str, question: str) -> list[str]:
    try:
        data = json.loads(raw)
        tasks = data.get("sub_tasks") or data.get("tasks")
        if isinstance(tasks, list) and tasks:
            return [str(t).strip() for t in tasks if str(t).strip()]
    except json.JSONDecodeError:
        pass

    bullets = re.findall(r"(?:^|\n)\s*(?:[-*]|\d+\.)\s+(.+)", raw)
    if bullets:
        return [b.strip() for b in bullets[:5]]

    return [
        f"Define key concepts related to: {question}",
        f"Compare approaches or trade-offs for: {question}",
        f"Summarize practical implications for: {question}",
    ]
