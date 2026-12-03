"""Critic agent — challenges weak evidence and may request another research pass."""

from __future__ import annotations

import json
from typing import Any

from src.agents.prompts import CRITIC_SYSTEM
from src.agents.state import ResearchState
from src.config import get_settings
from src.llm import llm_invoke


def critic_node(state: ResearchState) -> dict[str, Any]:
    settings = get_settings()
    loop = state.get("loop_count", 0)
    evidence = state.get("evidence") or []
    notes = state.get("notes") or []
    sources = sorted(set(state.get("sources") or []))

    payload = (
        f"question: {state['question']}\n"
        f"loop_count: {loop}\n"
        f"max_loops: {settings.max_critic_loops}\n"
        f"sources ({len(sources)}): {', '.join(sources)}\n"
        f"evidence_count: {len(evidence)}\n"
        f"notes:\n" + "\n---\n".join(notes[:4])
    )
    raw = llm_invoke(CRITIC_SYSTEM, payload)
    critique = _parse_critique(raw, evidence_count=len(evidence), loop=loop)

    # Hard cap: never request more research beyond max loops
    if critique.get("needs_more_research") and loop + 1 >= settings.max_critic_loops:
        critique["needs_more_research"] = False
        critique["approved"] = True
        critique["feedback"] = (
            critique.get("feedback", "")
            + " (max critic loops reached; proceeding to writer)."
        ).strip()

    tokens = max(25, len(raw) // 4)
    next_loop = loop + (1 if critique.get("needs_more_research") else 0)

    return {
        "critique": critique,
        "needs_more_research": bool(critique.get("needs_more_research")),
        "loop_count": next_loop if critique.get("needs_more_research") else loop,
        "tokens_est": state.get("tokens_est", 0) + tokens,
        "cost_est_usd": round(state.get("cost_est_usd", 0.0) + tokens * 0.000002, 6),
        "trace": [
            {
                "agent": "critic",
                "action": "reviewed_evidence",
                "detail": critique.get("feedback", ""),
                "tokens_est": tokens,
            }
        ],
    }


def _parse_critique(raw: str, evidence_count: int, loop: int) -> dict[str, Any]:
    try:
        data = json.loads(raw)
        return {
            "approved": bool(data.get("approved", False)),
            "needs_more_research": bool(data.get("needs_more_research", False)),
            "feedback": str(data.get("feedback", "")),
        }
    except json.JSONDecodeError:
        thin = evidence_count < 2
        return {
            "approved": not thin or loop >= 1,
            "needs_more_research": thin and loop < 1,
            "feedback": raw[:400] or "Unable to parse critique; applied heuristic.",
        }


def route_after_critic(state: ResearchState) -> str:
    if state.get("needs_more_research"):
        return "researcher"
    return "writer"
