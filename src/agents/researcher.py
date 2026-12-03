"""Researcher agent — gathers evidence via local search + web stub."""

from __future__ import annotations

from typing import Any

from src.agents.prompts import RESEARCHER_SYSTEM
from src.agents.state import ResearchState
from src.knowledge.search import get_knowledge_search
from src.llm import llm_invoke


def researcher_node(state: ResearchState) -> dict[str, Any]:
    search = get_knowledge_search()
    question = state["question"]
    sub_tasks = state.get("sub_tasks") or [question]
    loop = state.get("loop_count", 0)

    # On follow-up loops, focus on tasks that still lack citations
    existing_sources = {e.get("source") for e in state.get("evidence", [])}
    tasks = sub_tasks if loop == 0 else sub_tasks[-2:] or sub_tasks

    evidence_items: list[dict[str, Any]] = []
    notes: list[str] = []
    sources: list[str] = []
    tokens_total = 0

    for task in tasks:
        hits = search.search(task, include_web=True)
        if loop > 0:
            # Prefer previously unseen sources on re-research
            hits = sorted(
                hits,
                key=lambda h: (h.source in existing_sources, -h.score),
            )
        formatted = search.format_hits(hits)
        raw_notes = llm_invoke(
            RESEARCHER_SYSTEM,
            f"task: {task}\nevidence:\n{formatted}",
        )
        tokens_total += max(30, len(raw_notes) // 4)
        notes.append(raw_notes)
        for hit in hits:
            evidence_items.append(
                {
                    "task": task,
                    "source": hit.source,
                    "excerpt": hit.excerpt,
                    "score": hit.score,
                    "origin": hit.origin,
                }
            )
            sources.append(hit.source)

    detail = f"Gathered {len(evidence_items)} evidence items across {len(tasks)} task(s)"
    return {
        "evidence": evidence_items,
        "notes": notes,
        "sources": sources,
        "tokens_est": state.get("tokens_est", 0) + tokens_total,
        "cost_est_usd": round(
            state.get("cost_est_usd", 0.0) + tokens_total * 0.000002, 6
        ),
        "trace": [
            {
                "agent": "researcher",
                "action": "gathered_evidence",
                "detail": detail,
                "tokens_est": tokens_total,
            }
        ],
    }
