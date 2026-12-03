"""Writer agent — synthesizes the final cited markdown report."""

from __future__ import annotations

from typing import Any

from src.agents.prompts import WRITER_SYSTEM
from src.agents.state import ResearchState
from src.llm import llm_invoke


def writer_node(state: ResearchState) -> dict[str, Any]:
    sources = sorted(set(state.get("sources") or []))
    evidence_lines = []
    for item in state.get("evidence") or []:
        evidence_lines.append(
            f"- [{item.get('source')}] {item.get('excerpt', '')[:220]}"
        )
    evidence_block = "\n".join(evidence_lines) or "No evidence."
    plan_block = "\n".join(f"- {t}" for t in (state.get("sub_tasks") or []))
    critique = state.get("critique") or {}

    user = (
        f"question: {state['question']}\n"
        f"plan:\n{plan_block}\n"
        f"evidence:\n{evidence_block}\n"
        f"critique: {critique.get('feedback', '')}\n"
        f"sources: {', '.join(sources)}"
    )
    report = llm_invoke(WRITER_SYSTEM, user)

    # Ensure a Sources section exists even if the LLM omitted it
    if "## Sources" not in report and sources:
        report = report.rstrip() + "\n\n## Sources\n" + "\n".join(f"- [{s}]" for s in sources)

    tokens = max(50, len(report) // 4)
    return {
        "report": report,
        "sources": sources,
        "tokens_est": state.get("tokens_est", 0) + tokens,
        "cost_est_usd": round(state.get("cost_est_usd", 0.0) + tokens * 0.000002, 6),
        "trace": [
            {
                "agent": "writer",
                "action": "wrote_report",
                "detail": f"Report length={len(report)} chars; sources={len(sources)}",
                "tokens_est": tokens,
            }
        ],
    }
