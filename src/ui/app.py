"""Streamlit demo: question → agent trace → markdown report."""

from __future__ import annotations

import json
from pathlib import Path

import streamlit as st

from src.agents.graph import ResearchCrew
from src.config import get_settings
from src.knowledge.search import get_knowledge_search

st.set_page_config(
    page_title="AgentForge Research",
    page_icon="⚒️",
    layout="wide",
)

settings = get_settings()


def main() -> None:
    st.title("AgentForge")
    st.caption(
        "Multi-agent research pipeline — Planner → Researcher → Critic → Writer "
        f"(LLM: `{settings.llm_provider}`)"
    )

    with st.sidebar:
        st.header("Corpus")
        stats = get_knowledge_search().stats()
        st.write(f"Documents: **{stats['documents']}**")
        st.write(f"Search: `{stats['search_backend']}`")
        st.write("Sources:")
        for name in stats["sources"]:
            st.markdown(f"- `{name}`")

        st.divider()
        st.markdown("### Sample findings")
        findings = settings.findings_dir / "sample_report.md"
        if findings.exists():
            if st.button("Load committed sample run"):
                st.session_state["load_sample"] = True

    default_q = (
        "How do multi-agent critique loops improve research quality compared to single-pass RAG?"
    )
    question = st.text_area("Research question", value=default_q, height=100)
    run = st.button("Run research", type="primary")

    if st.session_state.get("load_sample"):
        _show_sample_findings()
        return

    if run:
        with st.spinner("Agents collaborating..."):
            result = ResearchCrew().run(question.strip())
        _render_result(result)


def _show_sample_findings() -> None:
    report_path = settings.findings_dir / "sample_report.md"
    meta_path = settings.findings_dir / "sample_run.json"
    st.subheader("Committed sample findings")
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        st.json(
            {
                "question": meta.get("question"),
                "loop_count": meta.get("loop_count"),
                "tokens_est": meta.get("tokens_est"),
                "sources": meta.get("sources"),
            }
        )
        with st.expander("Agent trace", expanded=True):
            for step in meta.get("trace", []):
                st.markdown(
                    f"**{step.get('agent')}** — {step.get('action')}: {step.get('detail')}"
                )
    if report_path.exists():
        st.markdown(report_path.read_text(encoding="utf-8"))


def _render_result(result: dict) -> None:
    cols = st.columns(4)
    cols[0].metric("Critic loops", result.get("loop_count", 0))
    cols[1].metric("Tokens (est.)", result.get("tokens_est", 0))
    cols[2].metric("Cost USD (est.)", f"{result.get('cost_est_usd', 0):.5f}")
    cols[3].metric("Sources", len(result.get("sources") or []))

    st.subheader("Plan")
    for task in result.get("sub_tasks") or []:
        st.markdown(f"- {task}")

    st.subheader("Agent trace")
    for step in result.get("trace") or []:
        st.markdown(
            f"1. **{step.get('agent')}** — `{step.get('action')}` — {step.get('detail')}"
        )

    critique = result.get("critique") or {}
    if critique:
        st.subheader("Critique")
        st.write(critique.get("feedback", ""))

    st.subheader("Report")
    st.markdown(result.get("report") or "_empty_")

    st.subheader("Sources")
    for src in result.get("sources") or []:
        st.markdown(f"- `{src}`")

    with st.expander("Raw JSON"):
        st.json(result)


if __name__ == "__main__":
    main()
else:
    main()
