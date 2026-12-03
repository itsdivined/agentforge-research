"""REST API: /health and /research."""

from __future__ import annotations

from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.agents.graph import ResearchCrew
from src.config import get_settings
from src.knowledge.search import get_knowledge_search

app = FastAPI(
    title="AgentForge Research API",
    description="Multi-agent research report pipeline (Planner / Researcher / Critic / Writer)",
    version="0.1.0",
)


class ResearchRequest(BaseModel):
    question: str = Field(..., min_length=3, examples=[
        "How do multi-agent critique loops improve research quality?"
    ])


class ResearchResponse(BaseModel):
    question: str
    sub_tasks: list[str]
    report: str
    sources: list[str]
    trace: list[dict[str, Any]]
    loop_count: int
    tokens_est: int
    cost_est_usd: float
    llm_provider: str
    critique: dict[str, Any]


@app.get("/health")
def health() -> dict[str, Any]:
    settings = get_settings()
    knowledge = get_knowledge_search()
    return {
        "status": "ok",
        "service": "agentforge-research",
        "llm_provider": settings.llm_provider,
        "knowledge": knowledge.stats(),
    }


@app.post("/research", response_model=ResearchResponse)
def research(req: ResearchRequest) -> ResearchResponse:
    question = req.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="question must not be empty")
    result = ResearchCrew().run(question)
    return ResearchResponse(
        question=result["question"],
        sub_tasks=result["sub_tasks"],
        report=result["report"],
        sources=result["sources"],
        trace=result["trace"],
        loop_count=result["loop_count"],
        tokens_est=result["tokens_est"],
        cost_est_usd=result["cost_est_usd"],
        llm_provider=result["llm_provider"],
        critique=result.get("critique") or {},
    )
