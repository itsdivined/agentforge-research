"""Shared LangGraph state for the research crew."""

from __future__ import annotations

import operator
from typing import Annotated, Any, TypedDict


class TraceEvent(TypedDict, total=False):
    agent: str
    action: str
    detail: str
    tokens_est: int


def _merge_lists(left: list, right: list) -> list:
    return list(left or []) + list(right or [])


class ResearchState(TypedDict, total=False):
    question: str
    sub_tasks: list[str]
    evidence: Annotated[list[dict[str, Any]], _merge_lists]
    notes: Annotated[list[str], _merge_lists]
    critique: dict[str, Any]
    needs_more_research: bool
    loop_count: int
    report: str
    sources: Annotated[list[str], _merge_lists]
    trace: Annotated[list[TraceEvent], operator.add]
    tokens_est: int
    cost_est_usd: float
