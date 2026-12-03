# Multi-Agent Systems

Multi-agent systems (MAS) coordinate specialized agents that share state and hand off work.
Unlike a single ReAct agent that loops over tools, a crew assigns roles — planner, researcher,
critic, writer — and routes messages through an explicit graph.

## Design patterns

- **Pipeline**: fixed sequence of agents (plan → research → write).
- **Critique loop**: a critic agent can reject incomplete evidence and send work back.
- **Shared state**: a typed state object carries the query, plan, evidence, and report.

## Why it matters

Recruiters and production teams look for orchestration skill: handoffs, termination conditions,
observability (traces), and cost control across multiple LLM calls. Critique loops reduce
hallucinated claims by forcing another research pass when sources are thin.
