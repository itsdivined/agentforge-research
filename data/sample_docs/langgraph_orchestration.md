# LangGraph Orchestration

LangGraph models agent workflows as a state machine. Nodes update a shared TypedDict
state; edges decide the next node based on routing functions.

## Typical research graph

```
START → planner → researcher → critic → (loop to researcher) or → writer → END
```

Conditional edges after the critic check `needs_more_research` and `loop_count`
against a maximum so the system always terminates.

## Observability

Each node appends a trace entry: agent name, summary of action, and token/cost estimate.
Traces are surfaced in the UI so reviewers can see which agent did what and why.
