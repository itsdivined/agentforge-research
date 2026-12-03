# Evaluation and Cost Tracking

Multi-agent runs cost more tokens than a single completion. Track:

- **Tokens / estimated cost** per agent and per run
- **Loop count** for critic → researcher cycles
- **Source coverage**: fraction of sub-tasks with at least one citation

## Lightweight offline eval

Even with a mock LLM, assert:

1. The graph visits planner, researcher, critic, and writer.
2. The final report is non-empty markdown with a Sources section.
3. Trace length grows with critic loops when evidence is initially thin.
