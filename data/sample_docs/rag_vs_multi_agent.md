# RAG vs Multi-Agent Research

Retrieval-augmented generation (RAG) answers a query from retrieved chunks with one
generation step. Multi-agent research adds planning, iterative evidence gathering,
and critique before writing.

| Concern | Single RAG agent | Multi-agent research |
|---------|------------------|----------------------|
| Planning | Implicit in prompt | Explicit planner agent |
| Coverage | One retrieval pass | Multiple sub-task searches |
| Quality | Prompt-dependent | Critic can force re-research |
| Trace | Optional | First-class agent steps |

Both patterns are useful. RAG shines for grounded Q&A; multi-agent systems shine when
the question needs decomposition and quality gates.
