# AgentForge Research

> Multi-agent research assistant — Planner, Researcher, Critic, and Writer collaborate to produce a cited markdown report with a full agent trace.

[![Python](https://img.shields.io/badge/Python-3.12-blue)](https://python.org)
[![LangGraph](https://img.shields.io/badge/LangGraph-Multi--Agent-green)](https://langchain-ai.github.io/langgraph/)
[![FastAPI](https://img.shields.io/badge/FastAPI-API-teal)](https://fastapi.tiangolo.com)
[![Streamlit](https://img.shields.io/badge/Streamlit-UI-red)](https://streamlit.io)

## Overview

**AgentForge** demonstrates multi-agent orchestration beyond single-agent RAG:

| Agent | Role |
|-------|------|
| **Planner** | Splits the question into research sub-tasks |
| **Researcher** | Searches local docs + a deterministic web stub |
| **Critic** | Challenges weak claims; can loop back to Researcher |
| **Writer** | Synthesizes a structured, cited markdown report |

Default mode uses an offline **mock LLM** — no API keys required.

## Architecture

```mermaid
flowchart LR
    Q[Research_Question] --> P[Planner]
    P --> R[Researcher]
    R --> C[Critic]
    C -->|needs_more_research| R
    C -->|approved| W[Writer]
    W --> Report[Markdown_Report_plus_Trace]
    R --> KB[Local_Docs_plus_Web_Stub]
```

## Features

- Shared LangGraph state with planner → research → critique loop → writer
- Agent-step trace (who did what, token estimates, critic feedback)
- Local keyword search over `data/sample_docs` (optional Chroma + MiniLM)
- FastAPI `/health` + `/research` and Streamlit demo UI
- Committed **sample findings** under `data/findings/` so reviewers see a real run
- Docker Compose for UI + API

## Quick Start

### 1. Clone and install

```bash
git clone https://github.com/itsdivined/agentforge-research.git
cd agentforge-research
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
# source .venv/bin/activate
pip install -r requirements.txt
# Optional semantic search stack:
# pip install -r requirements-chroma.txt
```

### 2. Configure (optional)

```bash
cp .env.example .env
# LLM_PROVIDER=mock|ollama|openai
# SEARCH_BACKEND=keyword|chroma   # chroma needs requirements-chroma.txt
```

### 3. Run the Streamlit UI

```bash
streamlit run src/ui/app.py
```

Open http://localhost:8501

### 4. Run the API

```bash
uvicorn src.api.main:app --reload
```

```bash
curl -s http://localhost:8000/health
curl -s -X POST http://localhost:8000/research ^
  -H "Content-Type: application/json" ^
  -d "{\"question\":\"How do critique loops improve multi-agent research?\"}"
```

### 5. Tests

```bash
pytest tests/ -v
```

### 6. Docker

```bash
docker compose up --build
```

- UI: http://localhost:8501  
- API: http://localhost:8000/docs  

## Sample findings

A committed research run lives in:

- `data/findings/sample_report.md` — final markdown report
- `data/findings/sample_run.json` — question, plan, trace, sources, usage

Regenerate with:

```bash
python scripts/generate_findings.py
```

## Project layout

```
agentforge-research/
├── data/sample_docs/     # local knowledge corpus
├── data/findings/        # committed sample research artifacts
├── src/agents/           # planner, researcher, critic, writer, graph
├── src/knowledge/        # loader + search (+ web stub)
├── src/api/main.py       # FastAPI
├── src/ui/app.py         # Streamlit
├── scripts/generate_findings.py
└── tests/
```

## License

MIT
