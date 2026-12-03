"""Local document search + mock web stub."""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

from src.config import get_settings
from src.knowledge.loader import Document, load_documents


@dataclass
class SearchHit:
    source: str
    excerpt: str
    score: float
    origin: str  # local | web


class KnowledgeSearch:
    """Keyword search by default; optional Chroma + MiniLM when configured."""

    def __init__(self) -> None:
        self.settings = get_settings()
        self.documents = load_documents(self.settings.sample_docs_dir)
        self._chroma = None
        if self.settings.search_backend == "chroma":
            self._init_chroma()

    def _init_chroma(self) -> None:
        try:
            import chromadb
            from chromadb.utils import embedding_functions

            client = chromadb.PersistentClient(path=self.settings.chroma_persist_dir)
            ef = embedding_functions.SentenceTransformerEmbeddingFunction(
                model_name="all-MiniLM-L6-v2"
            )
            collection = client.get_or_create_collection(
                name="agentforge_docs",
                embedding_function=ef,
            )
            if collection.count() == 0 and self.documents:
                collection.add(
                    ids=[f"doc-{i}" for i in range(len(self.documents))],
                    documents=[d.content for d in self.documents],
                    metadatas=[{"source": d.source} for d in self.documents],
                )
            self._chroma = collection
        except Exception:
            # Fall back to keyword search if chroma/model unavailable
            self._chroma = None

    def search_local(self, query: str, top_k: int | None = None) -> list[SearchHit]:
        k = top_k or self.settings.top_k
        if self._chroma is not None:
            return self._search_chroma(query, k)
        return self._search_keyword(query, k)

    def _search_keyword(self, query: str, top_k: int) -> list[SearchHit]:
        tokens = {t.lower() for t in re.findall(r"[a-zA-Z0-9_]+", query) if len(t) > 2}
        if not tokens:
            tokens = {query.lower()}

        scored: list[tuple[float, Document, str]] = []
        for doc in self.documents:
            lower = doc.content.lower()
            score = sum(1.0 for t in tokens if t in lower)
            if score <= 0:
                continue
            excerpt = _best_excerpt(doc.content, tokens)
            scored.append((score, doc, excerpt))

        scored.sort(key=lambda x: x[0], reverse=True)
        hits: list[SearchHit] = []
        for score, doc, excerpt in scored[:top_k]:
            hits.append(
                SearchHit(
                    source=doc.source,
                    excerpt=excerpt,
                    score=score,
                    origin="local",
                )
            )
        return hits

    def _search_chroma(self, query: str, top_k: int) -> list[SearchHit]:
        result = self._chroma.query(query_texts=[query], n_results=top_k)
        hits: list[SearchHit] = []
        docs = (result.get("documents") or [[]])[0]
        metas = (result.get("metadatas") or [[]])[0]
        dists = (result.get("distances") or [[]])[0]
        for i, text in enumerate(docs):
            source = metas[i].get("source", "unknown") if i < len(metas) else "unknown"
            dist = dists[i] if i < len(dists) else 1.0
            hits.append(
                SearchHit(
                    source=source,
                    excerpt=text[:400],
                    score=float(1.0 / (1.0 + dist)),
                    origin="local",
                )
            )
        return hits

    def search_web_stub(self, query: str) -> list[SearchHit]:
        """Deterministic offline stand-in for a web search API."""
        slug = re.sub(r"[^a-z0-9]+", "-", query.lower()).strip("-")[:48] or "topic"
        return [
            SearchHit(
                source=f"web:{slug}-overview",
                excerpt=(
                    f"Public overview related to '{query}': industry write-ups emphasize "
                    "decomposition, cited evidence, and critique loops in multi-agent research systems."
                ),
                score=0.55,
                origin="web",
            ),
            SearchHit(
                source=f"web:{slug}-practices",
                excerpt=(
                    f"Best-practice notes for '{query}': keep shared state typed, cap critic loops, "
                    "and expose an agent trace for debugging and portfolio demos."
                ),
                score=0.5,
                origin="web",
            ),
        ]

    def search(self, query: str, top_k: int | None = None, include_web: bool = True) -> list[SearchHit]:
        hits = self.search_local(query, top_k=top_k)
        if include_web:
            hits.extend(self.search_web_stub(query))
        return hits

    def format_hits(self, hits: list[SearchHit]) -> str:
        lines = []
        for h in hits:
            lines.append(f"- [{h.source}] ({h.origin}, score={h.score:.2f}): {h.excerpt}")
        return "\n".join(lines) if lines else "No evidence found."

    def stats(self) -> dict[str, Any]:
        return {
            "documents": len(self.documents),
            "search_backend": "chroma" if self._chroma is not None else "keyword",
            "sources": [d.source for d in self.documents],
        }


def _best_excerpt(content: str, tokens: set[str], width: int = 320) -> str:
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", content) if p.strip()]
    best = paragraphs[0] if paragraphs else content[:width]
    best_score = -1
    for para in paragraphs:
        lower = para.lower()
        score = sum(1 for t in tokens if t in lower)
        if score > best_score:
            best_score = score
            best = para
    return best[:width].strip()


@lru_cache
def get_knowledge_search() -> KnowledgeSearch:
    return KnowledgeSearch()
