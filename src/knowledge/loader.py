"""Load markdown/text documents from the sample corpus."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass
class Document:
    source: str
    content: str
    path: str


def load_documents(docs_dir: Path) -> list[Document]:
    docs: list[Document] = []
    if not docs_dir.exists():
        return docs
    for path in sorted(docs_dir.rglob("*")):
        if path.suffix.lower() not in {".md", ".txt"}:
            continue
        text = path.read_text(encoding="utf-8", errors="ignore").strip()
        if not text:
            continue
        docs.append(Document(source=path.name, content=text, path=str(path)))
    return docs
