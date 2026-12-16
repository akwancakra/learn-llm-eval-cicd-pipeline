from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

STOPWORDS = {"what", "when", "where", "which", "does", "have", "with", "from", "that", "this", "your", "for", "the", "are"}


@dataclass(frozen=True)
class RetrievedChunk:
    doc_id: str
    content: str
    score: int


def tokenize(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9%]+", text.lower()) if len(w) > 2 and w not in STOPWORDS}


class LocalKnowledgeRetriever:
    def __init__(self, kb_dir: str | Path = "datasets/knowledge_base") -> None:
        self.kb_dir = Path(kb_dir)

    def search(self, query: str, top_k: int = 2) -> list[RetrievedChunk]:
        q_tokens = tokenize(query)
        results: list[RetrievedChunk] = []
        for path in sorted(self.kb_dir.glob("*.md")):
            content = path.read_text(encoding="utf-8").strip()
            overlap = len(q_tokens.intersection(tokenize(content)))
            if overlap >= 2:
                results.append(RetrievedChunk(doc_id=path.stem, content=content, score=overlap))
        results.sort(key=lambda item: item.score, reverse=True)
        return results[:top_k]
