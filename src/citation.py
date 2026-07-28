"""
citation.py
Formats retrieved chunks into human-readable source citations, e.g.
"[policy.pdf, Page 1]", and builds the citation list attached to each answer.
"""
from dataclasses import dataclass
from typing import List

from retriever import RetrievedChunk


@dataclass
class Citation:
    label: str      # e.g. "policy.pdf, Page 1"
    chunk_id: str
    snippet: str
    score: float


def _snippet(text: str, max_len: int = 220) -> str:
    text = " ".join(text.split())
    return text if len(text) <= max_len else text[: max_len - 3] + "..."


def format_source_label(doc_name: str, page: int) -> str:
    if doc_name.lower().endswith((".txt", ".md")):
        return doc_name  # no meaningful page number for plain text files
    return f"{doc_name}, Page {page}"


def build_citations(retrieved: List[RetrievedChunk]) -> List[Citation]:
    citations = []
    for r in retrieved:
        citations.append(
            Citation(
                label=format_source_label(r.chunk.doc_name, r.chunk.page),
                chunk_id=r.chunk.chunk_id,
                snippet=_snippet(r.chunk.text),
                score=round(r.score, 4),
            )
        )
    return citations


def citations_footer(citations: List[Citation]) -> str:
    """Renders a simple 'Source: [...]' footer for CLI/console display."""
    if not citations:
        return "No supporting source found."
    labels = ", ".join(f"[{c.label}]" for c in citations)
    return f"Source: {labels}"
