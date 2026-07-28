"""
chunker.py
Splits loaded page records into smaller, overlapping chunks suitable for
embedding and retrieval, while preserving doc/page metadata for citation.
"""
import re
from dataclasses import dataclass
from typing import List

from loader import PageRecord


@dataclass
class Chunk:
    chunk_id: str    # e.g. "policy.pdf#p1-c0"
    doc_name: str
    page: int
    text: str


def _split_sentences(text: str) -> List[str]:
    # Simple sentence splitter; good enough for policy-style prose.
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]


def chunk_pages(
    pages: List[PageRecord],
    max_chunk_chars: int = 600,
    overlap_sentences: int = 1,
) -> List[Chunk]:
    """
    Groups sentences from each page into chunks of roughly max_chunk_chars,
    with a small sentence overlap between consecutive chunks so relevant
    context isn't lost at chunk boundaries.
    """
    chunks: List[Chunk] = []

    for page in pages:
        sentences = _split_sentences(page.text)
        if not sentences:
            continue

        current: List[str] = []
        current_len = 0
        chunk_idx = 0

        def flush():
            nonlocal current, current_len, chunk_idx
            if current:
                chunks.append(
                    Chunk(
                        chunk_id=f"{page.doc_name}#p{page.page}-c{chunk_idx}",
                        doc_name=page.doc_name,
                        page=page.page,
                        text=" ".join(current),
                    )
                )
                chunk_idx += 1

        for sentence in sentences:
            if current_len + len(sentence) > max_chunk_chars and current:
                flush()
                # carry the overlap forward into the next chunk
                current = current[-overlap_sentences:] if overlap_sentences else []
                current_len = sum(len(s) for s in current)
            current.append(sentence)
            current_len += len(sentence)

        flush()

    return chunks
