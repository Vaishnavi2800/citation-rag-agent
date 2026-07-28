"""
retriever.py
Builds/loads a FAISS vector index over document chunks and performs
similarity search to retrieve the top-k most relevant chunks for a query.
"""
import json
import os
from dataclasses import dataclass, asdict
from typing import List

import faiss
import numpy as np

from chunker import Chunk
from embeddings import embed_texts, embed_query

INDEX_FILE = "index.faiss"
META_FILE = "chunks.json"


@dataclass
class RetrievedChunk:
    chunk: Chunk
    score: float  # cosine similarity, higher = more relevant


class FaissRetriever:
    def __init__(self, chunks: List[Chunk], index: "faiss.Index"):
        self.chunks = chunks
        self.index = index

    @classmethod
    def build(cls, chunks: List[Chunk]) -> "FaissRetriever":
        if not chunks:
            raise ValueError("Cannot build an index over zero chunks.")
        vectors = embed_texts([c.text for c in chunks])
        dim = vectors.shape[1]
        index = faiss.IndexFlatIP(dim)  # inner product on normalized vectors = cosine sim
        index.add(vectors)
        return cls(chunks, index)

    def save(self, vectorstore_dir: str) -> None:
        os.makedirs(vectorstore_dir, exist_ok=True)
        faiss.write_index(self.index, os.path.join(vectorstore_dir, INDEX_FILE))
        with open(os.path.join(vectorstore_dir, META_FILE), "w", encoding="utf-8") as f:
            json.dump([asdict(c) for c in self.chunks], f, ensure_ascii=False)

    @classmethod
    def load(cls, vectorstore_dir: str) -> "FaissRetriever":
        index_path = os.path.join(vectorstore_dir, INDEX_FILE)
        meta_path = os.path.join(vectorstore_dir, META_FILE)
        if not (os.path.exists(index_path) and os.path.exists(meta_path)):
            raise FileNotFoundError("No saved index found; build it first.")
        index = faiss.read_index(index_path)
        with open(meta_path, "r", encoding="utf-8") as f:
            raw_chunks = json.load(f)
        chunks = [Chunk(**c) for c in raw_chunks]
        return cls(chunks, index)

    def retrieve(self, query: str, top_k: int = 5) -> List[RetrievedChunk]:
        query_vec = np.expand_dims(embed_query(query), axis=0)
        scores, idxs = self.index.search(query_vec, top_k)
        results = []
        for score, idx in zip(scores[0], idxs[0]):
            if idx == -1:
                continue
            results.append(RetrievedChunk(chunk=self.chunks[idx], score=float(score)))
        return results
