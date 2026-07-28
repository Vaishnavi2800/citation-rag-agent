"""
embeddings.py
Wraps a sentence-transformers model to turn text into vectors for FAISS.
Runs fully locally (downloads the model once from Hugging Face on first
use, then it's cached) -- no API key required.
"""
from functools import lru_cache
from typing import List

import numpy as np

MODEL_NAME = "all-MiniLM-L6-v2"  # small, fast, good quality-for-size tradeoff


@lru_cache(maxsize=1)
def _get_model():
    # Imported lazily so importing this module doesn't force a torch/model
    # load until embeddings are actually needed.
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(MODEL_NAME)


def embed_texts(texts: List[str]) -> np.ndarray:
    """Returns an (N, D) float32 array of L2-normalized embeddings."""
    model = _get_model()
    vectors = model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True,  # so inner product == cosine similarity
        show_progress_bar=False,
    )
    return vectors.astype("float32")


def embed_query(query: str) -> np.ndarray:
    return embed_texts([query])[0]
