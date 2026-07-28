"""
utils.py
Small shared helpers: project paths and the end-to-end "build or load index"
routine used by both app.py and any CLI script.
"""
import os

from loader import load_documents
from chunker import chunk_pages
from retriever import FaissRetriever

# Below this cosine-similarity score, the top retrieved chunk is considered
# too weak to answer confidently, and the agent abstains instead of guessing.
NO_ANSWER_THRESHOLD = 0.35

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(HERE)
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
VECTORSTORE_DIR = os.path.join(PROJECT_ROOT, "vectorstore")


def get_or_build_retriever(data_dir: str = DATA_DIR, vectorstore_dir: str = VECTORSTORE_DIR,
                            force_rebuild: bool = False) -> FaissRetriever:
    """
    Loads a previously saved FAISS index if present (and not forcing a
    rebuild); otherwise builds one from the documents in data_dir and saves
    it for next time.
    """
    if not force_rebuild:
        try:
            return FaissRetriever.load(vectorstore_dir)
        except FileNotFoundError:
            pass  # fall through to build

    pages = load_documents(data_dir)
    chunks = chunk_pages(pages)
    retriever = FaissRetriever.build(chunks)
    retriever.save(vectorstore_dir)
    return retriever
