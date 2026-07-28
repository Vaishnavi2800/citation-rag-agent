"""Regression tests for the retrieval-confidence answer/abstain boundary."""
import os
import sys
import types
import unittest
from dataclasses import dataclass
from unittest.mock import patch


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_DIR = os.path.join(PROJECT_ROOT, "src")
sys.path[:0] = [PROJECT_ROOT, SRC_DIR]

# The tests exercise the answer/abstain branch only, so avoid loading the
# optional native FAISS and sentence-transformer dependencies at import time.
sys.modules.setdefault("faiss", types.ModuleType("faiss"))
sys.modules.setdefault("numpy", types.ModuleType("numpy"))
fake_loader = types.ModuleType("loader")
@dataclass
class PageRecord:
    source_file: str
    page: int
    text: str

fake_loader.PageRecord = PageRecord
fake_loader.load_documents = lambda data_dir: []
sys.modules.setdefault("loader", fake_loader)
fake_embeddings = types.ModuleType("embeddings")
fake_embeddings.embed_texts = lambda texts: None
fake_embeddings.embed_query = lambda query: None
sys.modules.setdefault("embeddings", fake_embeddings)

from run_questions import answer_one
from chunker import Chunk
from retriever import RetrievedChunk
from utils import NO_ANSWER_THRESHOLD


class FakeRetriever:
    """Returns a fixed ranked result without loading the embedding model."""

    def __init__(self, score):
        self.score = score

    def retrieve(self, query, top_k=5):
        return [
            RetrievedChunk(
                chunk=Chunk(
                    chunk_id="handbook.txt:p1:c1",
                    doc_name="handbook.txt",
                    page=1,
                    text="Employees receive 20 paid leave days each year.",
                ),
                score=self.score,
            )
        ]


class AnsweringTests(unittest.TestCase):
    @patch("run_questions.generate_answer", return_value=("Employees receive 20 paid leave days.", "extractive"))
    def test_known_answerable_question_returns_answer_and_citations(self, mock_generate):
        result = answer_one(
            "How many paid leave days are provided?",
            FakeRetriever(NO_ANSWER_THRESHOLD),
        )

        self.assertEqual(result["mode"], "extractive")
        self.assertTrue(result["citations"])
        mock_generate.assert_called_once()

    @patch("run_questions.generate_answer")
    def test_maternity_leave_question_abstains_below_threshold(self, mock_generate):
        result = answer_one(
            "What is the maternity leave policy?",
            FakeRetriever(NO_ANSWER_THRESHOLD - 0.01),
        )

        self.assertEqual(result["mode"], "no_answer")
        self.assertEqual(result["citations"], [])
        mock_generate.assert_not_called()


if __name__ == "__main__":
    unittest.main()
