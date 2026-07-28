#!/usr/bin/env python3
"""
run_questions.py
Batch-runs every question in sample_questions.json through the retrieval +
generation pipeline (no Streamlit UI needed) and writes cited answers to
outputs/answers.json. Useful for generating the "Cited Answers" deliverable
and for quick end-to-end testing from the command line.

Usage:
    python run_questions.py
    python run_questions.py --ask "How many paid leave days are provided?"
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

from citation import build_citations, citations_footer
from generator import generate_answer
from utils import NO_ANSWER_THRESHOLD, get_or_build_retriever

HERE = os.path.dirname(os.path.abspath(__file__))
QUESTIONS_PATH = os.path.join(HERE, "sample_questions.json")
OUTPUT_PATH = os.path.join(HERE, "outputs", "answers.json")


def answer_one(question: str, retriever, top_k: int = 5) -> dict:
    retrieved = retriever.retrieve(question, top_k=top_k)
    top_score = retrieved[0].score if retrieved else 0.0

    if top_score < NO_ANSWER_THRESHOLD:
        return {
            "question": question,
            "answer": "The provided documents do not contain information about this question.",
            "mode": "no_answer",
            "citations": [],
        }

    answer_text, mode = generate_answer(question, retrieved)
    citations = build_citations(retrieved)
    return {
        "question": question,
        "answer": answer_text,
        "mode": mode,
        "citations": [c.__dict__ for c in citations],
    }


def main():
    parser = argparse.ArgumentParser(description="Batch-run the citation RAG agent")
    parser.add_argument("--ask", type=str, help="Ask a single ad-hoc question instead of the full set")
    parser.add_argument("--rebuild", action="store_true", help="Force rebuild the FAISS index from data/")
    args = parser.parse_args()

    print("Building/loading FAISS index (embedding model loads on first run)...")
    retriever = get_or_build_retriever(force_rebuild=args.rebuild)

    if args.ask:
        result = answer_one(args.ask, retriever)
        print(f"\nQ: {result['question']}")
        print(f"Mode: {result['mode']}")
        print(f"Answer: {result['answer']}")
        if result["citations"]:
            print(citations_footer(build_citations(retriever.retrieve(args.ask, top_k=5))))
        return

    with open(QUESTIONS_PATH, "r", encoding="utf-8") as f:
        questions = [q["question"] for q in json.load(f)]

    results = [answer_one(q, retriever) for q in questions]

    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    answered = sum(1 for r in results if r["mode"] != "no_answer")
    print(f"\n{'='*70}\nRESULTS ({len(results)} questions)\n{'='*70}")
    for r in results:
        print(f"\nQ: {r['question']}")
        print(f"Mode: {r['mode']}")
        print(f"A: {r['answer']}")
        for c in r["citations"]:
            print(f"  - [{c['label']}] score={c['score']}")

    print(f"\n{'='*70}")
    print(f"Answered from sources: {answered}/{len(results)}")
    print(f"Flagged as not covered: {len(results) - answered}/{len(results)}")
    print(f"Full results written to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
