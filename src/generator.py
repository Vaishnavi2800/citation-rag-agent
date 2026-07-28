"""
generator.py
Turns retrieved chunks into a final answer.

- If an LLM API key is configured (OPENAI_API_KEY or ANTHROPIC_API_KEY),
  uses that model to write a grounded, cited answer.
- Otherwise, falls back to a fully offline extractive synthesizer, so the
  agent always runs end-to-end without requiring any API key.

The decision of whether the question is answerable at all (i.e. whether the
retrieved evidence is strong enough) is made by the caller (app.py), using
retrieval scores alone -- never by the LLM -- so abstain behavior is
consistent and doesn't depend on which (if any) LLM is configured.
"""
import os
import re
from typing import List

from retriever import RetrievedChunk

SYSTEM_PROMPT = """You are a QA assistant.

Use ONLY the retrieved passages below to answer the question.

Rules:
1. Every factual statement must be supported by the retrieved passages.
2. If the passages do not contain the answer, say so plainly.
3. Never invent facts that are not in the passages.
4. Be concise (2-4 sentences).
"""


def _build_context(passages: List[RetrievedChunk]) -> str:
    blocks = []
    for p in passages:
        blocks.append(f"[{p.chunk.chunk_id}] {p.chunk.text}")
    return "\n\n".join(blocks)


def _try_openai(question: str, passages: List[RetrievedChunk]):
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        return None
    try:
        from openai import OpenAI

        client = OpenAI(api_key=api_key)
        context = _build_context(passages)
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": f"Retrieved Context:\n{context}\n\nQuestion:\n{question}",
                },
            ],
            max_tokens=400,
            temperature=0.2,
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        print(f"  [generator] OpenAI call failed, falling back ({type(e).__name__}: {e})")
        return None


def _try_anthropic(question: str, passages: List[RetrievedChunk]):
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        return None
    try:
        import anthropic

        client = anthropic.Anthropic(api_key=api_key)
        context = _build_context(passages)
        response = client.messages.create(
            model="claude-sonnet-4-6",
            max_tokens=400,
            system=SYSTEM_PROMPT,
            messages=[
                {
                    "role": "user",
                    "content": f"Retrieved Context:\n{context}\n\nQuestion:\n{question}",
                }
            ],
        )
        parts = [b.text for b in response.content if getattr(b, "type", None) == "text"]
        return "\n".join(parts).strip() or None
    except Exception as e:
        print(f"  [generator] Anthropic call failed, falling back ({type(e).__name__}: {e})")
        return None


def _extractive_fallback(question: str, passages: List[RetrievedChunk]) -> str:
    """
    Fully offline synthesis: picks the most query-relevant sentence from
    each retrieved passage (by keyword overlap) and stitches them together.
    Deliberately simple and transparent rather than fluent.
    """
    query_terms = set(re.findall(r"[a-zA-Z]+", question.lower()))
    picked = []

    for p in passages:
        sentences = re.split(r"(?<=[.!?])\s+", p.chunk.text)
        best, best_overlap = None, -1
        for s in sentences:
            s_terms = set(re.findall(r"[a-zA-Z]+", s.lower()))
            overlap = len(query_terms & s_terms)
            if overlap > best_overlap and len(s.strip()) > 10:
                best_overlap = overlap
                best = s.strip()
        if best:
            picked.append(best)

    if not picked:
        return "No sentence-level match was found in the retrieved passages."
    return " ".join(picked)


def generate_answer(question: str, passages: List[RetrievedChunk]) -> (str, str):
    """Returns (answer_text, mode) where mode is 'openai', 'anthropic', or 'extractive'."""
    llm_answer = _try_openai(question, passages)
    if llm_answer:
        return llm_answer, "openai"

    llm_answer = _try_anthropic(question, passages)
    if llm_answer:
        return llm_answer, "anthropic"

    return _extractive_fallback(question, passages), "extractive"
