# Approach, Reasoning, and Tradeoffs

## Retrieval: sentence-transformers + FAISS

Chosen per the spec: `all-MiniLM-L6-v2` embeddings, indexed with
`faiss.IndexFlatIP` (inner product over L2-normalized vectors = cosine
similarity). This is semantic, not just keyword, retrieval — so a question
like "Can employees work from home?" matches a passage saying "Employees
may work from home up to twice per week" even without exact word overlap
beyond "work" and "home".

**Why FlatIP and not an approximate index (IVF/HNSW):** the sample document
set is tiny (a handful of chunks). Exact search is fast enough and simpler
to reason about. For a much larger corpus, I'd switch to `IndexIVFFlat` or
FAISS's HNSW index for sub-linear search time — the rest of the pipeline
(`retriever.py`'s public interface) wouldn't need to change.

## Chunking

Chunks are built per-page, grouping sentences up to ~600 characters with a
1-sentence overlap between consecutive chunks (so a fact split across a
chunk boundary isn't lost). Page number is preserved in chunk metadata so
citations can say "[policy.pdf, Page 1]" rather than just the file name.

**Tradeoff:** for the sample docs (short pages), most pages end up as a
single chunk. For longer real-world documents, this chunker would produce
multiple chunks per page, which is exactly the intended behavior — the
current small chunk count is just a property of the short sample text, not
a limitation of the chunker itself.

## Generation: LLM-optional by design

Retrieval and the "answerable vs. abstain" decision are always handled by
the deterministic FAISS layer, using the top chunk's similarity score —
never by the LLM. Only the final sentence-writing step differs:

- **With `OPENAI_API_KEY` or `ANTHROPIC_API_KEY` set:** the LLM writes a
  fluent 2-4 sentence answer, instructed via system prompt to use only the
  retrieved passages and never invent facts.
- **Without a key (default):** an offline extractive fallback picks the
  best-matching sentence from each retrieved chunk (by keyword overlap with
  the question) and concatenates them.

**Why:** an LLM call is one more thing that can fail between a reviewer
cloning the repo and seeing output (missing key, rate limit, network). By
making the LLM step optional with automatic fallback, the agent's core
promise — retrieve, cite, and honestly abstain — never depends on external
API infrastructure. This mirrors the design of my earlier TF-IDF prototype
of this same challenge, adapted here to the FAISS/embeddings spec.

**Tradeoff:** the extractive fallback is noticeably less fluent — closer to
"correctly cited relevant sentences" than a polished paragraph. I judged
grounding and citation correctness as more important to get right than
prose quality, since that's what the deliverables explicitly require.

## Abstain threshold

`NO_ANSWER_THRESHOLD` in `src/utils.py` (currently `0.35`) is the minimum
cosine similarity the top retrieved chunk must have before the agent will
attempt an answer at all; below it, the agent reports the documents don't
cover the question.

**Important caveat:** semantic embedding similarity scores behave
differently from lexical (TF-IDF) scores — they tend to run higher overall,
including for topically-related-but-not-actually-relevant passages, because
the model captures broad semantic similarity rather than exact term
overlap. I was not able to fully calibrate this threshold against the real
`all-MiniLM-L6-v2` model in my development sandbox (no Hugging Face network
access there), so **please sanity-check this threshold on your machine**:
run a question you know is out-of-scope (e.g. "What is the maternity leave
policy?", which the sample docs deliberately don't cover) and confirm it's
flagged as `no_answer`. If it isn't, raise `NO_ANSWER_THRESHOLD` slightly
(e.g. to `0.4`–`0.45`) and re-test.

## What I'd do with more time

- Add hybrid retrieval (BM25 + vector search, reciprocal rank fusion) so
  exact keyword matches (e.g. specific policy numbers) aren't only found
  through semantic similarity.
- Build a small labeled eval set (question, expected doc/page, expected
  answerable/not) and a script reporting retrieval precision@k and abstain
  accuracy, instead of manual spot-checking.
- Stream the LLM response token-by-token in the Streamlit UI.
- Highlight the cited sentence directly inside an inline source preview
  (currently the UI shows the whole retrieved chunk, not a highlighted
  sub-span).
- Cache embeddings per-document (skip re-embedding unchanged files on
  rebuild) rather than re-embedding everything from scratch.

## Honesty about current limitations

- The abstain threshold is hand-set, not statistically calibrated against
  the real embedding model (see caveat above) — please verify on your
  machine before treating it as final.
- No hybrid/BM25 retrieval yet — purely semantic (embeddings only).
- Extractive fallback mode produces correctly-cited but non-fluent answers.
- No highlighting of the exact cited span within the source document
  viewer — the UI shows the full retrieved chunk instead.
- No automated test suite yet; validation so far is via manual runs.
- `sentence-transformers` + `faiss-cpu` are heavier dependencies than a
  pure-TF-IDF approach — first run requires downloading the embedding model
  (~90 MB) from Hugging Face.
