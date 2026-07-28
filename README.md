# Citation RAG Agent

A retrieval-augmented Q&A agent: ask a question, it retrieves the relevant
passages from your source documents, answers using only those passages, and
cites the originating document (and page number where available). If the
answer isn't in the documents, it says so instead of guessing.

Built for the Rooman Technologies 24-Hour AI Agent Challenge.

## Retrieval Note (Deliverable 4)

The agent indexes all supplied documents using sentence-transformer
embeddings (`all-MiniLM-L6-v2`) and stores them in a FAISS vector index. For
each user query, the top-k most semantically similar chunks are retrieved
and passed to the language model. The model is explicitly instructed to
answer only from the retrieved context and to cite the originating document
(and page number where available). If the retrieved passages do not contain
sufficient evidence — measured by a minimum similarity-score threshold on
the top match — the agent responds that the answer is unavailable in the
provided sources rather than generating unsupported information. If no LLM
API key is configured, the agent automatically falls back to a fully
offline extractive synthesizer (see `NOTES.md` for why, and the tradeoffs
of each mode).

## Project Structure

```
citation-rag-agent/
├── app.py                 <- Streamlit UI (main entrypoint)
├── run_questions.py        <- CLI: batch-run sample_questions.json -> outputs/answers.json
├── requirements.txt
├── README.md
├── NOTES.md                <- design tradeoffs & honest limitations (read this!)
├── sample_questions.json    <- the question set (Deliverable 1)
├── data/                    <- source documents (Deliverable 2)
│   ├── rooman.pdf            (IT Security + Expense policy, 2 pages)
│   ├── policy.pdf             (Leave + Remote Work policy, 2 pages)
│   └── handbook.txt           (dress code, office hours, reimbursement approvals)
├── src/
│   ├── loader.py             <- loads PDF / TXT / DOCX into page records
│   ├── chunker.py             <- splits pages into overlapping chunks
│   ├── embeddings.py          <- sentence-transformers wrapper
│   ├── retriever.py            <- FAISS index build/save/load/search
│   ├── generator.py            <- LLM answer synthesis (OpenAI/Anthropic) + offline fallback
│   ├── citation.py              <- formats "[doc, Page N]" citations
│   └── utils.py                  <- shared paths, abstain threshold, index helper
├── vectorstore/              <- FAISS index + chunk metadata (built on first run)
└── outputs/
    └── answers.json           <- generated cited answers (Deliverable 3, from run_questions.py)
```

## Setup

```bash
cd citation-rag-agent
python -m venv venv
venv\Scripts\activate            # Windows
# source venv/bin/activate       # macOS/Linux
pip install -r requirements.txt
```

The first time you run the agent, `sentence-transformers` downloads the
`all-MiniLM-L6-v2` embedding model (~90 MB) from Hugging Face. This needs an
internet connection once; after that it's cached locally and works offline.

No LLM API key is required to run the agent — see "LLM mode" below.

## Usage

### Option A — Streamlit UI (recommended, has the bonus features)

```bash
streamlit run app.py
```

This opens a browser UI where you can:
- See which documents are currently indexed
- Upload additional PDF/TXT/DOCX files and rebuild the index
- Ask questions in a chat interface
- Expand "Retrieved passages" to see the exact chunks, their similarity
  scores, and which document/page each came from, before the final answer
- See a running chat history

### Option B — CLI batch run (for the Deliverable 3 output file)

```bash
python run_questions.py
```

Runs every question in `sample_questions.json` through the pipeline and
writes cited answers to `outputs/answers.json`. Ask a single question
instead:

```bash
python run_questions.py --ask "Who approves reimbursements?"
```

Rebuild the index (e.g. after adding documents to `data/`) with:
```bash
python run_questions.py --rebuild
```

## LLM mode (optional)

By default the agent runs in **fully offline extractive mode** — no API key
needed. To get more fluent, LLM-written answers instead, set one of:

```bash
# Windows PowerShell
$env:OPENAI_API_KEY="sk-..."
# or
$env:ANTHROPIC_API_KEY="sk-ant-..."
```

The agent auto-detects whichever key is present (OpenAI first, then
Anthropic) and uses it to write the final answer. Retrieval and the
abstain decision are unaffected by which mode is active — only the fluency
of the final sentence changes.

## Bonus features implemented

- ✅ Upload multiple documents (PDF/TXT/DOCX) via the Streamlit sidebar
- ✅ Show retrieved chunks before the final answer (expandable panel)
- ✅ Display similarity scores per retrieved chunk
- ✅ Support Markdown, TXT, PDF, and DOCX source formats
- ✅ Chat history within a session
- ✅ Source preview panel (chunk text + doc/page shown inline)

Not implemented (see `NOTES.md` for why and what I'd do with more time):
hybrid BM25 + vector retrieval, streaming responses, highlighting cited
text directly inside the source document viewer.

## Known limitations

See `NOTES.md` for the full list — most notably: the abstain similarity
threshold (`NO_ANSWER_THRESHOLD` in `src/utils.py`) was set based on manual
testing and may need a small adjustment depending on your documents; and the
offline extractive fallback is correctly-cited but less fluent than the
LLM-generated mode.
