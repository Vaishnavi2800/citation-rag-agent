"""
app.py
Streamlit UI for the citation RAG agent.

Run with:
    streamlit run app.py

Workflow: load documents -> chunk -> embed -> FAISS index -> similarity
search -> (optional LLM) generate answer -> attach citations.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

import streamlit as st

from loader import load_documents
from chunker import chunk_pages
from retriever import FaissRetriever
from citation import build_citations, citations_footer
from generator import generate_answer
from utils import DATA_DIR, VECTORSTORE_DIR, NO_ANSWER_THRESHOLD, get_or_build_retriever

st.set_page_config(page_title="Citation RAG Agent", page_icon="📄", layout="wide")

st.title("📄 Citation RAG Agent")
st.caption(
    "Ask a question. The agent retrieves relevant passages from the source "
    "documents, answers using only those passages, and cites every claim."
)

# --- Sidebar: document management -------------------------------------------------
with st.sidebar:
    st.header("Source Documents")
    st.write("Currently indexed from `data/`:")
    try:
        for f in sorted(os.listdir(DATA_DIR)):
            if os.path.splitext(f)[1].lower() in (".pdf", ".txt", ".md", ".docx"):
                st.write(f"- {f}")
    except FileNotFoundError:
        st.warning("data/ folder not found.")

    st.divider()
    uploaded = st.file_uploader(
        "Upload additional documents (PDF / TXT / DOCX)",
        type=["pdf", "txt", "md", "docx"],
        accept_multiple_files=True,
    )
    if uploaded:
        os.makedirs(DATA_DIR, exist_ok=True)
        for uf in uploaded:
            dest = os.path.join(DATA_DIR, uf.name)
            with open(dest, "wb") as out:
                out.write(uf.getbuffer())
        st.success(f"Saved {len(uploaded)} file(s) to data/. Click 'Rebuild index' below.")

    rebuild = st.button("🔄 Rebuild index from data/")

    st.divider()
    top_k = st.slider("Chunks to retrieve (top-k)", min_value=1, max_value=10, value=5)
    show_chunks = st.checkbox("Show retrieved chunks before the answer", value=True)
    show_scores = st.checkbox("Show similarity scores", value=True)

# --- Build / load the retriever ----------------------------------------------------
@st.cache_resource(show_spinner="Indexing documents (embedding + FAISS)...")
def _load_retriever(_rebuild_flag: bool):
    return get_or_build_retriever(force_rebuild=_rebuild_flag)


if rebuild:
    st.cache_resource.clear()

try:
    retriever = _load_retriever(rebuild)
except FileNotFoundError as e:
    st.error(str(e))
    st.stop()

# --- Chat history -------------------------------------------------------------------
if "history" not in st.session_state:
    st.session_state.history = []  # list of dicts: question, answer, mode, citations

question = st.chat_input("Ask a question about the loaded documents...")

if question:
    retrieved = retriever.retrieve(question, top_k=top_k)
    top_score = retrieved[0].score if retrieved else 0.0

    if top_score < NO_ANSWER_THRESHOLD:
        answer = "The provided documents do not contain information about this question."
        mode = "no_answer"
        citations = []
    else:
        answer, mode = generate_answer(question, retrieved)
        citations = build_citations(retrieved)

    st.session_state.history.append(
        {"question": question, "answer": answer, "mode": mode, "citations": citations, "retrieved": retrieved}
    )

# --- Render chat history (most recent first is confusing; keep chronological) -------
for turn in st.session_state.history:
    with st.chat_message("user"):
        st.write(turn["question"])
    with st.chat_message("assistant"):
        if show_chunks and turn["retrieved"]:
            with st.expander(f"🔍 Retrieved passages (mode: {turn['mode']})", expanded=False):
                for r in turn["retrieved"]:
                    label = f"**{r.chunk.chunk_id}**"
                    if show_scores:
                        label += f"  (score: {r.score:.4f})"
                    st.markdown(label)
                    st.text(r.chunk.text[:400])
                    st.markdown("---")

        st.write(turn["answer"])

        if turn["citations"]:
            st.caption(citations_footer(turn["citations"]))
        elif turn["mode"] == "no_answer":
            st.caption("No supporting source found.")

if not st.session_state.history:
    st.info("👆 Ask a question in the box below to get started.")
