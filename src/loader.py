"""
loader.py
Loads source documents from a folder. Supports PDF, TXT, and DOCX.
Returns a flat list of page-level records, each carrying the metadata
needed later for citation (document name + page number).
"""
import os
from dataclasses import dataclass
from typing import List

from pypdf import PdfReader


@dataclass
class PageRecord:
    doc_name: str   # e.g. "policy.pdf"
    page: int       # 1-indexed page number ("-" for docs without pages, e.g. txt)
    text: str


def _load_pdf(path: str, doc_name: str) -> List[PageRecord]:
    reader = PdfReader(path)
    records = []
    for i, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            records.append(PageRecord(doc_name=doc_name, page=i, text=text))
    return records


def _load_txt(path: str, doc_name: str) -> List[PageRecord]:
    with open(path, "r", encoding="utf-8") as f:
        text = f.read().strip()
    # Plain text files have no page concept; page=1 for the whole file.
    return [PageRecord(doc_name=doc_name, page=1, text=text)] if text else []


def _load_docx(path: str, doc_name: str) -> List[PageRecord]:
    import docx  # python-docx, imported lazily since it's an optional format

    document = docx.Document(path)
    text = "\n".join(p.text for p in document.paragraphs if p.text.strip())
    return [PageRecord(doc_name=doc_name, page=1, text=text)] if text else []


LOADERS = {
    ".pdf": _load_pdf,
    ".txt": _load_txt,
    ".md": _load_txt,
    ".docx": _load_docx,
}


def load_documents(docs_dir: str) -> List[PageRecord]:
    """Loads every supported file in docs_dir into a flat list of PageRecords."""
    if not os.path.isdir(docs_dir):
        raise FileNotFoundError(f"Source documents directory not found: {docs_dir}")

    records: List[PageRecord] = []
    filenames = sorted(os.listdir(docs_dir))
    supported = [f for f in filenames if os.path.splitext(f)[1].lower() in LOADERS]

    if not supported:
        raise FileNotFoundError(
            f"No supported source documents (.pdf, .txt, .md, .docx) found in {docs_dir}"
        )

    for fname in supported:
        ext = os.path.splitext(fname)[1].lower()
        path = os.path.join(docs_dir, fname)
        records.extend(LOADERS[ext](path, fname))

    return records


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    docs_path = os.path.join(here, "..", "data")
    recs = load_documents(docs_path)
    print(f"Loaded {len(recs)} page records from {docs_path}")
    for r in recs:
        print(f"  {r.doc_name} (page {r.page}): {r.text[:60]!r}...")
