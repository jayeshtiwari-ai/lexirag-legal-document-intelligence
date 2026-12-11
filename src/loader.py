# Loads cleaned plain-text documents from DOCS_FOLDER into memory.
# Keeping document loading separate ensures every retriever works on the same text format.

from src.config import DOCS_FOLDER


def load_documents():
    """Return a sorted list of {'source', 'text'} dicts for all .txt files in DOCS_FOLDER."""
    if not DOCS_FOLDER.exists():
        raise FileNotFoundError(
            f"Docs folder not found: {DOCS_FOLDER}. Run 'python -m scripts.prepare_docs' first."
        )

    txt_files = sorted(DOCS_FOLDER.glob("*.txt"))
    if not txt_files:
        raise FileNotFoundError(
            f"No .txt files found in {DOCS_FOLDER}. Run 'python -m scripts.prepare_docs' first."
        )

    documents = []
    for path in txt_files:
        text = path.read_text(encoding="utf-8")
        if not text.strip():
            raise ValueError(f"Document is empty: {path.name}")
        documents.append({"source": path.name, "text": text})
    return documents
