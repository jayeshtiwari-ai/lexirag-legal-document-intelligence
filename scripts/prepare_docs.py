# Extracts text from raw PDF and TXT files and saves cleaned plain text into data/docs/.
# Keeping document cleaning in one repeatable script ensures all retrievers share identical inputs.

import re
from pypdf import PdfReader

from src.config import DOCS_FOLDER, RAW_FOLDER


def clean_text(raw_text):
    """Clean extracted text while keeping blank lines as paragraph breaks."""
    # Normalize Windows/Mac line endings so regex rules behave identically everywhere.
    text = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    # Join words split by a trailing hyphen across a line break (e.g. "infor-\nmation").
    text = re.sub(r"(\w)-\n[ \t]*(\w)", r"\1\2", text)
    # Split on blank lines first so paragraph breaks survive flattening single newlines.
    paragraphs = re.split(r"\n[ \t]*\n", text)
    cleaned_paragraphs = []
    for para in paragraphs:
        single_line = re.sub(r"[ \t]+", " ", para.replace("\n", " ")).strip()
        if single_line:
            cleaned_paragraphs.append(single_line)
    return "\n\n".join(cleaned_paragraphs).strip()


def extract_pdf(pdf_path):
    """Extract text from every page of a PDF and return (joined_text, page_count)."""
    reader = PdfReader(pdf_path)
    pages = []
    for page in reader.pages:
        page_text = page.extract_text() or ""
        pages.append(page_text)
    if not pages:
        raise ValueError(f"PDF has no pages: {pdf_path.name}")
    return "\n\n".join(pages), len(pages)


def prepare_all():
    """Read all raw PDF and TXT files, clean them, and write UTF-8 .txt files to DOCS_FOLDER."""
    if not RAW_FOLDER.exists():
        raise FileNotFoundError(f"Raw folder not found: {RAW_FOLDER}")

    raw_files = sorted(
        path for path in RAW_FOLDER.iterdir()
        if path.is_file() and path.suffix.lower() in {".pdf", ".txt"}
    )
    if not raw_files:
        print(f"No .pdf or .txt files found in {RAW_FOLDER}. Please add files and run again.")
        return

    DOCS_FOLDER.mkdir(parents=True, exist_ok=True)
    for file_path in raw_files:
        if file_path.suffix.lower() == ".pdf":
            raw_text, page_count = extract_pdf(file_path)
        else:
            raw_text = file_path.read_text(encoding="utf-8")
            page_count = None

        cleaned = clean_text(raw_text)
        if not cleaned:
            raise ValueError(f"No readable text extracted from {file_path.name}")

        out_path = DOCS_FOLDER / f"{file_path.stem}.txt"
        out_path.write_text(cleaned, encoding="utf-8")
        if page_count is not None:
            print(f"{out_path.name}: {page_count} pages, {len(cleaned)} chars")
        else:
            print(f"{out_path.name}: {len(cleaned)} chars")


if __name__ == "__main__":
    prepare_all()
