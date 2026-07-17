"""
Extracts text from a PDF and splits it into overlapping chunks.
"""

from pathlib import Path
from pypdf import PdfReader

from config import CHUNK_SIZE, CHUNK_OVERLAP


def extract_text_from_pdf(pdf_path: str) -> list[dict]:
    """
    Returns a list of {"page": int, "text": str} for every page with text.
    """
    pdf_path = Path(pdf_path)
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found at: {pdf_path}")

    reader = PdfReader(str(pdf_path))
    pages = []
    for i, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        text = text.strip()
        if text:
            pages.append({"page": i + 1, "text": text})
    return pages


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """
    Simple character-based sliding window chunker.
    Good enough for a basic RAG system; swap for a token-aware
    or sentence-aware splitter later if quality demands it.
    """
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    chunks = []
    start = 0
    text_len = len(text)

    while start < text_len:
        end = start + chunk_size
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start += chunk_size - overlap

    return chunks


def load_and_chunk_pdf(pdf_path: str) -> list[dict]:
    """
    Full pipeline: extract per-page text, then chunk each page.
    Returns a list of dicts: {"text": str, "page": int, "chunk_id": int}
    """
    pages = extract_text_from_pdf(pdf_path)

    all_chunks = []
    chunk_id = 0
    for page in pages:
        page_chunks = chunk_text(page["text"])
        for c in page_chunks:
            all_chunks.append({
                "chunk_id": chunk_id,
                "page": page["page"],
                "text": c,
            })
            chunk_id += 1

    return all_chunks
