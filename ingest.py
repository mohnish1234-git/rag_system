"""
Ingest a PDF into the RAG system's vector store.

Usage:
    python ingest.py path/to/document.pdf
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from pdf_loader import load_and_chunk_pdf
from vector_store import build_index


def main():
    if len(sys.argv) != 2:
        print("Usage: python ingest.py <path_to_pdf>")
        sys.exit(1)

    pdf_path = sys.argv[1]
    print(f"Loading and chunking: {pdf_path}")
    chunks = load_and_chunk_pdf(pdf_path)

    if not chunks:
        print("No extractable text found in this PDF. It may be scanned/image-based "
              "and would need OCR first.")
        sys.exit(1)

    print(f"Extracted {len(chunks)} chunks. Building vector index...")
    build_index(chunks, source_pdf=pdf_path)
    print("Done. You can now run: python query.py \"your question\"")


if __name__ == "__main__":
    main()
