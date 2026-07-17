"""
Ask questions against the currently ingested PDF.

Usage:
    python query.py "What is the main conclusion of the document?"

    Or run with no arguments for an interactive loop:
    python query.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from dotenv import load_dotenv
load_dotenv()

from rag_pipeline import answer_question


def print_result(result: dict) -> None:
    print("\nAnswer:")
    print(result["answer"])
    if result["sources"]:
        print("\nSources:")
        for s in result["sources"]:
            print(f"  - Page {s['page']} (score: {s['score']:.3f}) chunk#{s['chunk_id']}")
    print()


def main():
    if len(sys.argv) > 1:
        query = " ".join(sys.argv[1:])
        result = answer_question(query)
        print_result(result)
        return

    print("RAG Q&A — type 'exit' to quit.\n")
    while True:
        query = input("Ask a question: ").strip()
        if query.lower() in ("exit", "quit"):
            break
        if not query:
            continue
        result = answer_question(query)
        print_result(result)


if __name__ == "__main__":
    main()
