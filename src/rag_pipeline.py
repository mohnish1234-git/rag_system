"""
Retrieval-augmented generation: retrieve relevant chunks for a query,
build a grounded prompt, and call Gemini (via Google AI Studio) for the final answer.
"""

from google import genai
from google.genai import types

from config import GEMINI_API_KEY, GENERATION_MODEL, MAX_TOKENS, TOP_K
from vector_store import search

SYSTEM_PROMPT = """You are a helpful assistant that answers questions strictly based on \
the provided document excerpts. Rules:
1. Only use information from the given context to answer.
2. If the context doesn't contain the answer, say so clearly — do not guess or use outside knowledge.
3. Cite the page number(s) your answer is drawn from, e.g. (p. 4).
4. Be concise and direct.
"""

_client = None  # lazy singleton so we don't reconnect on every call


def get_client() -> genai.Client:
    global _client
    if _client is None:
        if not GEMINI_API_KEY:
            raise EnvironmentError(
                "GEMINI_API_KEY not set. Copy .env.example to .env and add your "
                "Google AI Studio API key (get one free at https://aistudio.google.com/app/apikey)."
            )
        _client = genai.Client(api_key=GEMINI_API_KEY)
    return _client


def build_context(chunks: list[dict]) -> str:
    parts = []
    for c in chunks:
        parts.append(f"[Page {c['page']}]\n{c['text']}")
    return "\n\n---\n\n".join(parts)


def answer_question(query: str, top_k: int = TOP_K) -> dict:
    """
    Full RAG call: retrieve -> prompt -> generate.
    Returns {"answer": str, "sources": list[dict]}
    """
    retrieved = search(query, top_k=top_k)

    if not retrieved:
        return {
            "answer": "No relevant content found in the indexed document.",
            "sources": [],
        }

    context = build_context(retrieved)

    user_message = f"""Context from document:

{context}

Question: {query}

Answer using only the context above."""

    client = get_client()
    response = client.models.generate_content(
        model=GENERATION_MODEL,
        contents=user_message,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            max_output_tokens=MAX_TOKENS,
            temperature=0.2,  # low temperature: favor grounded, consistent answers
        ),
    )

    return {
        "answer": response.text,
        "sources": retrieved,
    }
