"""
Retrieval-augmented generation: retrieve relevant chunks for a query,
build a grounded prompt, and call Gemini (via Google AI Studio) for the final answer.
"""

from google import genai
from google.genai import types
from google.genai import errors as genai_errors

import time

from config import GEMINI_API_KEY, GENERATION_MODEL, FALLBACK_MODEL, MAX_TOKENS, TOP_K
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


def _call_model(client: genai.Client, model: str, user_message: str):
    return client.models.generate_content(
        model=model,
        contents=user_message,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            max_output_tokens=MAX_TOKENS,
            temperature=0.2,  # low temperature: favor grounded, consistent answers
        ),
    )


def _generate_with_retry(client: genai.Client, user_message: str):
    """
    Tries the primary model up to 3 times with exponential backoff on 503
    (server overloaded). If it's still failing, falls back once to a lighter
    model that's usually less contested. Only raises once every option is exhausted.
    """
    delays = [2, 5, 10]  # seconds between retries

    last_error = None
    for attempt, delay in enumerate([0] + delays):
        if delay:
            time.sleep(delay)
        try:
            return _call_model(client, GENERATION_MODEL, user_message)
        except genai_errors.ServerError as e:
            last_error = e
            continue
        except genai_errors.ClientError as e:
            raise RuntimeError(f"Gemini API rejected the request: {e}") from e

    # Primary model exhausted its retries — try the fallback once.
    try:
        return _call_model(client, FALLBACK_MODEL, user_message)
    except genai_errors.ServerError as e:
        raise RuntimeError(
            f"Both {GENERATION_MODEL} and the {FALLBACK_MODEL} fallback are "
            "currently overloaded (503) on Google's side. This usually clears "
            "within a few minutes — please try again shortly."
        ) from e
    except genai_errors.ClientError as e:
        raise RuntimeError(f"Gemini API rejected the request: {e}") from e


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
    response = _generate_with_retry(client, user_message)

    return {
        "answer": response.text,
        "sources": retrieved,
    }