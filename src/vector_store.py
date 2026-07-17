"""
FAISS-backed vector store: embeds chunks, indexes them, persists to disk,
and supports similarity search at query time.
"""

import pickle
import json
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

from config import (
    EMBEDDING_MODEL_NAME,
    INDEX_PATH,
    CHUNKS_PATH,
    METADATA_PATH,
)

_model = None  # lazy-loaded singleton so we don't reload the model repeatedly


def get_embedding_model() -> SentenceTransformer:
    global _model
    if _model is None:
        _model = SentenceTransformer(EMBEDDING_MODEL_NAME)
    return _model


def embed_texts(texts: list[str]) -> np.ndarray:
    model = get_embedding_model()
    embeddings = model.encode(texts, show_progress_bar=True, convert_to_numpy=True)
    # Normalize so inner product == cosine similarity
    faiss.normalize_L2(embeddings)
    return embeddings.astype("float32")


def build_index(chunks: list[dict], source_pdf: str) -> None:
    """
    Embeds all chunks, builds a FAISS index, and saves index + chunks + metadata to disk.
    """
    texts = [c["text"] for c in chunks]
    embeddings = embed_texts(texts)

    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)  # inner product on normalized vectors = cosine similarity
    index.add(embeddings)

    faiss.write_index(index, str(INDEX_PATH))

    with open(CHUNKS_PATH, "wb") as f:
        pickle.dump(chunks, f)

    metadata = {
        "source_pdf": str(source_pdf),
        "num_chunks": len(chunks),
        "embedding_model": EMBEDDING_MODEL_NAME,
        "embedding_dim": dim,
    }
    with open(METADATA_PATH, "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"Indexed {len(chunks)} chunks from {source_pdf} into {INDEX_PATH}")


def load_index():
    if not INDEX_PATH.exists() or not CHUNKS_PATH.exists():
        raise FileNotFoundError(
            "No index found. Run `python ingest.py <path_to_pdf>` first."
        )

    index = faiss.read_index(str(INDEX_PATH))
    with open(CHUNKS_PATH, "rb") as f:
        chunks = pickle.load(f)

    return index, chunks


def search(query: str, top_k: int) -> list[dict]:
    """
    Returns top_k chunks most relevant to the query, each with a similarity score.
    """
    index, chunks = load_index()
    query_embedding = embed_texts([query])

    scores, indices = index.search(query_embedding, top_k)

    results = []
    for score, idx in zip(scores[0], indices[0]):
        if idx == -1:
            continue
        chunk = chunks[idx]
        results.append({
            "text": chunk["text"],
            "page": chunk["page"],
            "chunk_id": chunk["chunk_id"],
            "score": float(score),
        })
    return results
