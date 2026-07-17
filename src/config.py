"""
Central configuration for the RAG system.
Change values here rather than hunting through other files.
"""

import os
from pathlib import Path

# ---- Paths ----
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
STORAGE_DIR = BASE_DIR / "storage"

INDEX_PATH = STORAGE_DIR / "faiss.index"
CHUNKS_PATH = STORAGE_DIR / "chunks.pkl"
METADATA_PATH = STORAGE_DIR / "metadata.json"

# ---- Chunking ----
CHUNK_SIZE = 800        # characters per chunk
CHUNK_OVERLAP = 150     # characters of overlap between consecutive chunks

# ---- Embedding model (local, free, runs on CPU) ----
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"   # 384-dim, fast, good quality for this scale

# ---- Retrieval ----
TOP_K = 5                # number of chunks retrieved per query

# ---- Generation (Google AI Studio / Gemini) ----
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GENERATION_MODEL = "gemini-2.5-flash"   # fast + free-tier friendly; use "gemini-2.5-pro" for higher quality
MAX_TOKENS = 1024

# Ensure storage dir exists
STORAGE_DIR.mkdir(parents=True, exist_ok=True)
DATA_DIR.mkdir(parents=True, exist_ok=True)
