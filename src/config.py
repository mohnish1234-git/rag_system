"""
Central configuration for the RAG system.
Change values here rather than hunting through other files.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

# ---- Paths ----
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
STORAGE_DIR = BASE_DIR / "storage"

# Load .env from the project root explicitly, regardless of the current
# working directory the script is launched from. override=True ensures the
# .env value wins even if an empty/stale system environment variable of the
# same name already exists (common on Windows after an earlier setx or a
# leftover shell session).
load_dotenv(BASE_DIR / ".env", override=True)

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
GENERATION_MODEL = "gemini-flash-latest"   # auto-updating alias to Google's current GA flash model
                                             # (currently Gemini 3.5 Flash); pin to "gemini-3.5-flash"
                                             # instead if you want a fixed version that won't shift under you
FALLBACK_MODEL = "gemini-flash-lite-latest"  # lighter-weight model, tried if the primary is overloaded (503)
MAX_TOKENS = 1024

# Ensure storage dir exists
STORAGE_DIR.mkdir(parents=True, exist_ok=True)
DATA_DIR.mkdir(parents=True, exist_ok=True)