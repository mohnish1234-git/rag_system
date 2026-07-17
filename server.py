"""
FastAPI backend for the PDF RAG system.

Run with:
    uvicorn server:app --reload

Then open http://127.0.0.1:8000 in a browser.
"""

import sys
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel

from pdf_loader import load_and_chunk_pdf
from vector_store import build_index
from rag_pipeline import answer_question
from config import STORAGE_DIR, INDEX_PATH, METADATA_PATH

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"

app = FastAPI(title="PDF Q&A")

# Serve CSS/JS from /static/*
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.on_event("startup")
def check_env():
    from config import GEMINI_API_KEY, BASE_DIR
    env_path = BASE_DIR / ".env"
    if GEMINI_API_KEY:
        masked = f"{GEMINI_API_KEY[:6]}...{GEMINI_API_KEY[-4:]}" if len(GEMINI_API_KEY) > 12 else "***"
        print(f"[startup] GEMINI_API_KEY loaded OK ({masked})")
    else:
        print(f"[startup] WARNING: GEMINI_API_KEY was NOT found.")
        print(f"[startup] Expected a file at: {env_path}")
        print(f"[startup] That file {'exists' if env_path.exists() else 'does NOT exist'} on disk.")
        if env_path.exists():
            print(f"[startup] It exists but the key wasn't read — check its contents "
                  f"(should be exactly: GEMINI_API_KEY=your_key, no quotes, no spaces).")


class QueryRequest(BaseModel):
    question: str


@app.get("/")
def serve_index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/status")
def status():
    """Tells the frontend whether a document is already indexed."""
    if not INDEX_PATH.exists():
        return {"indexed": False}

    meta = {}
    if METADATA_PATH.exists():
        meta = json.loads(METADATA_PATH.read_text())

    return {
        "indexed": True,
        "filename": Path(meta.get("source_pdf", "")).name,
        "num_chunks": meta.get("num_chunks"),
    }


@app.post("/api/ingest")
async def ingest(file: UploadFile = File(...)):
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    save_path = STORAGE_DIR / file.filename
    contents = await file.read()
    save_path.write_bytes(contents)

    try:
        chunks = load_and_chunk_pdf(str(save_path))
        if not chunks:
            raise HTTPException(
                status_code=400,
                detail="No extractable text found — this PDF may be scanned/image-based.",
            )
        build_index(chunks, source_pdf=str(save_path))
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to index PDF: {e}")

    return {
        "indexed": True,
        "filename": file.filename,
        "num_chunks": len(chunks),
    }


@app.post("/api/query")
def query(req: QueryRequest):
    if not INDEX_PATH.exists():
        raise HTTPException(status_code=400, detail="No document indexed yet.")

    if not req.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    try:
        result = answer_question(req.question)
    except EnvironmentError as e:
        raise HTTPException(status_code=500, detail=str(e))
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        # Safety net: never let an unhandled exception fall through as a
        # non-JSON response — the frontend always expects JSON back.
        raise HTTPException(status_code=500, detail=f"Unexpected error: {e}")

    return result


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("server:app", host="127.0.0.1", port=8001, reload=True)