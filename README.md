# Basic PDF RAG System

Answer questions about a PDF using retrieval-augmented generation:
local embeddings + FAISS for retrieval, Gemini (Google AI Studio) for generation.

## File structure

```
rag_system/
├── data/                   # put your PDF here (optional convenience location)
├── storage/                # generated: faiss.index, chunks.pkl, metadata.json
├── src/
│   ├── config.py           # all tunable settings (chunk size, model names, paths)
│   ├── pdf_loader.py       # PDF text extraction + chunking
│   ├── vector_store.py     # embedding, FAISS indexing, similarity search
│   └── rag_pipeline.py     # retrieval -> prompt construction -> Gemini call
├── static/
│   ├── index.html          # frontend page
│   ├── css/style.css       # "Reading Room" styling
│   └── js/app.js           # upload, chat, margin-note rendering
├── ingest.py                # CLI: build the index from a PDF
├── query.py                  # CLI: ask questions against the index
├── server.py                  # FastAPI app (upload/query endpoints + serves the UI)
├── requirements.txt
├── .env.example
└── README.md
```

## Setup

```bash
cd rag_system
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt

cp .env.example .env
# then edit .env and set GEMINI_API_KEY=...
# get a free key at https://aistudio.google.com/app/apikey
```

**Important:** the file must be named exactly `.env` (not `.env.example` and not
`.env.txt` — Windows sometimes hides the real extension in Explorer). It must
sit directly inside `rag_system/`, and the line inside should look like:
```
GEMINI_API_KEY=AIzaSy...your-actual-key
```
no quotes, no spaces around the `=`.

## Usage

### 1. Ingest a PDF (run once per document, or whenever the PDF changes)

```bash
python ingest.py /path/to/your.pdf
```

This extracts text page-by-page, splits it into ~800-character overlapping
chunks, embeds each chunk with `all-MiniLM-L6-v2` (local, no API cost), and
stores everything in `storage/`.

### 2. Ask questions

```bash
python query.py "What does the document say about X?"
```

or run interactively:

```bash
python query.py
```

### 3. Or use the web UI instead of the CLI

```bash
uvicorn server:app --reload
```

Then open **http://127.0.0.1:8000** in a browser. The page ("Reading Room")
lets you:
- open/upload a PDF directly (no need to run `ingest.py` separately) — it's indexed on the spot
- ask questions in a chat pane
- see the exact source passages an answer is drawn from, pinned as bookmark-style notes in the right margin — click one to expand it

`ingest.py` and this UI share the same `storage/` index, so you can ingest
via CLI and query via browser, or do it all through the UI.

## How it works

1. **Chunking** — `pdf_loader.py` extracts text per page and slides a
   character window (800 chars, 150 overlap) across it.
2. **Embedding + indexing** — `vector_store.py` embeds every chunk with a
   local sentence-transformer and stores vectors in a FAISS `IndexFlatIP`
   (cosine similarity via normalized inner product).
3. **Retrieval** — at query time, the question is embedded the same way and
   the top-`k` (default 5) most similar chunks are pulled back.
4. **Generation** — `rag_pipeline.py` stuffs the retrieved chunks into a
   system-prompted Gemini call (`google-genai` SDK, Google AI Studio) that's
   instructed to answer only from context and cite page numbers.

## Swapping in your PDF later

Nothing is hardcoded to a specific file — just run `ingest.py` with
whichever PDF path you choose at that time. Re-running `ingest.py` on a new
PDF overwrites the previous index in `storage/`.

## Things you'll likely want to tune (all in `src/config.py`)

- `CHUNK_SIZE` / `CHUNK_OVERLAP` — larger chunks give more context per
  retrieval but dilute relevance; tune based on document density.
- `TOP_K` — how many chunks get passed to Claude per question.
- `EMBEDDING_MODEL_NAME` — swap for a larger model (e.g.
  `all-mpnet-base-v2`) if retrieval quality is weak, at the cost of speed.
- `GENERATION_MODEL` — change the Gemini model used for answering
  (e.g. `gemini-2.5-flash` for speed/free-tier, `gemini-2.5-pro` for quality).

## Known limitations (basic version)

- Character-based chunking can split mid-sentence; a sentence-aware
  splitter would improve retrieval precision.
- Scanned/image PDFs won't extract text — would need an OCR step
  (e.g. `pytesseract`) added to `pdf_loader.py`.
- No re-ranking step; retrieval is pure vector similarity.
- Single-PDF index — ingesting a new PDF replaces the old index rather
  than appending.