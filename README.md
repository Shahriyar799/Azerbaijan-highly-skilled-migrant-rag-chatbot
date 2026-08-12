# Azerbaijan Highly Skilled Migrant Programme Assistant

Grounded multilingual Azerbaijan migration assistant using FastAPI, BM25/Chroma retrieval, and official DOCX/PDF sources. The current default corpus is the Highly Skilled Migrant Programme; legal answers must be supported by the configured documents.

## Portfolio highlights

- Azerbaijani, English, Russian, and Turkish language routing
- Hybrid retrieval: BM25 + vector search + reciprocal-rank fusion + optional reranking
- Semantic legal section chunking with parent-context reconstruction
- OpenAI-primary / Gemini-fallback generation, source grounding, input protection, and regression tests
- FastAPI backend, Gradio demo UI, Docker deployment files, and GitHub Actions quality checks

## Documents and indexes

Official programme documents and generated Chroma indexes are intentionally excluded from this public repository. Put authorized source PDFs/DOCX files in `data/highly_skilled_migrant/`, then build a new local index with the command below. See [data/README.md](data/README.md) for the required filenames.

## Development

PowerShell:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest discover -v
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 5050
.\.venv\Scripts\python.exe gradio\app.py
```

Copy `.env.example` to `.env`; do not commit `.env`. Build a new index (does not modify `chroma_db`):

```powershell
.\.venv\Scripts\python.exe scripts\reindex_legal.py --source-dir data/highly_skilled_migrant --index-dir chroma_db_2026_highly_skilled_rerank --version 2026-highly-skilled
$env:CHROMA_PERSIST_DIRECTORY='chroma_db_2026_highly_skilled_rerank'
```

The runtime uses the three programme-guidance PDFs in `data/highly_skilled_migrant` automatically when no source override is set. The Migration Code excerpt is excluded by default; set `LEGAL_INCLUDE_MIGRATION_CODE=true` or explicitly add it to `LEGAL_SOURCE_PATHS` only when Code-level questions are in scope. The PDF loader preserves page provenance and does not OCR image-only PDFs; OCR those files before indexing.

Rollback: set `CHROMA_PERSIST_DIRECTORY=./chroma_db` and restart. See `docs/` for operations and limitations.
