# Local legal source documents

This public repository does not include official legal documents or generated Chroma databases.

To run the Highly Skilled Migrant Programme assistant, obtain authorized copies of the official source documents and place them in `data/highly_skilled_migrant/` using the filenames referenced by `.env.example` (or update `LEGAL_SOURCE_PATHS` to match your filenames).

Then create a new local index with:

```powershell
.\.venv\Scripts\python.exe scripts\reindex_legal.py --source-dir data/highly_skilled_migrant --index-dir chroma_db_2026_highly_skilled_rerank --version 2026-highly-skilled
```

Do not commit source documents, generated indexes, API keys, user chats, or production logs to a public repository.
