# Operations runbook

- Server will not start: run the compile/test commands, then verify provider configuration and the selected Chroma directory.
- Model download failure: pre-warm the Hugging Face cache on the host; do not add a second worker to work around it.
- Chroma/BM25 unavailable: confirm the index path contains parents and children, then rerun versioned reindexing.
- Gemini 429: the circuit breaker skips Gemini for its configured cooldown and tries OpenAI; if both fail, return localized service-unavailable.
- Bad answer or false security rejection: preserve request ID and redacted preview, add a golden case, have a legal reviewer label evidence, and fix the narrow rule/retrieval path.
- Index rollback: set `CHROMA_PERSIST_DIRECTORY=./chroma_db` and restart.
- Session reset: use the Gradio Clear button or issue a new session ID.
