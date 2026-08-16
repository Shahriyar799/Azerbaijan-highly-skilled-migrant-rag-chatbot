# Repository conventions

Keep the architecture `FastAPI route -> AssistantOrchestrator -> ChatService -> RAG pipeline`.
`AssistantOrchestrator` owns validation, injection protection, language and intent routing; `ChatService` owns retrieval, prompts, verification and session memory. Do not introduce LangGraph, LlamaIndex, Redis, PostgreSQL, or a multi-agent runtime without explicit approval.

Preserve legal source text during indexing. Create a new versioned Chroma directory; never delete or overwrite `chroma_db` automatically. Run `python -m unittest discover -v` and `python -m compileall -q app scripts gradio tests` before handoff. Do not log prompts, keys, raw sessions, or unredacted personal data.
