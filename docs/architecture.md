# Architecture

`POST /chat/` authenticates and rate-limits, then calls `AssistantOrchestrator`. The orchestrator runs shape validation, narrow prompt-injection checks, language/intent routing and deterministic responses. Substantive questions enter `ChatService`, which reads only the caller's bounded session history, normalizes/rewrites/expands the query, retrieves child chunks with BM25 and Chroma, fetches article parents, generates and verifies a grounded answer, then returns provenance.

Models and Chroma are lazily constructed; importing the app does not load models. Startup performs retriever initialization. In-memory sessions are single-process only.
