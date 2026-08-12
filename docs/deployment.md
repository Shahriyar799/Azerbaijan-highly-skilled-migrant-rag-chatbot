# Deployment

Run one worker initially because BGE embedding/reranker models are loaded per process. Mount a persistent Chroma directory, put FastAPI behind HTTPS reverse proxy, and set a strong `API_KEY`. Docker: `docker compose up --build`. The container must receive `.env` at runtime, never copy it into an image. CPU/RAM capacity has not yet been measured; do not claim support for 45 concurrent users.

Prewarm the trusted Hugging Face model cache during deployment, then set `HF_LOCAL_FILES_ONLY=true`. If the cache is absent, set it to `false` only after the host trust store can validate Hugging Face certificates; do not disable TLS verification.

## Manual mobile smoke checklist

Test Android Chrome and iPhone Safari on a narrow viewport: Enter submits, Send remains visible, Clear starts a new session, a slow request does not create duplicate messages, a network failure is readable, and repeated Send taps do not duplicate the server request. The browser never receives the backend API key; Gradio reads it only on its server process.
