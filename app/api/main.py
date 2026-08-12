from fastapi import FastAPI

from app.api.routes.chat import router as chat_router
from app.api.routes.health import router as health_router

from app.core.dependencies import initialize_retrievers

app = FastAPI(
    title="Migration Chatbot",
    version="1.0.0",
)


@app.on_event("startup")
async def startup():
    # Explicitly opt in to model/index readiness for serving. Importing the app
    # remains safe for tooling and schema checks.
    initialize_retrievers()


app.include_router(chat_router)
app.include_router(health_router)
