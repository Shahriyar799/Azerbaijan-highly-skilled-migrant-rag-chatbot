import os

from fastapi import APIRouter
from fastapi import Depends
from fastapi import HTTPException
from fastapi import Request
from fastapi import status
from uuid import uuid4

from app.api.schemas.chat import (
    ChatRequest,
    ChatResponse,
)

from app.core.dependencies import (
    get_assistant,
    rate_limiter,
)

from app.security.api_key_auth import api_key_auth


router = APIRouter(
    prefix="/chat",
    tags=["Chat"],
)


@router.post(
    "/",
    response_model=ChatResponse,
)
async def chat(
    request: Request,
    body: ChatRequest,
    _: None = Depends(api_key_auth),
):

    # ============================================================
    # RATE LIMIT
    # ============================================================

    client_ip = request.client.host

    if not rate_limiter.allow(client_ip):

        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Too many requests. Please wait before trying again.",
        )

    # ============================================================
    # ASSISTANT
    # ============================================================

    assistant = get_assistant()

    request_id = request.headers.get("X-Request-ID") or str(uuid4())
    session_id = body.session_id or request.headers.get("X-Session-ID") or str(uuid4())
    result = await assistant.handle_result(body.question, session_id=session_id, request_id=request_id)

    # ============================================================
    # RESPONSE
    # ============================================================

    return ChatResponse(
        answer=result.answer,
        sources=result.sources,
        request_id=request_id,
        session_id=session_id,
        trace=(getattr(get_assistant(), "chat_service", None).last_trace
               if os.getenv("ENABLE_EVAL_TRACE", "false").lower() == "true"
               and request.headers.get("X-RAG-Eval-Trace") == "1" else None),
    )
