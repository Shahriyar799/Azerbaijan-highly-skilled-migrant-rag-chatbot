from fastapi import APIRouter


router = APIRouter(
    prefix="/health",
    tags=["Health"],
)


@router.get("")
async def health():

    return {
        "status": "ok",
    }


@router.get("/ready")
async def ready():
    from app.core.dependencies import get_chat_service
    service = get_chat_service()
    if service.hybrid is not None and service.hybrid.bm25.retriever is not None:
        return {
            "status": "ready",
            "retrieval": "hybrid_rrf_reranked" if service.hybrid.reranker is not None else "hybrid_rrf",
        }
    if service.article_retriever is not None:
        return {"status": "ready", "retrieval": "document_lexical"}
    if service.hybrid is None or service.hybrid.bm25.retriever is None:
        from fastapi import HTTPException
        raise HTTPException(status_code=503, detail="retrievers are not initialized")
    return {"status": "ready", "retrieval": "hybrid"}
