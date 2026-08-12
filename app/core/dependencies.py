"""Lazy application wiring with hybrid retrieval as the accuracy-first default."""
from __future__ import annotations

import os
from pathlib import Path

from app.security.rate_limiter import RateLimiter

rate_limiter = RateLimiter(max_requests=20, window_seconds=60)
_assistant = None
_chat_service = None
_indexing_service = None


def _build_services() -> None:
    global _assistant, _chat_service, _indexing_service
    if _assistant is not None:
        return
    from app.intent.intent_router import IntentRouter
    from app.language.language_detector import LanguageDetector
    from app.llm.llm_service import LLMService
    from app.memory.conversation_memory import ConversationMemory
    from app.orchestrator.assistant_orchestrator import AssistantOrchestrator
    from app.orchestrator.intent_classifier import IntentClassifier
    from app.orchestrator.language_classifier import LanguageClassifier
    from app.prompts.prompt_builder import PromptBuilder
    from app.query.contextual_query_rewriter import ContextualQueryRewriter
    from app.query.legal_query_processor import LegalQueryProcessor
    from app.query.query_expander import QueryExpander
    from app.query.query_normalizer import QueryNormalizer
    from app.retrievers.article_lexical_retriever import ArticleLexicalRetriever
    from app.security.answer_guard import AnswerGuard
    from app.security.input_guard import InputGuard
    from app.services.chat_service import ChatService

    llm = LLMService()
    legal_sources = _legal_source_paths()
    document_version = os.getenv("LEGAL_SOURCE_VERSION", "2026-highly-skilled")
    article_retriever = (
        ArticleLexicalRetriever(legal_sources, document_version=document_version)
        if legal_sources
        else None
    )
    hybrid = parent_retriever = None

    if os.getenv("ENABLE_VECTOR_RETRIEVAL", "false").lower() == "true":
        from app.embeddings.embedding_service import EmbeddingService
        from app.rerankers.bge_reranker import BGEReranker
        from app.retrievers.bm25_retriever import BM25Service
        from app.retrievers.hybrid_retriever import HybridRetriever
        from app.retrievers.parent_retriever import ParentRetriever
        from app.services.indexing_service import IndexingService
        from app.vectorstores.child_chroma_service import ChildChromaService
        from app.vectorstores.parent_chroma_service import ParentChromaService

        embedding = EmbeddingService()
        parent, child, bm25 = ParentChromaService(embedding), ChildChromaService(embedding), BM25Service()
        reranker = BGEReranker() if os.getenv("ENABLE_RERANKER", "false").lower() == "true" else None
        hybrid, parent_retriever = HybridRetriever(child, bm25, reranker), ParentRetriever(parent)
        existing_children = child.get_all_documents()
        if existing_children:
            bm25.build(existing_children)
        _indexing_service = IndexingService(parent, child, bm25)

    chat = ChatService(
        hybrid=hybrid,
        parent_retriever=parent_retriever,
        prompt_builder=PromptBuilder(),
        llm=llm,
        query_processor=LegalQueryProcessor(QueryNormalizer(), QueryExpander(llm)),
        query_rewriter=ContextualQueryRewriter(llm),
        memory=ConversationMemory(max_turns=5),
        answer_guard=AnswerGuard(llm),
        article_retriever=article_retriever,
    )
    _chat_service = chat
    _assistant = AssistantOrchestrator(
        chat,
        LanguageDetector(),
        IntentRouter(),
        InputGuard(),
        intent_classifier=IntentClassifier(llm),
        language_classifier=LanguageClassifier(llm),
    )


def get_assistant():
    _build_services()
    return _assistant


def get_chat_service():
    _build_services()
    return _chat_service


def get_indexing_service():
    global _indexing_service
    if _indexing_service is not None:
        return _indexing_service
    from app.embeddings.embedding_service import EmbeddingService
    from app.retrievers.bm25_retriever import BM25Service
    from app.services.indexing_service import IndexingService
    from app.vectorstores.child_chroma_service import ChildChromaService
    from app.vectorstores.parent_chroma_service import ParentChromaService
    embedding = EmbeddingService()
    parent, child = ParentChromaService(embedding), ChildChromaService(embedding)
    _indexing_service = IndexingService(parent, child, BM25Service())
    return _indexing_service


def initialize_retrievers() -> None:
    _build_services()
    if _chat_service.article_retriever is not None:
        return
    if _chat_service.hybrid is None:
        raise RuntimeError("No article or vector retriever is configured.")
    child_documents = _chat_service.hybrid.chroma.get_all_documents()
    if not child_documents:
        raise RuntimeError("No child documents were found in Chroma.")
    _chat_service.hybrid.bm25.build(child_documents)


def _legal_source_paths() -> list[str]:
    """Resolve the programme PDFs and relevant Migration Code extract."""
    configured = os.getenv("LEGAL_SOURCE_PATHS", "").strip()
    if configured:
        candidates = [item.strip() for item in configured.split(os.pathsep) if item.strip()]
    else:
        configured_single = os.getenv("LEGAL_SOURCE_PATH", "").strip()
        if configured_single:
            candidates = [configured_single]
        else:
            program_directory = Path("data/highly_skilled_migrant")
            candidates = [str(path) for path in sorted(program_directory.glob("*.pdf"))]
            if os.getenv("LEGAL_INCLUDE_MIGRATION_CODE", "true").lower() != "true":
                candidates = [
                    path for path in candidates
                    if Path(path).name.casefold() != "az_fb337d21f2.pdf"
                ]
            if not candidates:
                candidates = ["data/residence/TemporaryResidence.docx"]
    return [path for path in candidates if os.path.exists(path)]
