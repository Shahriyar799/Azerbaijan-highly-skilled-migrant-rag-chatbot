from __future__ import annotations

import logging
import os
import re
from collections import OrderedDict
from dataclasses import dataclass
from typing import TYPE_CHECKING

from app.llm.llm_service import LLMService
from app.memory.conversation_memory import ConversationMemory
from app.prompts.prompt_builder import PromptBuilder
from app.query.contextual_query_rewriter import ContextualQueryRewriter
from app.query.legal_query_processor import LegalQueryProcessor
from app.security.answer_guard import AnswerGuard
from app.responses.legal_answer_composer import LegalAnswerComposer
from app.responses.program_answer_composer import ProgramAnswerComposer

from app.services.current_legal_values import CurrentLegalValues
from app.services.migration_terminology import MigrationTerminology

if TYPE_CHECKING:
    from app.retrievers.article_lexical_retriever import ArticleLexicalRetriever
    from app.retrievers.hybrid_retriever import HybridRetriever
    from app.retrievers.parent_retriever import ParentRetriever


logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ChatResult:
    answer: str | None
    sources: list[dict]


class ChatService:

    def __init__(
        self,
        hybrid: HybridRetriever | None,
        parent_retriever: ParentRetriever | None,
        prompt_builder: PromptBuilder,
        llm: LLMService,
        query_processor: LegalQueryProcessor,
        query_rewriter: ContextualQueryRewriter,
        memory: ConversationMemory,
        answer_guard: AnswerGuard,
        article_retriever: ArticleLexicalRetriever | None = None,
        legal_answer_composer: LegalAnswerComposer | None = None,
        program_answer_composer: ProgramAnswerComposer | None = None,
    ):
        self.hybrid = hybrid
        self.parent_retriever = parent_retriever
        self.prompt_builder = prompt_builder
        self.llm = llm
        self.query_processor = query_processor
        self.query_rewriter = query_rewriter
        self.memory = memory
        self.answer_guard = answer_guard
        self.article_retriever = article_retriever
        self.current_legal_values = CurrentLegalValues()
        self.migration_terminology = MigrationTerminology()
        self.legal_answer_composer = legal_answer_composer or LegalAnswerComposer()
        self.program_answer_composer = program_answer_composer or ProgramAnswerComposer()
        self.deterministic_answers_enabled = os.getenv(
            "ENABLE_DETERMINISTIC_ANSWERS", "false"
        ).lower() == "true"
        # Keep provenance available internally for grounding, but do not add
        # a separate source block to the user-facing chat response by default.
        # Set RETURN_SOURCE_REFERENCES=true for an audit/debug API client.
        self.return_source_references = os.getenv("RETURN_SOURCE_REFERENCES", "false").lower() == "true"
        self.last_trace: dict = {}
        self.answer_cache: OrderedDict[tuple, str] = OrderedDict()
        self.answer_cache_size = int(os.getenv("ANSWER_CACHE_SIZE", "256"))
        self.retrieval_cache: OrderedDict[str, tuple] = OrderedDict()
        self.retrieval_cache_size = int(os.getenv("RETRIEVAL_CACHE_SIZE", "128"))

    async def ask(
        self,
        question: str,
        language: str,
        session_id: str = "anonymous",
    ) -> str | None:
        return (await self.ask_with_sources(question, language, session_id)).answer

    async def ask_with_sources(
        self,
        question: str,
        language: str,
        session_id: str,
    ) -> ChatResult:

        terminology_answer = self.migration_terminology.abbreviation_answer(
            question,
            language,
        )
        if terminology_answer:
            self.memory.add_turn(
                session_id=session_id,
                user=question,
                assistant=terminology_answer,
            )
            return ChatResult(terminology_answer, [])

        history = self.memory.get_user_text(session_id)

        contextual_question = await self.query_rewriter.rewrite(
            question=question,
            history=history,
        )

        plan = await self.query_processor.build(contextual_question, language)

        current_value_answer = self.current_legal_values.minimum_wage_answer(
            question,
            language,
        )

        if current_value_answer:
            self.memory.add_turn(
                session_id=session_id,
                user=question,
                assistant=current_value_answer,
            )
            return ChatResult(current_value_answer, [])

        logger.debug(
            "Legal query plan built language=%s stage=%s vector_queries=%d bm25_queries=%d.",
            language, plan.legal_stage, len(plan.vector_queries), len(plan.bm25_queries),
        )

        child_chunks = []
        parent_chunks = []
        retrieval_mode = "none"
        retrieval_trace: dict = {}
        self.last_trace = {
            "retrieval_mode": retrieval_mode,
            "detected_language": language,
            "contextual_query": contextual_question,
            "normalized_query": plan.normalized_query,
            "legal_query_az": plan.legal_query_az,
            "legal_stage": plan.legal_stage,
            "vector_queries": plan.vector_queries,
            "bm25_queries": plan.bm25_queries,
            "rerank_query": plan.rerank_query,
            "failure_class": None,
        }

        retrieval_key = plan.legal_query_az.casefold().strip()
        cached_retrieval = self.retrieval_cache.get(retrieval_key)
        if cached_retrieval:
            self.retrieval_cache.move_to_end(retrieval_key)
            child_chunks, parent_chunks, retrieval_mode, retrieval_trace = cached_retrieval
            # Copy the lists so a caller cannot change the cached ordering.
            child_chunks = list(child_chunks)
            parent_chunks = list(parent_chunks)
            retrieval_trace = dict(retrieval_trace)
            self.last_trace["retrieval_cache_hit"] = True

        # Accuracy-first mode prefers the indexed hybrid path.  The direct
        # lexical retriever remains a safe fallback when the vector index is
        # unavailable or has not yet been built.
        if not parent_chunks and self.hybrid is not None and self.parent_retriever is not None and self.hybrid.bm25.retriever is not None:
            child_chunks = self.hybrid.retrieve(
                top_k=5,
                vector_queries=plan.vector_queries,
                bm25_queries=plan.bm25_queries,
                rerank_query=plan.rerank_query,
            )
            if child_chunks:
                parent_chunks = self.parent_retriever.retrieve(
                    child_documents=child_chunks,
                    rerank_query=plan.rerank_query,
                )
                retrieval_mode = "hybrid"

        if not parent_chunks and self.article_retriever is not None:
            parent_chunks = self.article_retriever.retrieve(plan.bm25_queries, top_k=5)
            retrieval_mode = "article_lexical" if parent_chunks else "none"

        if not parent_chunks:
            self.last_trace["failure_class"] = "correct_document_not_retrieved"
            logger.info(
                "No parent chunks were retrieved."
            )
            return ChatResult(None, [])

        if not cached_retrieval:
            if self.hybrid is not None:
                retrieval_trace.update(self.hybrid.last_trace)
            retrieval_trace["parent_reconstruction"] = (
                list(self.parent_retriever.last_trace)
                if self.parent_retriever is not None and retrieval_mode == "hybrid"
                else []
            )
            self._cache_retrieval(
                retrieval_key,
                (list(child_chunks), list(parent_chunks), retrieval_mode, dict(retrieval_trace)),
            )

        self.last_trace.update(retrieval_trace)
        self.last_trace.update({
            "retrieval_mode": retrieval_mode,
            "retrieval_cache_hit": bool(cached_retrieval),
            "parent_chunks": [self._trace_document(document) for document in parent_chunks],
            "final_context": "\n\n--- PARENT CHUNK ---\n\n".join(document.page_content for document in parent_chunks),
        })

        total_context_chars = sum(
            len(document.page_content)
            for document in parent_chunks
        )

        logger.info(
            "Retrieved mode=%s children=%d parents=%d context_chars=%d",
            retrieval_mode,
            len(child_chunks),
            len(parent_chunks),
            total_context_chars,
        )

        cache_key = self._answer_cache_key(plan.legal_query_az, language, parent_chunks)
        cached_answer = self.answer_cache.get(cache_key)
        if cached_answer:
            self.answer_cache.move_to_end(cache_key)
            self.last_trace.update({"answer_mode": "cache", "answer": cached_answer, "failure_class": None})
            self.memory.add_turn(session_id=session_id, user=question, assistant=cached_answer)
            sources = self._source_references(parent_chunks) if self.return_source_references else []
            return ChatResult(cached_answer, sources)

        # Use the current message for answer intent.  Retrieval still uses the
        # contextualized/expanded queries, but prior turns must not make every
        # follow-up look like a scoring question.
        deterministic_answer = None
        # Programme-benefits questions have a complete, unambiguous answer in
        # imtiyaz.pdf.  Keep this narrow path enabled even when the global
        # deterministic-answer switch is off, so a retrieval/model variation
        # cannot turn a benefits question into a 70-point answer.
        if plan.legal_stage == "post_approval_steps":
            deterministic_answer = self.program_answer_composer.compose(
                question, parent_chunks, language
            )
        elif plan.legal_stage == "programme_overview":
            deterministic_answer = self.program_answer_composer.compose_programme_overview(
                parent_chunks,
                language,
            )
        elif plan.legal_stage == "application_channel":
            deterministic_answer = self.program_answer_composer.compose_application_instructions(
                parent_chunks,
                language,
            )
        elif language == "az" and (
            self.deterministic_answers_enabled
            or plan.legal_stage == "programme_benefits"
        ):
            deterministic_answer = self.program_answer_composer.compose(
                plan.legal_query_az, parent_chunks, language
            )
            if not deterministic_answer:
                deterministic_answer = self.legal_answer_composer.compose(
                    plan.legal_query_az, parent_chunks, language
                )
        if deterministic_answer:
            deterministic_answer = self._without_citations(deterministic_answer)
            self.last_trace.update({"answer_mode": "deterministic", "answer": deterministic_answer, "failure_class": None})
            self.memory.add_turn(session_id=session_id, user=question, assistant=deterministic_answer)
            self._cache_answer(cache_key, deterministic_answer)
            sources = self._source_references(parent_chunks) if self.return_source_references else []
            return ChatResult(deterministic_answer, sources)

        prompt = self.prompt_builder.build(
            question=question,
            contextual_question=contextual_question,
            legal_query_az=plan.legal_query_az,
            legal_stage=plan.legal_stage,
            documents=parent_chunks,
            language=language,
        )

        draft_answer = await self.llm.generate(
            prompt,
        )

        if not draft_answer or not draft_answer.strip():
            self.last_trace["failure_class"] = "empty_model_answer"
            return ChatResult(None, [])

        final_answer = await self.answer_guard.verify(
            question=question,
            contextual_question=contextual_question,
            answer=draft_answer,
            documents=parent_chunks,
            language=language,
        )

        if not final_answer or not final_answer.strip():
            self.last_trace["failure_class"] = "answer_guard_rejected"
            return ChatResult(None, [])

        final_answer = final_answer.strip()
        final_answer = self._without_citations(final_answer)
        self.last_trace.update({"answer_mode": "llm_verified", "answer": final_answer, "failure_class": None})
        self._cache_answer(cache_key, final_answer)

        self.memory.add_turn(
            session_id=session_id,
            user=question,
            assistant=final_answer,
        )

        sources = self._source_references(parent_chunks) if self.return_source_references else []
        return ChatResult(final_answer, sources)

    def is_program_related(self, question: str) -> bool:
        return self.query_processor.is_program_related(question)

    @staticmethod
    def _answer_cache_key(legal_query_az: str, language: str, documents) -> tuple:
        evidence = tuple(
            str((document.metadata or {}).get("parent_id") or (document.metadata or {}).get("chunk_id") or "")
            for document in documents
        )
        return language, legal_query_az.casefold().strip(), evidence

    def _cache_answer(self, key: tuple, answer: str) -> None:
        if self.answer_cache_size <= 0:
            return
        self.answer_cache[key] = answer
        self.answer_cache.move_to_end(key)
        while len(self.answer_cache) > self.answer_cache_size:
            self.answer_cache.popitem(last=False)

    def _cache_retrieval(self, key: str, value: tuple) -> None:
        if self.retrieval_cache_size <= 0:
            return
        self.retrieval_cache[key] = value
        self.retrieval_cache.move_to_end(key)
        while len(self.retrieval_cache) > self.retrieval_cache_size:
            self.retrieval_cache.popitem(last=False)

    @staticmethod
    def _trace_document(document) -> dict:
        metadata = document.metadata or {}
        return {
            "document": metadata.get("document_name"),
            "page": metadata.get("page_number"),
            "article": metadata.get("article_number"),
            "subsection": metadata.get("subsection_number"),
            "parent_id": metadata.get("parent_id") or metadata.get("chunk_id"),
            "text": document.page_content,
        }

    @staticmethod
    def _without_citations(answer: str) -> str:
        """Remove source annotations from the user-facing answer only.

        Retrieved documents remain available to grounding and verification;
        this is presentation-only cleanup requested by the product owner.
        """
        cleaned = re.sub(
            r"\s*\((?=[^)]*(?:qaydalar|meyarlar|imtiyaz|\.pdf|səhifə|rules|assessment criteria|programme benefits|document:|page:))[^)]*\)",
            "",
            answer or "",
            flags=re.IGNORECASE,
        )
        cleaned = re.sub(
            r"(?is)(?:^|\s)(?:sources?|istinadlar?)\s*:\s*.*$",
            "",
            cleaned,
        )
        return re.sub(r"[ \t]{2,}", " ", cleaned).strip()

    @staticmethod
    def _source_references(documents) -> list[dict]:
        seen: set[tuple[str, str | None, str | None, object]] = set()
        sources: list[dict] = []
        for index, document in enumerate(documents, start=1):
            metadata = document.metadata or {}
            key = (
                str(metadata.get("document_name", "official migration document")),
                metadata.get("article_number"),
                metadata.get("subsection_number"),
                metadata.get("page_number"),
            )
            if key in seen:
                continue
            seen.add(key)
            sources.append({
                "document": key[0], "article": key[1], "subsection": key[2], "page": key[3],
                "source_version": metadata.get("document_version"), "evidence_id": f"source-{index}",
                "excerpt": document.page_content.strip()[:280],
            })
        return sources
