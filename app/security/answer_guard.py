"""Deterministic post-generation evidence checks.

The answer model already receives a strict grounded prompt. Running another
full LLM rewrite here doubled latency and frequently converted supported
answers into an unhelpful fallback. This guard validates any citations the
model produced, but does not add citations to the user-facing answer.
"""
from __future__ import annotations

import re

from langchain_core.documents import Document

from app.llm.llm_service import LLMService
from app.responses.response_library import ResponseLibrary


class AnswerGuard:
    CITATION_PATTERN = re.compile(r"\[(\d+)\]")

    def __init__(self, llm: LLMService) -> None:
        self.llm = llm  # retained for dependency compatibility; intentionally unused

    async def verify(self, question: str, contextual_question: str, answer: str, documents: list[Document], language: str) -> str:
        draft = (answer or "").strip()
        fallback = ResponseLibrary.no_information(language)
        if not draft or draft == fallback or not documents:
            return fallback
        numbered = [int(value) for value in self.CITATION_PATTERN.findall(draft)]
        if any(value < 1 or value > len(documents) for value in numbered):
            return fallback
        available_articles = self._article_numbers(documents)
        cited_articles = set(re.findall(r"(?:maddə|maddÉ™|article)\s+(\d+(?:\.\d+(?:-\d+)?)*)", draft, flags=re.IGNORECASE))
        if cited_articles and not any(self._article_is_available(article, available_articles) for article in cited_articles):
            return fallback
        if numbered or cited_articles:
            return draft
        return draft

    @staticmethod
    def _article_numbers(documents: list[Document]) -> set[str]:
        return {str(doc.metadata.get("article_number")) for doc in documents if doc.metadata.get("article_number")}

    @staticmethod
    def _article_is_available(citation: str, available: set[str]) -> bool:
        return citation in available or citation.split(".", 1)[0] in available

    @staticmethod
    def _citation_for(documents: list[Document]) -> str:
        references: list[str] = []
        for document in documents:
            metadata = document.metadata or {}
            article = metadata.get("subsection_number") or metadata.get("article_number")
            if article:
                legacy = "É™" in document.page_content and "ə" not in document.page_content
                if legacy:
                    reference = f"Miqrasiya MÉ™cÉ™llÉ™si, maddÉ™ {article}"
                else:
                    reference = f"Miqrasiya Məcəlləsi, maddə {article}"
            elif metadata.get("page_number"):
                name = metadata.get("document_name", "rəsmi miqrasiya sənədi")
                reference = f"{name}, səhifə {metadata['page_number']}"
            elif metadata.get("document_name"):
                reference = str(metadata["document_name"])
            else:
                reference = ""
            if reference and reference not in references:
                references.append(reference)
        return "; ".join(references[:2])
