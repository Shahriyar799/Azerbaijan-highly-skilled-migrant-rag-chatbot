"""Fast multi-document retrieval for article and program guidance sources."""
from __future__ import annotations

import re
from collections.abc import Sequence

from langchain_core.documents import Document

from app.chunking.legal_article_parser import LegalArticleParser
from app.chunking.section_document_parser import SectionDocumentParser
from app.loaders.document_loader import DocumentLoader
from app.retrievers.bm25_retriever import BM25Service


class ArticleLexicalRetriever:
    """Retrieve complete legal articles or complete PDF pages/sections."""

    ARTICLE_REFERENCE = re.compile(
        r"\b(?:maddə|maddÉ™|miqrasiya\s+məcəlləsi)\s+"
        r"(\d+(?:\.\d+)*(?:-\d+)?)",
        re.IGNORECASE,
    )

    def __init__(
        self,
        source_paths: str | Sequence[str],
        document_version: str = "local-source",
    ) -> None:
        paths = [source_paths] if isinstance(source_paths, str) else list(source_paths)
        if not paths:
            raise ValueError("At least one legal source path is required.")

        self.parents: dict[str, Document] = {}
        self.parents_by_id: dict[str, Document] = {}
        self.article_parents: dict[str, list[Document]] = {}
        children: list[Document] = []
        document_loader = DocumentLoader()
        article_parser = LegalArticleParser()
        section_parser = SectionDocumentParser()

        for source_path in paths:
            pages = document_loader.load(source_path)
            source_text = "\n\n".join(page.page_content for page in pages)
            article_parents, article_children = article_parser.parse(
                source_text,
                source_path=source_path,
                category="migration_law",
                document_version=document_version,
            )
            if article_parents:
                source_parents, source_children = article_parents, article_children
            else:
                source_parents, source_children = section_parser.parse(
                    pages,
                    source_path=source_path,
                    category="migration_program",
                    document_version=document_version,
                )

            for parent in source_parents:
                if parent.metadata.get("is_amendment_history"):
                    continue
                parent_id = str(parent.metadata.get("parent_id") or parent.metadata.get("chunk_id"))
                self.parents_by_id[parent_id] = parent
                article = str(parent.metadata.get("article_number") or "")
                key = article or parent_id
                self.parents.setdefault(key, parent)
                if article:
                    self.article_parents.setdefault(article, []).append(parent)
            children.extend(
                child
                for child in source_children
                if not child.metadata.get("is_amendment_history")
            )

        if not self.parents_by_id or not children:
            raise ValueError("No substantive text was found in the configured legal sources.")

        self.bm25 = BM25Service()
        self.bm25.build(children)

    def retrieve(self, queries: list[str], top_k: int = 4) -> list[Document]:
        direct_articles: list[str] = []
        for query in queries:
            for reference in self.ARTICLE_REFERENCE.findall(query):
                article = reference.split(".", 1)[0]
                if article in self.article_parents and article not in direct_articles:
                    direct_articles.append(article)
        if direct_articles:
            direct_documents: list[Document] = []
            for article in direct_articles:
                for document in self.article_parents[article]:
                    if document not in direct_documents:
                        direct_documents.append(document)
                    if len(direct_documents) >= top_k:
                        return direct_documents
            return direct_documents

        parent_scores: dict[str, float] = {}
        for query in queries:
            for rank, child in enumerate(self.bm25.retrieve(query, k=10), start=1):
                parent_id = str(child.metadata.get("parent_id") or child.metadata.get("chunk_id"))
                if parent_id in self.parents_by_id:
                    parent_scores[parent_id] = parent_scores.get(parent_id, 0.0) + 1 / (60 + rank)
        ranked = sorted(parent_scores, key=parent_scores.get, reverse=True)
        ranked = self._boost_program_pages(ranked, parent_scores, queries)
        return [self.parents_by_id[parent_id] for parent_id in ranked[:top_k]]

    def _boost_program_pages(
        self,
        ranked: list[str],
        scores: dict[str, float],
        queries: list[str],
    ) -> list[str]:
        """Keep programme answers on the page that contains the named rule."""
        program_ids = [
            parent_id
            for parent_id, document in self.parents_by_id.items()
            if document.metadata.get("category") == "migration_program"
        ]
        if not program_ids:
            return ranked
        query = " ".join(queries).casefold()
        anchors: tuple[tuple[str, tuple[str, ...]], ...] = (
            ("portal", ("portal", "elektron kabinet")),
            ("kabinet", ("elektron kabinet", "portal")),
            ("iş günü", ("20 (iyirmi) iş günü", "20 iş günü")),
            ("müddət", ("20 (iyirmi) iş günü", "elektron sənəd")),
            ("meyar", ("55", "20", "15", "10")),
            ("bal", ("70", "qiymətləndirmə")),
            ("qalib", ("70", "keçid balı")),
            ("keçid balı", ("70", "qiymətləndirmə")),
            ("imtiyaz", ("proqram imtiyazları",)),
            ("güzəşt", ("proqram imtiyazları",)),
            ("qüzəşt", ("proqram imtiyazları",)),
            ("iş icazəsi", ("iş icazəsi",)),
            ("viza", ("asan visa", "sadələşdirilmiş viza")),
            ("apostil", ("3.8", "apostil", "leqallaşdır")),
            ("leqallaşdır", ("3.8", "apostil", "leqallaşdır")),
            ("180", ("4.2.3", "4.2.4", "180")),
            ("gəlir", ("4.2.3", "4.4", "gəlir")),
            ("minimum əməkhaqqı", ("4.2.3", "minimum əməkhaqqı")),
        )
        selected = [terms for trigger, terms in anchors if trigger in query]
        if not selected:
            return ranked
        for parent_id in program_ids:
            document = self.parents_by_id[parent_id]
            text = document.page_content.casefold()
            name = str(document.metadata.get("document_name", "")).casefold()
            boost = 0.0
            for terms in selected:
                if all(term.casefold() in text for term in terms):
                    boost += 8.0
                elif any(term.casefold() in text for term in terms):
                    boost += 2.0
            if "meyar" in query and "meyarlar" in name:
                boost += 4.0
            if ("imtiyaz" in query or "güzəşt" in query or "qüzəşt" in query or "viza" in query or "iş icazəsi" in query) and "imtiyaz" in name:
                boost += 4.0
            scores[parent_id] = scores.get(parent_id, 0.0) + boost
        return sorted(scores, key=scores.get, reverse=True)
