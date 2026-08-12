from __future__ import annotations

import logging
import re
from collections import defaultdict

from langchain_core.documents import Document

from app.rerankers.bge_reranker import BGEReranker
from app.retrievers.bm25_retriever import BM25Service
from app.vectorstores.child_chroma_service import ChildChromaService

logger = logging.getLogger(__name__)


class HybridRetriever:
    def __init__(self, chroma: ChildChromaService, bm25: BM25Service, reranker: BGEReranker | None = None, rrf_k: int = 60) -> None:
        self.chroma, self.bm25, self.reranker, self.rrf_k = chroma, bm25, reranker, rrf_k
        self.last_trace: dict = {}

    def retrieve(
        self,
        queries: list[str] | None = None,
        top_k: int = 3,
        candidate_k: int = 5,
        *,
        vector_queries: list[str] | None = None,
        bm25_queries: list[str] | None = None,
        rerank_query: str | None = None,
    ) -> list[Document]:
        """Merge original-language vector and Azerbaijani lexical/vector runs.

        ``queries`` is retained for compatibility.  Multilingual callers pass
        separate query lists so a foreign-language string never becomes the
        only BM25 query over the Azerbaijani corpus.
        """
        legacy_queries = list(dict.fromkeys(queries or []))[:3]
        vector_queries = list(dict.fromkeys(vector_queries or legacy_queries))[:2]
        bm25_queries = list(dict.fromkeys(bm25_queries or legacy_queries))[:3]
        rerank_query = (rerank_query or (bm25_queries[0] if bm25_queries else "")).strip()
        rankings: list[list[Document]] = []
        bm25_trace: dict[str, list[dict]] = {}
        vector_trace: dict[str, list[dict]] = {}
        for query in bm25_queries:
            bm25_scored = self.bm25.retrieve_with_scores(query=query, k=candidate_k)
            bm25_docs = [document for document, _ in bm25_scored]
            rankings.append(bm25_docs)
            bm25_trace[query] = [
                {**self._summary(doc, rank=rank), "bm25_score": score}
                for rank, (doc, score) in enumerate(bm25_scored, 1)
            ]
        for query in vector_queries:
            vector_docs = self.chroma.similarity_search(query=query, k=candidate_k)
            rankings.append(vector_docs)
            vector_trace[query] = [self._summary(doc, rank=rank) for rank, doc in enumerate(vector_docs, 1)]
        fused = self.reciprocal_rank_fusion(rankings, top_k=candidate_k)
        reference_documents = self.exact_reference_documents(rerank_query)
        if reference_documents:
            fused = self._prepend_unique(reference_documents, fused)[:candidate_k]
        logger.info(
            "retrieval vector_queries=%d bm25_queries=%d fused_candidates=%d reranker_enabled=%s",
            len(vector_queries), len(bm25_queries), len(fused), self.reranker is not None,
        )
        if self.reranker is None:
            result = fused[:top_k]
        else:
            result = self.reranker.rerank(query=rerank_query, documents=fused, top_k=top_k)
        self.last_trace = {
            "vector_queries": vector_queries,
            "bm25_queries": bm25_queries,
            "rerank_query": rerank_query,
            "bm25_results": bm25_trace,
            "vector_results": vector_trace,
            "exact_reference_results": [
                self._summary(doc, rank=rank)
                for rank, doc in enumerate(reference_documents, 1)
            ],
            "merged_candidates": [self._summary(doc, rank=rank) for rank, doc in enumerate(fused, 1)],
            "rrf_candidates": [self._summary(doc, rank=rank) for rank, doc in enumerate(fused, 1)],
            "reranked_results": [self._summary(doc, rank=rank) for rank, doc in enumerate(result, 1)],
            "selected_child_chunks": [self._summary(doc, rank=rank) for rank, doc in enumerate(result, 1)],
        }
        return result

    def exact_reference_documents(self, query: str) -> list[Document]:
        """Return indexed children explicitly named by a source/clause query."""
        value = (query or "").casefold()
        source_pattern = re.compile(
            r"qaydalar|meyarlar|miqrasiya məcəlləsi|proqram imtiyazları"
        )
        matches = list(source_pattern.finditer(value))
        requested: list[tuple[str, str]] = []
        for index, match in enumerate(matches):
            end = matches[index + 1].start() if index + 1 < len(matches) else len(value)
            segment = value[match.end():end]
            family = {
                "qaydalar": "qaydalar",
                "meyarlar": "meyarlar",
                "miqrasiya məcəlləsi": "az_fb",
                "proqram imtiyazları": "imtiyaz",
            }[match.group(0)]
            for reference in re.findall(r"(?<!\d)\d+(?:\.\d+)+(?:-\d+)?", segment):
                requested.append((family, reference))

        if not requested:
            return []
        found: list[Document] = []
        for family, reference in requested:
            pattern = re.compile(rf"(?<![\d.]){re.escape(reference)}(?!\d)")
            for document in self.bm25.documents:
                metadata = document.metadata or {}
                name = str(metadata.get("document_name") or "").casefold()
                if family not in name:
                    continue
                subsection = str(metadata.get("subsection_number") or "")
                if pattern.search(f"{subsection}\n{document.page_content}"):
                    document.metadata["exact_reference_injected"] = True
                    found.append(document)
                    break
        return self._prepend_unique(found, [])

    @staticmethod
    def _prepend_unique(preferred: list[Document], existing: list[Document]) -> list[Document]:
        result: list[Document] = []
        seen: set[str] = set()
        for document in [*preferred, *existing]:
            metadata = document.metadata or {}
            key = str(
                metadata.get("chunk_id")
                or metadata.get("parent_id")
                or document.page_content
            )
            if key in seen:
                continue
            seen.add(key)
            result.append(document)
        return result

    @staticmethod
    def _summary(document: Document, rank: int | None = None) -> dict:
        metadata = document.metadata or {}
        result = {
            "chunk_id": metadata.get("chunk_id"),
            "parent_id": metadata.get("parent_id"),
            "document": metadata.get("document_name"),
            "page": metadata.get("page_number"),
            "article": metadata.get("article_number"),
            "subsection": metadata.get("subsection_number"),
            "rrf_score": metadata.get("rrf_score"),
            "reranker_score": metadata.get("reranker_score"),
            "excerpt": document.page_content[:300],
        }
        if rank is not None:
            result["rank"] = rank
        return result

    def reciprocal_rank_fusion(self, rankings: list[list[Document]], top_k: int) -> list[Document]:
        scores: defaultdict[tuple[str, str], float] = defaultdict(float)
        lookup: dict[tuple[str, str], Document] = {}
        for ranking in rankings:
            for rank, document in enumerate(ranking, start=1):
                metadata = document.metadata or {}
                key = (str(metadata.get("chunk_id") or metadata.get("parent_id") or ""), str(metadata.get("child_index") or document.page_content[:80]))
                lookup[key] = document
                scores[key] += 1 / (self.rrf_k + rank)
        results = []
        for key, score in sorted(scores.items(), key=lambda pair: pair[1], reverse=True)[:top_k]:
            document = lookup[key]
            document.metadata["rrf_score"] = score
            results.append(document)
        return results
