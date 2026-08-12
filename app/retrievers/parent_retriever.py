from langchain_core.documents import Document

from app.rerankers.bge_reranker import BGEReranker
from app.vectorstores.parent_chroma_service import ParentChromaService


class ParentRetriever:

    def __init__(
        self,
        parent_chroma: ParentChromaService,
    ):
        self.parent_chroma = parent_chroma
        self.last_trace: list[dict] = []

    def retrieve(
        self,
        child_documents: list[Document],
        rerank_query: str = "",
    ) -> list[Document]:

        grouped: dict[str, list[Document]] = {}

        for child in child_documents:

            parent_id = child.metadata.get("parent_id")

            if not parent_id:
                continue

            grouped.setdefault(str(parent_id), []).append(child)

        parents = []
        for parent_id, matched_children in grouped.items():

            parent = self.parent_chroma.get_document(
                parent_id,
            )

            if parent is None:
                continue

            metadata = dict(parent.metadata or {})
            metadata["matched_child_ids"] = ",".join(
                str(child.metadata.get("chunk_id") or "") for child in matched_children
            )
            metadata["matched_subsections"] = ",".join(dict.fromkeys(
                str(child.metadata.get("subsection_number") or "")
                for child in matched_children
                if child.metadata.get("subsection_number")
            ))
            metadata["best_reranker_score"] = max(
                (float(child.metadata.get("reranker_score")) for child in matched_children if child.metadata.get("reranker_score") is not None),
                default=0.0,
            )
            metadata["best_rrf_score"] = max(
                (float(child.metadata.get("rrf_score")) for child in matched_children if child.metadata.get("rrf_score") is not None),
                default=0.0,
            )
            metadata["legal_reference_bonus"] = BGEReranker._legal_reference_bonus(
                rerank_query,
                Document(page_content=parent.page_content, metadata=metadata),
            )
            reconstructed = Document(page_content=parent.page_content, metadata=metadata)
            parents.append(reconstructed)

        # The answer model sees reconstructed parents, not isolated children.
        # Reapply the exact legal-reference tie-break to the complete parent so
        # page-boundary clauses and late-page provisions are ordered correctly.
        parents.sort(
            key=lambda document: (
                float((document.metadata or {}).get("legal_reference_bonus") or 0.0),
                float((document.metadata or {}).get("best_reranker_score") or 0.0),
            ),
            reverse=True,
        )
        trace: list[dict] = []
        for parent in parents:
            metadata = parent.metadata or {}
            trace.append({
                "parent_id": metadata.get("parent_id") or metadata.get("chunk_id"),
                "document": metadata.get("document_name"),
                "article": metadata.get("article_number"),
                "page": metadata.get("page_number"),
                "matched_child_ids": metadata.get("matched_child_ids"),
                "matched_subsections": metadata.get("matched_subsections"),
                "best_reranker_score": metadata.get("best_reranker_score"),
                "best_rrf_score": metadata.get("best_rrf_score"),
                "legal_reference_bonus": metadata.get("legal_reference_bonus"),
            })

        self.last_trace = trace
        return parents
