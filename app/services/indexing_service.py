from app.chunking.legal_article_parser import LegalArticleParser, build_quality_report
from app.chunking.section_document_parser import SectionDocumentParser
from app.loaders.document_loader import DocumentLoader
from app.retrievers.bm25_retriever import BM25Service
from app.vectorstores.child_chroma_service import ChildChromaService
from app.vectorstores.parent_chroma_service import ParentChromaService


class IndexingService:
    """Builds an additive article-aware index; it never deletes an index."""
    def __init__(self, parent_chroma: ParentChromaService, child_chroma: ChildChromaService, bm25: BM25Service) -> None:
        self.parent_chroma, self.child_chroma, self.bm25 = parent_chroma, child_chroma, bm25
        self.loader = DocumentLoader()
        self.article_parser = LegalArticleParser()
        self.section_parser = SectionDocumentParser()

    def index_document(self, file_path: str, category: str, document_version: str = "unknown"):
        documents = self.loader.load(file_path)
        # Source text is passed through unchanged: only derived metadata is added.
        article_parents, article_children = self.article_parser.parse(
            "\n\n".join(doc.page_content for doc in documents),
            source_path=file_path,
            category=category,
            document_version=document_version,
        )
        if article_parents:
            parents, children = article_parents, article_children
        else:
            parents, children = self.section_parser.parse(
                documents,
                source_path=file_path,
                category=category,
                document_version=document_version,
            )
        report = build_quality_report(parents, children)
        if report.empty_chunks or report.very_short_chunks or (category == "migration_law" and report.missing_article_metadata):
            raise ValueError(f"Index validation failed: {report}")
        self.parent_chroma.add_documents(parents)
        self.child_chroma.add_documents(children)
        self.bm25.build(children)
        return report
