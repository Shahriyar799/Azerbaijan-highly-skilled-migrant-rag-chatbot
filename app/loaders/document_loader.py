"""Load supported source documents while preserving provenance metadata."""
from __future__ import annotations

from pathlib import Path

from langchain_core.documents import Document
from pypdf import PdfReader

from app.loaders.docx_loader import DocxLoader


class DocumentLoader:
    """Dispatch DOCX/PDF loading without altering the extracted source text."""

    def load(self, path: str) -> list[Document]:
        source = Path(path)
        suffix = source.suffix.casefold()
        if suffix == ".docx":
            return DocxLoader().load(str(source))
        if suffix == ".pdf":
            return self._load_pdf(source)
        raise ValueError(
            f"Unsupported legal source format: {source.suffix or '<none>'}. "
            "Supported formats are .pdf and .docx."
        )

    @staticmethod
    def _load_pdf(source: Path) -> list[Document]:
        reader = PdfReader(str(source))
        documents: list[Document] = []
        for page_number, page in enumerate(reader.pages, start=1):
            try:
                # Layout mode avoids the character-by-character extraction
                # produced by some Azerbaijani Word-generated PDFs.
                text = page.extract_text(extraction_mode="layout") or ""
            except TypeError:
                text = page.extract_text() or ""
            if not text.strip():
                continue
            documents.append(
                Document(
                    page_content=text,
                    metadata={
                        "source": str(source),
                        "source_path": str(source),
                        "document_name": source.name,
                        "page_number": page_number,
                        "content_type": "pdf_page",
                    },
                )
            )
        if not documents:
            raise ValueError(
                f"No extractable text found in {source.name}. "
                "This PDF likely needs OCR before indexing."
            )
        return documents
