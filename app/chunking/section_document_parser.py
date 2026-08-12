"""Structure-aware fallback parser for non-article PDFs and guidance documents."""
from __future__ import annotations

import hashlib
import re
from pathlib import Path

from langchain_core.documents import Document


NUMBERED_HEADING_RE = re.compile(
    r"^\s*(?P<number>\d+(?:\.\d+)*(?:-\d+)?)\.\s+\S+"
)


class SectionDocumentParser:
    """Create page parents and heading-preserving children for program PDFs."""

    def __init__(self, max_child_chars: int = 1600) -> None:
        self.max_child_chars = max_child_chars

    def parse(
        self,
        pages: list[Document],
        *,
        source_path: str,
        category: str,
        document_version: str,
    ) -> tuple[list[Document], list[Document]]:
        source = Path(source_path)
        parents: list[Document] = []
        children: list[Document] = []
        for page in pages:
            text = page.page_content.strip()
            if len(re.sub(r"\s+", "", text)) < 30:
                continue
            page_number = page.metadata.get("page_number")
            parent_id = self._id(source_path, page_number, text)
            metadata = {
                "document_name": source.name,
                "document_version": document_version,
                "effective_date": "",
                "category": category,
                "language": "az",
                "section": "",
                "chapter": "",
                "article_number": "",
                "parent_article": "",
                "subsection_number": "",
                "content_type": "program_guidance",
                "is_amendment_history": False,
                "source_path": str(source_path),
                "page_number": page_number or "",
                "chunk_id": parent_id,
                "parent_id": parent_id,
            }
            parent = Document(page_content=text, metadata=metadata)
            parents.append(parent)
            children.extend(self._children_for_page(parent))
        return parents, children

    def _children_for_page(self, parent: Document) -> list[Document]:
        lines = [line.strip() for line in parent.page_content.splitlines() if line.strip()]
        units: list[str] = []
        current: list[str] = []
        for line in lines:
            if current and self._is_heading(line):
                units.append("\n".join(current).strip())
                current = []
            current.append(line)
        if current:
            units.append("\n".join(current).strip())

        chunks: list[str] = []
        current_chunk = ""
        for unit in units:
            candidate = f"{current_chunk}\n{unit}".strip() if current_chunk else unit
            if current_chunk and len(candidate) > self.max_child_chars:
                chunks.append(current_chunk)
                current_chunk = unit
            else:
                current_chunk = candidate
        if current_chunk:
            chunks.append(current_chunk)

        result: list[Document] = []
        for index, chunk in enumerate(chunks):
            if len(re.sub(r"\s+", "", chunk)) < 30:
                continue
            metadata = dict(parent.metadata)
            metadata.update(
                {
                    "child_index": index,
                    "subsection_number": self._leading_number(chunk),
                    "chunk_id": f"{parent.metadata['parent_id']}:{index}",
                    "content_type": "program_guidance_section",
                }
            )
            result.append(Document(page_content=chunk, metadata=metadata))
        return result

    @staticmethod
    def _is_heading(line: str) -> bool:
        if NUMBERED_HEADING_RE.match(line):
            return True
        compact = re.sub(r"\s+", " ", line).strip()
        letters = re.sub(r"[^A-Za-zƏəÖöÜüĞğÇçŞşİı]", "", compact)
        return bool(letters) and len(compact) <= 100 and letters.upper() == letters

    @staticmethod
    def _leading_number(text: str) -> str:
        match = NUMBERED_HEADING_RE.match(text)
        return match.group("number").strip() if match else ""

    @staticmethod
    def _id(source_path: str, page_number: object, text: str) -> str:
        digest = hashlib.sha256(
            f"{source_path}|{page_number}|{text}".encode("utf-8")
        ).hexdigest()[:16]
        return f"page-{page_number or 0}-{digest}"
