"""Article-aware parser for Azerbaijani legal documents."""
from __future__ import annotations

import hashlib
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from langchain_core.documents import Document


ARTICLE_RE = re.compile(
    r"(?m)^\s*(?:Maddə|MaddÉ™)\s+(?P<number>\d+(?:-\d+)?)(?:\.\s*(?P<title>[^\n]+))?\s*$"
)
SUBSECTION_RE = re.compile(r"(?m)^\s*(?P<number>\d+(?:\.\d+)*(?:-\d+)?)\.\s+")
SECTION_RE = re.compile(
    r"(?m)^\s*(?P<label>[IVXLCDM]+\s+(?:BÖLMƏ|BÃ–LMÆ))\s*$"
)
CHAPTER_RE = re.compile(
    r"(?m)^\s*(?P<label>(?:FƏSİL|FÆSÄ°L)\s+\d+(?:-\d+)?)\s*$"
)
HISTORY_RE = re.compile(
    r"(?:İSTİFADƏ OLUNMUŞ MƏNBƏ|DƏYİŞİKLİK VƏ ƏLAVƏLƏRİN SİYAHISI|"
    r"KONSTİTUSİYA MƏHKƏMƏSİNİN QƏRARLARI|"
    r"Ä°STÄ°FADÆ OLUNMUÅž MÆNBÆ|DÆYÄ°ÅžÄ°KLÄ°K VÆ ÆLAVÆLÆRÄ°N SÄ°YAHISI|"
    r"KONSTÄ°TUSÄ°YA MÆHKÆMÆSÄ°NÄ°N QÆRARLARI)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class IndexQualityReport:
    total_parents: int
    total_children: int
    empty_chunks: int
    very_short_chunks: int
    amendment_history_chunks: int
    missing_article_metadata: int
    duplicate_content_rate: float
    article_coverage: float


class LegalArticleParser:
    def __init__(self, max_child_chars: int = 1200) -> None:
        self.max_child_chars = max_child_chars

    def parse(
        self,
        text: str,
        *,
        source_path: str,
        category: str = "migration_law",
        document_version: str = "unknown",
    ) -> tuple[list[Document], list[Document]]:
        source, parents, children, section, chapter = Path(source_path), [], [], None, None
        article_matches = list(ARTICLE_RE.finditer(text))
        for index, match in enumerate(article_matches):
            prefix = text[article_matches[index - 1].end() if index else 0 : match.start()]
            latest_section, latest_chapter = list(SECTION_RE.finditer(prefix)), list(CHAPTER_RE.finditer(prefix))
            if latest_section:
                section = latest_section[-1].group("label")
            if latest_chapter:
                chapter = latest_chapter[-1].group("label")
            end = article_matches[index + 1].start() if index + 1 < len(article_matches) else len(text)
            article_text = text[match.start() : end].strip()
            trailing_history = HISTORY_RE.search(article_text)
            if trailing_history:
                article_text = article_text[: trailing_history.start()].strip()
            if not self._is_substantive(article_text):
                continue
            number = match.group("number")
            parent_id = self._id(source_path, number, article_text)
            metadata = {
                "document_name": source.name,
                "document_version": document_version,
                "effective_date": "",
                "category": category,
                "language": "az",
                "section": section or "",
                "chapter": chapter or "",
                "article_number": number,
                "parent_article": number,
                "subsection_number": "",
                "content_type": "substantive_law",
                "is_amendment_history": False,
                "source_path": str(source_path),
                "chunk_id": parent_id,
                "parent_id": parent_id,
            }
            parent = Document(page_content=article_text, metadata=metadata)
            parents.append(parent)
            children.extend(self._children_for_article(parent))
        return parents, children

    def _children_for_article(self, parent: Document) -> list[Document]:
        text, metadata = parent.page_content, parent.metadata
        subsections = list(SUBSECTION_RE.finditer(text))
        if len(text) <= self.max_child_chars:
            units = [(None, text)]
        elif subsections:
            heading, units = text[: subsections[0].start()].strip(), []
            for index, subsection in enumerate(subsections):
                end = subsections[index + 1].start() if index + 1 < len(subsections) else len(text)
                units.append(
                    (
                        subsection.group("number"),
                        (heading + "\n" + text[subsection.start() : end].strip()).strip(),
                    )
                )
        else:
            units = [
                (None, text[offset : offset + self.max_child_chars])
                for offset in range(0, len(text), self.max_child_chars)
            ]
        children = []
        for index, (subsection, unit) in enumerate(units):
            if not self._is_substantive(unit):
                continue
            child_metadata = dict(metadata)
            child_metadata.update(
                {
                    "subsection_number": subsection or "",
                    "child_index": index,
                    "chunk_id": f"{metadata['parent_id']}:{index}",
                }
            )
            children.append(Document(page_content=unit, metadata=child_metadata))
        return children

    @staticmethod
    def _id(source_path: str, article_number: str, text: str) -> str:
        digest = hashlib.sha256(f"{source_path}|{article_number}|{text}".encode("utf-8")).hexdigest()[:16]
        return f"article-{article_number}-{digest}"

    @staticmethod
    def _is_substantive(text: str) -> bool:
        compact = re.sub(r"\s+", "", text)
        return len(compact) >= 30 and not bool(re.fullmatch(r"[\d.,;:()\-]+", compact or ""))


def build_quality_report(parents: list[Document], children: list[Document]) -> IndexQualityReport:
    normalized = [re.sub(r"\s+", " ", item.page_content).strip().casefold() for item in children]
    duplicates = sum(count - 1 for count in Counter(normalized).values() if count > 1)
    articles = {d.metadata.get("article_number") for d in parents if d.metadata.get("article_number")}
    child_articles = {d.metadata.get("article_number") for d in children if d.metadata.get("article_number")}
    return IndexQualityReport(
        len(parents),
        len(children),
        sum(not d.page_content.strip() for d in children),
        sum(len(d.page_content.strip()) < 30 for d in children),
        sum(bool(d.metadata.get("is_amendment_history")) for d in children),
        sum(not d.metadata.get("article_number") for d in children),
        duplicates / len(children) if children else 0.0,
        len(child_articles) / len(articles) if articles else 0.0,
    )
