
import os
import re
from pathlib import Path

from sentence_transformers import CrossEncoder
from langchain_core.documents import Document


class BGEReranker:

    def __init__(self):

        # print("Loading BGE Reranker...")

        model_name = "BAAI/bge-reranker-v2-m3"
        local_only = os.getenv("HF_LOCAL_FILES_ONLY", "true").lower() == "true"
        model_path = self._cached_snapshot(model_name) if local_only else model_name
        if model_path is None:
            raise RuntimeError(
                "BGE reranker is configured for local-only mode, but its cached model "
                "snapshot was not found. Set HF_LOCAL_FILES_ONLY=false once to download it."
            )

        self.model = CrossEncoder(
            model_path,
            trust_remote_code=True,
            local_files_only=local_only,
        )

    @staticmethod
    def _cached_snapshot(model_name: str) -> str | None:
        cache_root = Path(
            os.getenv("HF_HOME", str(Path.home() / ".cache" / "huggingface"))
        ) / "hub"
        repo = cache_root / ("models--" + model_name.replace("/", "--")) / "snapshots"
        snapshots = sorted(path for path in repo.glob("*") if path.is_dir())
        return str(snapshots[-1]) if snapshots else None

    def rerank(
        self,
        query: str,
        documents: list[Document],
        top_k: int = 4,
    ) -> list[Document]:

        if len(documents) == 0:
            return []

        pairs = [
            (query, doc.page_content[:1000])
            for doc in documents
        ]

        raw_scores = self.model.predict(pairs, batch_size=8, show_progress_bar=False)

        scored_documents = []
        for raw_score, document in zip(raw_scores, documents):
            bonus = self._legal_reference_bonus(query, document)
            score = float(raw_score) + bonus
            document.metadata["reranker_raw_score"] = float(raw_score)
            document.metadata["legal_reference_bonus"] = bonus
            document.metadata["reranker_score"] = score
            scored_documents.append((score, document))

        ranked = sorted(
            scored_documents,
            key=lambda x: x[0],
            reverse=True,
        )

        selected = []
        for score, doc in ranked[:top_k]:
            selected.append(doc)
        return selected

    def score_pairs(self, pairs: list[tuple[str, Document]], batch_size: int = 16) -> list[float]:
        """Score many query/document pairs in one model pass for evaluation."""
        if not pairs:
            return []
        model_pairs = [(query, document.page_content[:1000]) for query, document in pairs]
        raw_scores = self.model.predict(model_pairs, batch_size=batch_size, show_progress_bar=False)
        return [
            float(raw_score) + self._legal_reference_bonus(query, document)
            for raw_score, (query, document) in zip(raw_scores, pairs)
        ]

    @staticmethod
    def _legal_reference_bonus(query: str, document: Document) -> float:
        """Prefer an explicitly requested legal clause after neural scoring.

        The query processor adds official source/clause references to its
        Azerbaijani rerank query.  A cross-encoder can still prefer a fluent
        neighboring page, especially where a clause crosses a PDF page.  This
        deterministic tie-break keeps the neural relevance score but makes an
        exact source reference authoritative when that child is available.
        """
        value = (query or "").casefold()
        metadata = document.metadata or {}
        name = str(metadata.get("document_name") or "").casefold()
        families: list[bool] = []
        if "qaydalar" in value:
            families.append("qaydalar" in name)
        if "meyarlar" in value:
            families.append("meyarlar" in name)
        if "miqrasiya məcəlləsi" in value:
            families.append("az_fb" in name)
        if "proqram imtiyazları" in value or "imtiyaz" in value:
            families.append("imtiyaz" in name)
        family_match = any(families) if families else True
        if not family_match:
            return 0.0

        bonus = 0.10 if families else 0.0
        if ("proqram imtiyazları" in value or "imtiyaz" in value) and "imtiyaz" in name:
            bonus += 1.0

        references = re.findall(r"(?<!\d)\d+(?:\.\d+)+(?:-\d+)?", value)
        subsection = str(metadata.get("subsection_number") or "")
        evidence = f"{subsection}\n{document.page_content}"
        if any(
            re.search(
                rf"(?<![\d.]){re.escape(reference)}(?!\d)",
                evidence,
            )
            for reference in references
        ):
            bonus += 2.0
        return bonus
