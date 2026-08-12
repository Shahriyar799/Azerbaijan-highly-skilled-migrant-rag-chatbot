"""Offline sparse-retrieval inspection; does not load embeddings or call an LLM."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import chromadb
from langchain_core.documents import Document

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.query.query_normalizer import QueryNormalizer
from app.query.query_expander import QueryExpander
from app.retrievers.bm25_retriever import BM25Service


QUESTIONS = (
    "mən tələbəyəmsə yaşama icazəsi ala bilərəm?",
    "mənim bankda 500000 pulum varsa nə edə bilərəm?",
    "necə yüksəkixtisaslı miqrant ola bilərəm?",
    "müvəqqəti və daimi yaşama arasında nə fərq var?",
    "Miqrasiya Məcəlləsi nəyi tənzimləyir?",
    "müvəqqəti yaşama icazəsi almaq üçün hansı şərtlər var?",
    "atam yüksəkixtisaslı miqrantdır və müvəqqəti yaşama icazəsi var, onun əsasında icazə ala bilərəm?",
)


class NeverLLM:
    async def generate(self, _prompt: str) -> str:
        raise AssertionError("inspection must not call a provider")


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--index-dir", default="chroma_db")
    args = parser.parse_args()
    client = chromadb.PersistentClient(path=args.index_dir)
    collection = client.get_collection("migration_children")
    data = collection.get(include=["documents", "metadatas"])
    documents = [Document(page_content=text, metadata=metadata or {}) for text, metadata in zip(data["documents"], data["metadatas"])]
    bm25 = BM25Service(); bm25.build(documents)
    normalizer, expander = QueryNormalizer(), QueryExpander(NeverLLM())
    for question in QUESTIONS:
        normalized = normalizer.normalize(question)
        queries = await expander.expand(normalized)
        print(f"\nQUESTION: {question}\nQUERIES: {queries}")
        seen: set[tuple[str, int]] = set()
        rank = 0
        for query in queries:
            for document in bm25.retrieve(query, k=5):
                key = (str(document.metadata.get("parent_id")), int(document.metadata.get("child_index", -1)))
                if key in seen: continue
                seen.add(key); rank += 1
                preview = " ".join(document.page_content.split())[:260]
                print(f"  {rank}. parent={key[0][:8]} child={key[1]} :: {preview}")


if __name__ == "__main__":
    import asyncio
    asyncio.run(main())
