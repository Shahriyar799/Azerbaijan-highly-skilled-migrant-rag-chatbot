"""Create a new versioned legal index without modifying the active index."""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", action="append", dest="sources")
    parser.add_argument("--source-dir", default="data/highly_skilled_migrant")
    parser.add_argument("--index-dir", default="chroma_db_v2")
    parser.add_argument("--version", default="2026-highly-skilled")
    args = parser.parse_args()
    sources = args.sources
    if not sources:
        source_dir = Path(args.source_dir)
        sources = [str(path) for path in sorted(source_dir.glob("*.pdf"))]
        if os.getenv("LEGAL_INCLUDE_MIGRATION_CODE", "true").lower() != "true":
            sources = [
                source for source in sources
                if Path(source).name.casefold() != "az_fb337d21f2.pdf"
            ]
    if not sources:
        sources = ["data/residence/TemporaryResidence.docx"]
    index_dir = Path(args.index_dir)
    if index_dir.exists() and any(index_dir.iterdir()):
        # An interrupted initialisation can leave only an empty Chroma SQLite
        # file. It is safe to resume that empty target; any populated index is
        # still protected from accidental overwrite.
        import chromadb
        client = chromadb.PersistentClient(path=str(index_dir))
        existing_count = sum(collection.count() for collection in client.list_collections())
        if existing_count:
            raise SystemExit(f"Refusing to overwrite populated index: {index_dir}")
        print(f"Resuming empty index target: {index_dir}")
    os.environ["CHROMA_PERSIST_DIRECTORY"] = str(index_dir)
    from app.core.dependencies import get_indexing_service
    service = get_indexing_service()
    reports = [
        service.index_document(
            source,
            category=("migration_law" if Path(source).name.casefold() == "az_fb337d21f2.pdf" else "migration_program"),
            document_version=args.version,
        )
        for source in sources
    ]
    for source, report in zip(sources, reports):
        print(f"{source}: {report}")
    print(f"New index created at {index_dir}. Activate with CHROMA_PERSIST_DIRECTORY={index_dir}")

if __name__ == "__main__":
    main()
